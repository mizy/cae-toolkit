"""Galerkin projection of total-Lagrangian elastic energy onto a fixed basis."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import root
from scipy.sparse.linalg import splu

from native_solver import factor_accelerate
from nonlinear_solid import TotalLagrangianSolid, engineering_strain


def _symmetric(tensor):
    return .5 * (tensor + tensor.swapaxes(-1, -2))


def _normalized_directions(candidates):
    orthogonal = []
    for raw in candidates:
        vector = np.array(raw, dtype=float, copy=True)
        original = np.linalg.norm(vector)
        for _ in range(2):
            for direction in orthogonal:
                vector -= (vector @ direction) * direction
        remaining = np.linalg.norm(vector)
        if remaining > max(1e-12, 1e-9 * original):
            orthogonal.append(vector / remaining)
    return [direction * (.001 / np.linalg.norm(direction.reshape(-1, 3), axis=1).max())
            for direction in orthogonal]


class ReducedElasticEnergy:
    """Integrate a quartic displacement energy with the full solid quadrature."""

    def __init__(self, solid: TotalLagrangianSolid, basis_m: np.ndarray):
        self.basis_m = np.asarray(basis_m, dtype=float)
        if (self.basis_m.ndim != 2 or self.basis_m.shape[0] != solid.dof_count
                or not self.basis_m.shape[1] or not np.isfinite(self.basis_m).all()):
            raise ValueError("a reduced basis requires finite displacement vectors for the solid DOFs")
        self.dimension = self.basis_m.shape[1]
        self.pair_i, self.pair_j = np.triu_indices(self.dimension)
        self.pair_rows = self.dimension + np.arange(len(self.pair_i))
        self.identity = np.eye(self.dimension)
        self.gram = self._integrate(solid)

    def _integrate(self, solid):
        i, j = self.pair_i, self.pair_j
        size = self.dimension + len(i)
        gram = np.zeros((size, size))
        directions = self.basis_m.reshape(-1, 3, self.dimension).transpose(0, 2, 1)
        for start in range(0, len(solid.connectivity), 256):
            batch = slice(start, start + 256)
            cells = solid.connectivity[batch]
            local = directions[cells].transpose(0, 2, 3, 1)
            for gradient, weights in solid.quadrature:
                h = local @ gradient[batch, None, :, :]
                products = h[:, i].swapaxes(-1, -2) @ h[:, j]
                quadratic = _symmetric(products)
                quadratic[:, i == j] *= .5
                strain = engineering_strain(np.concatenate((_symmetric(h), quadratic), axis=1))
                weighted = weights[batch, None, None] * (strain @ solid.elasticity)
                left = strain.transpose(1, 0, 2).reshape(size, -1)
                right = weighted.transpose(1, 0, 2).reshape(size, -1)
                gram += left @ right.T
        return _symmetric(gram)

    def evaluate(self, coordinates):
        """Return energy and its first and second derivatives in basis coordinates."""
        q = np.asarray(coordinates, dtype=float)
        if q.shape != (self.dimension,) or not np.isfinite(q).all():
            raise ValueError("invalid reduced coordinates")
        i, j = self.pair_i, self.pair_j
        terms = np.r_[q, q[i] * q[j]]
        derivative = np.zeros((len(terms), self.dimension))
        derivative[:self.dimension] = self.identity
        derivative[self.pair_rows, i] += q[j]
        derivative[self.pair_rows, j] += q[i]
        moment = self.gram @ terms
        tangent = derivative.T @ self.gram @ derivative
        tangent[i, j] += moment[self.dimension:]
        tangent[j, i] += moment[self.dimension:]
        return float(.5 * terms @ moment), derivative.T @ moment, tangent


def compression_basis(
    solid: TotalLagrangianSolid, fixed: np.ndarray, motion_m: np.ndarray, modes_m: np.ndarray,
    *, static_derivatives: bool, accelerate_library: Path | None = None,
) -> np.ndarray:
    """Construct an exact linear lift and optional quadratic equilibrium directions."""
    free = np.setdiff1d(np.arange(solid.dof_count), fixed)
    lift = np.zeros(solid.dof_count)
    lift[fixed] = motion_m
    matrix = solid.evaluate(lift * 0, tangent=True).tangent_n_per_m
    reduced = matrix[free][:, free]
    reduced = (reduced + reduced.T) * .5
    candidates = [vector.copy() for vector in modes_m.T]
    for vector in candidates:
        vector[fixed] = 0.

    with ExitStack() as stack:
        if accelerate_library is None:
            solve = splu(reduced.tocsc(), permc_spec="MMD_AT_PLUS_A").solve
        else:
            solve = stack.enter_context(factor_accelerate(reduced, accelerate_library))
        lift[free] = solve(-(matrix[free] @ lift))
        if static_derivatives:
            def even_force(vector):
                probe = .10 * vector
                return .5 * (solid.evaluate(probe).force_n[free] + solid.evaluate(-probe).force_n[free])

            axial_force = even_force(lift)
            loads = [axial_force]
            for vector in candidates:
                diagonal = even_force(vector)
                loads.extend((diagonal, even_force(lift + vector) - axial_force - diagonal))
            for force in loads:
                correction = np.zeros_like(lift)
                correction[free] = solve(-force)
                candidates.append(correction)

    return np.column_stack([lift, *_normalized_directions(candidates)])


def append_equilibrium_directions(basis_m, scales, displacements_m):
    """Enrich free coordinates with equilibrated displacements at training scales."""
    lift = basis_m[:, 0]
    deviations = displacements_m - np.asarray(scales)[:, None] * lift
    directions = _normalized_directions([*basis_m[:, 1:].T, *deviations])
    return np.column_stack([lift, *directions])


@dataclass
class ReducedPath:
    coordinates: np.ndarray
    projected_force: np.ndarray
    strain_energy_j: np.ndarray
    failed_scale: float | None


def solve_reduced_path(energy: ReducedElasticEnergy, scales: np.ndarray) -> ReducedPath:
    """@entry Solve reduced equilibrium with the first coordinate prescribed."""
    scales = np.asarray(scales, dtype=float)
    if (scales.ndim != 1 or not len(scales) or not np.isfinite(scales).all()
            or scales[0] <= 0 or np.any(np.diff(scales) <= 0)):
        raise ValueError("reduced displacement scales must be finite and strictly increase from zero")
    result = [np.zeros(energy.dimension)]
    force, energies = [0.], [0.]
    failed = None
    for scale in scales:
        previous = result[-1]

        def equations(free):
            _, residual, tangent = energy.evaluate(np.r_[scale, free])
            return residual[1:], tangent[1:, 1:]

        guess = previous[1:]
        if len(result) > 1:
            earlier = result[-2]
            guess = guess + (scale - previous[0]) * (guess - earlier[1:]) / (previous[0] - earlier[0])
        free = root(equations, guess, jac=True, tol=1e-10).x if len(guess) else guess
        q = np.r_[scale, free]
        strain_energy, residual, _ = energy.evaluate(q)
        if np.linalg.norm(residual[1:]) > 1e-8 * max(abs(residual[0]), 1e-3):
            failed = float(scale)
            break
        result.append(q)
        force.append(float(residual[0]))
        energies.append(strain_energy)
    return ReducedPath(np.asarray(result), np.asarray(force), np.asarray(energies), failed)

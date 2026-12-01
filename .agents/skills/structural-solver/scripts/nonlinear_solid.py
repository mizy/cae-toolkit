"""Displacement-controlled total-Lagrangian elasticity for T4/T10 solids."""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu

from assembly import TET4_DN, VOIGT_TO_TENSOR, elasticity_D, physical_gradients, strain_displacement_matrix, tet10_dN_ref
from mesh_tet import TetMesh
from native_solver import factor_accelerate


_IDENTITY = np.eye(3)
# Keast's degree-four rule integrates the quartic energy on an affine T10.
_KEAST_POINTS = np.vstack((
    np.full(4, .25),
    np.eye(4) * (10 / 14) + 1 / 14,
    np.array([
        [0.3994035761667992 if i in pair else 0.1005964238332008 for i in range(4)]
        for pair in combinations(range(4), 2)
    ]),
))
_KEAST_WEIGHTS = (-.07893333333333333, *([.04573333333333333] * 4), *([.14933333333333333] * 6))
_TET10_GRADIENTS = tuple(tet10_dN_ref(*point[1:]) for point in _KEAST_POINTS)
_VOIGT_I = np.array((0, 1, 2, 0, 1, 2))
_VOIGT_J = np.array((0, 1, 2, 1, 2, 0))
_TENSOR_MULTIPLICITY = np.array((1., 1., 1., 2., 2., 2.))


class InvertedElement(ValueError):
    """A trial displacement reverses an element's orientation."""


@dataclass
class ElasticState:
    force_n: np.ndarray
    energy_j: float
    min_det_f: float
    max_strain_norm: float
    tangent_n_per_m: csr_matrix | None


def engineering_strain(tensor):
    """Convert symmetric strain tensors to engineering Voigt components."""
    return np.stack((tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2], 2 * tensor[..., 0, 1],
                     2 * tensor[..., 1, 2], 2 * tensor[..., 2, 0]), axis=-1)


def _elasticity_matrix(elasticity):
    matrix = np.asarray(elasticity, dtype=float)
    if (matrix.shape != (6, 6) or not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T)
            or np.linalg.eigvalsh(matrix).min() <= 0):
        raise ValueError("nonlinear elasticity requires a symmetric positive definite Voigt matrix")
    return matrix


@dataclass(frozen=True)
class PrincipalTensionBilinear:
    """Reversible tensile softening calibrated in Green strain and second Piola stress."""

    knee_green_strain: float
    post_knee_tangent_ratio: float

    def stiffness_drop(self, elasticity):
        if not np.isfinite(self.knee_green_strain) or self.knee_green_strain <= 0:
            raise ValueError("tensile knee must be a positive finite Green strain")
        if not 0 < self.post_knee_tangent_ratio <= 1:
            raise ValueError("post-knee tangent ratio must lie in (0, 1]")
        compliance = np.linalg.inv(elasticity)
        young = 1. / compliance[0, 0]
        poisson = -compliance[0, 1] * young
        if not np.allclose(elasticity, elasticity_D(young, poisson), rtol=1e-10, atol=young * 1e-12):
            raise ValueError("principal tensile softening requires isotropic initial stiffness")
        drop = young * (1. - self.post_knee_tangent_ratio)
        # The spectral correction has curvature at most drop in the tensor norm.
        shear = elasticity[3, 3]
        lame = elasticity[0, 1]
        if drop >= min(2. * shear, 2. * shear + 3. * lame):
            raise ValueError("post-knee ratio must preserve positive material curvature")
        return drop

    def correction(self, green, drop, tangent):
        """Return energy, stress, and tangent to subtract at potentially active points."""
        diagonal = np.diagonal(green, axis1=-2, axis2=-1)
        upper_bound = diagonal + np.sum(abs(green), axis=-1) - abs(diagonal)
        selected = np.flatnonzero(np.max(upper_bound, axis=-1) > self.knee_green_strain)
        values, vectors = np.linalg.eigh(green[selected])
        excess = np.maximum(values - self.knee_green_strain, 0.)
        stress_tensor = (vectors * (drop * excess)[:, None, :]) @ vectors.swapaxes(1, 2)
        stress = stress_tensor[:, _VOIGT_I, _VOIGT_J]
        energy = .5 * drop * np.sum(excess**2, axis=1)
        if not tangent:
            return selected, energy, stress, None

        left, right = values[:, _VOIGT_I], values[:, _VOIGT_J]
        # The divided difference of max(0, strain - knee) stays well-defined at
        # repeated eigenvalues. Its same-side values are exactly zero or one.
        active_left, active_right = left > self.knee_green_strain, right > self.knee_green_strain
        crossing = active_left != active_right
        divided = np.asarray(active_left & active_right, dtype=float)
        np.divide(excess[:, _VOIGT_I] - excess[:, _VOIGT_J], left - right, out=divided, where=crossing)
        qi = vectors[:, :, _VOIGT_I].swapaxes(1, 2)
        qj = vectors[:, :, _VOIGT_J].swapaxes(1, 2)
        basis = .5 * (qi[:, :, _VOIGT_I] * qj[:, :, _VOIGT_J] + qi[:, :, _VOIGT_J] * qj[:, :, _VOIGT_I])
        stiffness = basis.swapaxes(1, 2) @ ((drop * divided * _TENSOR_MULTIPLICITY)[:, :, None] * basis)
        return selected, energy, stress, stiffness


def _reference_quadrature(mesh):
    if mesh.order not in (1, 2):
        raise ValueError("nonlinear solid requires a T4 or T10 mesh")
    width = 4 if mesh.order == 1 else 10
    coordinates = mesh.nodes[mesh.elements[:, :width]]
    points, weights = ((TET4_DN,), (1.,)) if mesh.order == 1 else (_TET10_GRADIENTS, _KEAST_WEIGHTS)
    for point, weight in zip(points, weights, strict=True):
        gradient, jacobian = physical_gradients(coordinates, point, mesh.order)
        yield gradient, jacobian * (weight / 6)


def _kinematics(local_u, gradient, elasticity):
    displacement_gradient = local_u.swapaxes(1, 2) @ gradient
    deformation = _IDENTITY + displacement_gradient
    determinant = np.linalg.det(deformation)
    if np.any(determinant <= 0) or not np.isfinite(determinant).all():
        raise InvertedElement("non-positive deformation Jacobian in a trial displacement")
    # Evaluate the Green strain without subtracting nearly equal unit terms.
    transposed = displacement_gradient.swapaxes(1, 2)
    green = .5 * (displacement_gradient + transposed + transposed @ displacement_gradient)
    strain = engineering_strain(green)
    voigt_stress = strain @ elasticity.T
    return deformation, determinant, green, strain, voigt_stress


def recover_cell_fields(mesh: TetMesh, elasticity: np.ndarray, displacement_m: np.ndarray, *,
                        tensile: PrincipalTensionBilinear | None = None):
    """@entry Return current-volume mean Cauchy stress and reference-volume mean Green strain.

    Both fields are tensors in global XYZ. Each row represents one tetrahedron.
    The integration uses the same reference quadrature and material as equilibrium.
    """
    matrix = _elasticity_matrix(elasticity)
    drop = tensile.stiffness_drop(matrix) if tensile is not None else 0.
    u = np.asarray(displacement_m, dtype=float)
    if u.shape != (3 * len(mesh.nodes),) or not np.isfinite(u).all():
        raise ValueError("displacement must be a finite vector with one entry per DOF")
    width = 4 if mesh.order == 1 else 10
    local_u = u.reshape(-1, 3)[mesh.elements[:, :width]]
    count = len(local_u)
    cauchy_integral = np.zeros((count, 3, 3))
    green_integral = np.zeros_like(cauchy_integral)
    reference_volume = np.zeros(count)
    current_volume = np.zeros(count)
    for gradient, measure in _reference_quadrature(mesh):
        deformation, determinant, green, _, stress = _kinematics(local_u, gradient, matrix)
        if drop:
            selected, _, correction, _ = tensile.correction(green, drop, False)
            stress[selected] -= correction
        second_piola = stress[:, VOIGT_TO_TENSOR]
        # dV = det(F) dV0 cancels the denominator of the Cauchy push-forward.
        cauchy_integral += measure[:, None, None] * (deformation @ second_piola @ deformation.swapaxes(1, 2))
        green_integral += measure[:, None, None] * green
        reference_volume += measure
        current_volume += determinant * measure
    if (np.any(reference_volume <= 0) or np.any(current_volume <= 0)
            or not np.isfinite(reference_volume).all() or not np.isfinite(current_volume).all()
            or not np.isfinite(cauchy_integral).all() or not np.isfinite(green_integral).all()):
        raise ValueError("nonlinear field recovery produced an invalid volume or tensor")
    return cauchy_integral / current_volume[:, None, None], green_integral / reference_volume[:, None, None]


class TotalLagrangianSolid:
    """Prepare reference quadrature once and assemble forces or a consistent tangent."""

    def __init__(self, mesh: TetMesh, elasticity: np.ndarray, *, tensile: PrincipalTensionBilinear | None = None):
        self.elasticity = _elasticity_matrix(elasticity)
        self.tensile = tensile
        self._tensile_drop = tensile.stiffness_drop(self.elasticity) if tensile is not None else 0.
        self.quadrature = tuple(_reference_quadrature(mesh))
        count = 4 if mesh.order == 1 else 10
        self.dof_count = 3 * len(mesh.nodes)
        self.connectivity = mesh.elements[:, :count]
        index_type = np.int32 if self.dof_count <= np.iinfo(np.int32).max else np.int64
        nodes = self.connectivity.astype(index_type, copy=False)
        self.dofs = (3 * nodes[:, :, None] + np.arange(3, dtype=index_type)).reshape(len(nodes), 3 * count)
        self._uncached_tangent_coordinates = None
        self._tangent_pattern = None
        self._tangent_slots = None

    def _assemble_tangent(self, values, keep_pattern):
        shape = (self.dof_count, self.dof_count)
        if not keep_pattern or self._tangent_pattern is None:
            coordinates = self._uncached_tangent_coordinates
            if coordinates is None:
                width = self.dofs.shape[1]
                coordinates = (np.repeat(self.dofs, width, axis=1).ravel(),
                               np.tile(self.dofs, (1, width)).ravel())
            matrix = coo_matrix((values, coordinates), shape=shape).tocsr()
            if keep_pattern:
                self._tangent_pattern = (matrix.indptr.copy(), matrix.indices.copy())
            else:
                self._uncached_tangent_coordinates = coordinates
                matrix.eliminate_zeros()
            return matrix

        indptr, indices = self._tangent_pattern
        if self._tangent_slots is None:
            # Find each element contribution's position in the sorted CSR structure.
            keys = np.repeat(np.arange(self.dof_count, dtype=np.int64), np.diff(indptr))
            keys *= self.dof_count
            keys += indices
            width = self.dofs.shape[1]
            entries_per_element = width * width
            slots = np.empty(len(self.dofs) * entries_per_element, dtype=indices.dtype)
            element_batch = max(1, 1_000_000 // entries_per_element)
            for start in range(0, len(self.dofs), element_batch):
                dofs = self.dofs[start:start + element_batch]
                requested = dofs[:, :, None].astype(np.int64) * self.dof_count + dofs[:, None, :]
                offset = start * entries_per_element
                slots[offset:offset + requested.size] = np.searchsorted(keys, requested.ravel())
            del keys
            self._tangent_slots = slots

        assembled = np.zeros(len(indices))
        np.add.at(assembled, self._tangent_slots, values)
        matrix = csr_matrix((assembled, indices.copy(), indptr.copy()), shape=shape)
        matrix.has_canonical_format = True
        return matrix

    def evaluate(self, displacement_m: np.ndarray, *, tangent=False, keep_pattern=False) -> ElasticState:
        """Evaluate the energy, internal force, and optionally its displacement derivative."""
        u = np.asarray(displacement_m, dtype=float)
        if u.shape != (self.dof_count,) or not np.isfinite(u).all():
            raise ValueError("displacement must be a finite vector with one entry per DOF")
        count = len(self.connectivity)
        local_u = u.reshape(-1, 3)[self.connectivity]
        forces = np.zeros_like(local_u)
        width = self.dofs.shape[1]
        stiffness = np.zeros((count, width, width)) if tangent else None
        # Without dense element tangents, a larger batch amortizes the spectral-law calls.
        batch_width = 4096 if self._tensile_drop and not tangent else 512
        energy = 0.
        min_det = float("inf")
        max_strain = 0.
        for gradient, measures in self.quadrature:
            for start in range(0, count, batch_width):
                batch = slice(start, start + batch_width)
                g, measure = gradient[batch], measures[batch]
                deformation, determinant, green, strain, voigt_stress = _kinematics(local_u[batch], g, self.elasticity)
                min_det = min(min_det, float(np.min(determinant)))
                max_strain = max(max_strain, float(np.linalg.norm(green, axis=(1, 2)).max()))
                density = .5 * np.sum(strain * voigt_stress, axis=1)
                if self._tensile_drop:
                    selected, correction_energy, correction_stress, correction_tangent = self.tensile.correction(
                        green, self._tensile_drop, tangent)
                    density[selected] -= correction_energy
                    voigt_stress[selected] -= correction_stress
                stress = voigt_stress[:, VOIGT_TO_TENSOR]
                energy += float(np.dot(density, measure))
                piola = deformation @ stress
                forces[batch] += measure[:, None, None] * (g @ piola.swapaxes(1, 2))
                if stiffness is not None:
                    linear_b = strain_displacement_matrix(g).reshape(len(g), -1, 3)
                    b = (linear_b @ deformation.swapaxes(1, 2)).reshape(len(g), 6, width)
                    stiffness[batch] += measure[:, None, None] * (b.swapaxes(1, 2) @ self.elasticity @ b)
                    if self._tensile_drop:
                        softened = b[selected]
                        stiffness[batch][selected] -= measure[selected, None, None] * (
                            softened.swapaxes(1, 2) @ correction_tangent @ softened)
                    geometric = measure[:, None, None] * (g @ stress @ g.swapaxes(1, 2))
                    for component in range(3):
                        stiffness[batch, component::3, component::3] += geometric
        force = np.bincount(self.dofs.ravel(), weights=forces.ravel(), minlength=self.dof_count)
        matrix = None
        if stiffness is not None:
            if keep_pattern:
                # Assemble symmetric element entries while retaining explicit structural zeros.
                for start in range(0, count, 512):
                    batch = stiffness[start:start + 512]
                    batch[:] = .5 * (batch + batch.swapaxes(1, 2))
            matrix = self._assemble_tangent(stiffness.ravel(), keep_pattern)
        return ElasticState(force, energy, min_det, max_strain, matrix)


@dataclass
class EquilibriumStep:
    scale: float
    displacement_m: np.ndarray
    state: ElasticState
    free_relative_residual: float
    newton_solves: int
    tangent_builds: int
    seconds: float
    symbolic_refactors: int = 0


class PathConvergenceError(RuntimeError):
    """The next target could not be reached, with earlier equilibrium states retained."""

    def __init__(self, failed_scale, steps):
        super().__init__(f"equilibrium failed at displacement scale {failed_scale:g}")
        self.failed_scale = failed_scale
        self.steps = list(steps)


class _TangentFactor:
    """Own the current factorization for one displacement path."""

    def __init__(self, stack, library, reuse_structure):
        self.stack = stack
        self.library = library
        self.keep_structure = reuse_structure and library is not None
        self.solve = None
        self.valid = False

    def clear(self):
        self.solve = None
        self.valid = False
        self.stack.close()

    def invalidate(self):
        if self.keep_structure:
            self.valid = False
        else:
            self.clear()

    def rebuild(self, matrix):
        refactor = getattr(self.solve, "refactor", None)
        if self.keep_structure and refactor is not None and refactor(matrix):
            self.valid = True
            return True
        self.clear()
        if self.library is not None:
            try:
                self.solve = self.stack.enter_context(factor_accelerate(matrix, self.library))
            except RuntimeError:
                # A displacement-controlled path may have an indefinite tangent.
                pass
        if self.solve is None:
            self.solve = splu(matrix.tocsc(), permc_spec="MMD_AT_PLUS_A").solve
        self.valid = True
        return False


def _equilibrate(solid, previous, scale, fixed, free, motion, factor, reuse_tangent):
    start = perf_counter()
    u = previous.copy()
    u[fixed] = scale * motion
    state = solid.evaluate(u)
    contraction = 0.
    builds = 0
    refactors = 0
    for iteration in range(21):
        residual = state.force_n[free]
        norm = np.linalg.norm(residual)
        relative = norm / max(1., np.linalg.norm(state.force_n[fixed]))
        if relative < 1e-8:
            return EquilibriumStep(scale, u, state, float(relative), iteration, builds,
                                   perf_counter() - start, refactors)
        if iteration == 20:
            break
        rebuild = not factor.valid or not reuse_tangent or contraction > .3
        if rebuild:
            tangent = solid.evaluate(u, tangent=True, keep_pattern=factor.keep_structure).tangent_n_per_m[free][:, free]
            if not factor.keep_structure:
                tangent = (tangent + tangent.T) * .5
            refactors += int(factor.rebuild(tangent))
            builds += 1
        update = factor.solve(-residual)
        if not np.isfinite(update).all():
            if rebuild:
                raise RuntimeError("tangent solve returned a non-finite correction")
            factor.invalidate()
            continue
        for fraction in (1., .5, .25, .125, .0625, .03125):
            trial = u.copy()
            trial[free] += fraction * update
            try:
                candidate = solid.evaluate(trial)
            except InvertedElement:
                continue
            contraction = np.linalg.norm(candidate.force_n[free]) / norm
            if contraction < 1.:
                u, state = trial, candidate
                break
        else:
            if rebuild:
                raise RuntimeError("Newton line search could not reduce the free residual")
            factor.invalidate()
    raise RuntimeError("Newton iterations exceeded the equilibrium limit")


def solve_displacement_path(
    solid: TotalLagrangianSolid, fixed_dofs: np.ndarray, motion_m: np.ndarray, scales: np.ndarray,
    *, accelerate_library: Path | None = None, reuse_tangent: bool = True,
    reuse_across_steps: bool = False,
    reuse_factorization_structure: bool = False,
    initial_guesses_m: np.ndarray | None = None,
) -> list[EquilibriumStep]:
    """@entry Follow a monotone path of proportional prescribed displacement.

    The returned sequence includes zero and any converged inserted steps.
    The reference mesh is stress-free. Reactions are internal force on the
    prescribed DOFs. All other nodal forces vanish at equilibrium.
    Cross-step reuse carries a factor forward while residual contractions
    remain acceptable and discards the factor before rollback.
    Structure reuse keeps the ordering and storage while rebuilding the
    numerical factor for the current tangent on supported Accelerate builds.
    """
    fixed = np.asarray(fixed_dofs)
    motion = np.asarray(motion_m, dtype=float)
    targets = np.asarray(scales, dtype=float)
    if (fixed.ndim != 1 or fixed.dtype.kind not in "iu" or motion.shape != fixed.shape
            or np.any((fixed < 0) | (fixed >= solid.dof_count)) or len(np.unique(fixed)) != len(fixed)
            or not np.isfinite(motion).all() or not np.any(motion)):
        raise ValueError("prescribed motion requires unique constrained DOFs and a finite nonzero direction")
    if (targets.ndim != 1 or not len(targets) or not np.isfinite(targets).all()
            or targets[0] <= 0 or np.any(np.diff(targets) <= 0)):
        raise ValueError("displacement scales must be finite and strictly increase from zero")
    guesses = None if initial_guesses_m is None else np.asarray(initial_guesses_m, dtype=float)
    if guesses is not None and (guesses.shape != (len(targets), solid.dof_count) or not np.isfinite(guesses).all()):
        raise ValueError("initial guesses require one finite displacement vector per target scale")
    free = np.setdiff1d(np.arange(solid.dof_count), fixed)
    u0 = np.zeros(solid.dof_count)
    accepted = [EquilibriumStep(0., u0, solid.evaluate(u0), 0., 0, 0, 0.)]

    def advance(target, splits, factor, initial=None):
        last = accepted[-1]
        guess = last.displacement_m
        if len(accepted) >= 2:
            earlier = accepted[-2]
            slope = (last.displacement_m - earlier.displacement_m) / (last.scale - earlier.scale)
            guess = guess + (target - last.scale) * slope
        if initial is not None:
            candidate = initial.copy()
            candidate[fixed] = target * motion
            try:
                residual = np.linalg.norm(solid.evaluate(candidate).force_n[free])
                predicted = guess.copy()
                predicted[fixed] = candidate[fixed]
                try:
                    predicted_residual = np.linalg.norm(solid.evaluate(predicted).force_n[free])
                except InvertedElement:
                    predicted_residual = float("inf")
                if residual < predicted_residual:
                    guess = candidate
            except InvertedElement:
                pass
        try:
            step = _equilibrate(solid, guess, target, fixed, free, motion, factor, reuse_tangent)
        except (RuntimeError, InvertedElement) as error:
            factor.clear()
            midpoint = last.scale + .5 * (target - last.scale)
            if splits == 0 or not last.scale < midpoint < target:
                raise PathConvergenceError(target, accepted) from error
            advance(midpoint, splits - 1, factor)
            advance(target, splits - 1, factor)
        else:
            accepted.append(step)
            if not reuse_across_steps:
                factor.invalidate()

    with ExitStack() as stack:
        factor = _TangentFactor(stack, accelerate_library, reuse_factorization_structure)
        for index, target in enumerate(targets):
            advance(float(target), 6, factor, None if guesses is None else guesses[index])
    return accepted

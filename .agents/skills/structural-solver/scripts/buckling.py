"""Linear eigenbuckling of an elastic T4/T10 solid under a prescribed preload."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, eye, kron
from scipy.sparse.linalg import LinearOperator, eigsh, splu

from assembly import TET4_DN, VOIGT_TO_TENSOR, assemble, physical_gradients, strain_displacement_matrix, tet10_dN_ref
from mesh_tet import TetMesh
from native_solver import factor_accelerate


# Exact to degree three for affine T10s with linear prestress.
_TET5_BARYCENTRIC = np.vstack((np.full(4, 0.25), np.eye(4) / 3 + 1 / 6))
_TET5_GRADIENTS = tuple(tet10_dN_ref(*point[1:]) for point in _TET5_BARYCENTRIC)
_TET5_WEIGHTS = (-4 / 5, 9 / 20, 9 / 20, 9 / 20, 9 / 20)


@dataclass
class BucklingResult:
    load_factors: np.ndarray
    modes: np.ndarray  # (mode, node, component), unit maximum nodal magnitude
    preload_reactions: np.ndarray  # (node, component), N
    preload_relative_residual: float
    eigen_relative_residuals: np.ndarray
    timings_s: dict[str, float]


def _negative_geometric_stiffness(mesh, elasticity, displacement):
    """Assemble minus the stress stiffness on each trial displacement component."""
    if mesh.order == 2:
        gradients, weights = _TET5_GRADIENTS, _TET5_WEIGHTS
    else:
        gradients, weights = (TET4_DN,), (1.0,)
    connectivity = mesh.elements[:, :len(gradients[0])]
    width = connectivity.shape[1]
    values = np.zeros((len(connectivity), width, width))
    u = displacement.reshape(-1, 3)
    for start in range(0, len(connectivity), 512):
        batch = slice(start, start + 512)
        cells = connectivity[batch]
        coordinates = mesh.nodes[cells]
        element_u = u[cells].reshape(len(cells), 3 * width, 1)
        for reference_gradient, weight in zip(gradients, weights):
            dNdx, detJ = physical_gradients(coordinates, reference_gradient, mesh.order)
            strain = strain_displacement_matrix(dNdx) @ element_u
            stress = strain[..., 0] @ elasticity.T
            tensor = stress[:, VOIGT_TO_TENSOR]
            values[batch] -= (weight * detJ / 6)[:, None, None] * (dNdx @ tensor @ dNdx.swapaxes(1, 2))
    rows = np.repeat(connectivity, width, axis=1).ravel()
    cols = np.tile(connectivity, (1, width)).ravel()
    n = len(mesh.nodes)
    scalar = coo_matrix((values.ravel(), (rows, cols)), shape=(n, n)).tocsr()
    scalar.eliminate_zeros()
    return kron(scalar, eye(3), format="csr")


def solve_buckling(
    mesh: TetMesh, elasticity: np.ndarray, prescribed_dofs: np.ndarray,
    prescribed_m: np.ndarray, *, n_modes: int = 3, accelerate_library: Path | None = None,
) -> BucklingResult:
    """@entry Compute positive multipliers of the prescribed elastic preload.

    The eigenmode perturbations are zero on each prescribed DOF. The free
    eigenproblem is (-K_geo) v = (1 / load_factor) K v.
    """
    ndof = 3 * len(mesh.nodes)
    fixed = np.asarray(prescribed_dofs)
    values = np.asarray(prescribed_m, dtype=float)
    if (fixed.ndim != 1 or fixed.dtype.kind not in "iu" or values.shape != fixed.shape
            or np.any((fixed < 0) | (fixed >= ndof)) or len(np.unique(fixed)) != len(fixed)
            or not np.isfinite(values).all() or not np.any(values)):
        raise ValueError("buckling requires unique constrained DOFs and finite, nonzero prescribed motion")
    free_mask = np.ones(ndof, dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)
    if not 0 < n_modes < len(free):
        raise ValueError("buckling mode count must be positive and below the number of free DOFs")

    start = perf_counter()
    stiffness, _ = assemble(mesh.nodes, mesh.elements, elasticity, mesh.order)
    reduced = stiffness[free][:, free]
    reduced = (reduced + reduced.T) * 0.5
    stiffness_s = perf_counter() - start

    start = perf_counter()
    if accelerate_library is None:
        # The restrained elastic matrix is symmetric positive definite.
        factor = splu(reduced.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0,
                      options={"SymmetricMode": True})
        factor_context = nullcontext(factor.solve)
    else:
        factor_context = factor_accelerate(reduced, accelerate_library)
    with factor_context as solve:
        u = np.zeros(ndof)
        u[fixed] = values
        rhs = -stiffness[free][:, fixed] @ values
        rhs_norm = np.linalg.norm(rhs)
        if not np.isfinite(rhs_norm) or rhs_norm == 0:
            raise ValueError("prescribed motion must generate a finite load on the free DOFs")
        u[free] = solve(rhs)
        reaction = stiffness @ u
        relative_residual = np.linalg.norm(reaction[free]) / rhs_norm
        preload_s = perf_counter() - start

        start = perf_counter()
        geometric = _negative_geometric_stiffness(mesh, elasticity, u)[free][:, free]
        geometric = (geometric + geometric.T) * 0.5
        geometric_s = perf_counter() - start

        start = perf_counter()
        inverse = LinearOperator(reduced.shape, matvec=solve, dtype=reduced.dtype)
        reciprocals, vectors = eigsh(
            geometric, k=n_modes, M=reduced, Minv=inverse, which="LA", tol=1e-9,
            v0=np.random.default_rng(730).standard_normal(len(free)),
        )
    sort = np.argsort(reciprocals)[::-1]
    reciprocals, vectors = reciprocals[sort], vectors[:, sort]
    if np.any(reciprocals <= 0):
        raise RuntimeError(f"only {np.count_nonzero(reciprocals > 0)} positive buckling factors found")
    gv = geometric @ vectors
    kv = (reduced @ vectors) * reciprocals
    residuals = np.linalg.norm(gv - kv, axis=0) / np.linalg.norm(gv, axis=0)
    modes = np.zeros((n_modes, ndof))
    modes[:, free] = vectors.T
    modes = modes.reshape(n_modes, -1, 3)
    modes /= np.linalg.norm(modes, axis=2).max(axis=1)[:, None, None]
    return BucklingResult(1 / reciprocals, modes, reaction.reshape(-1, 3), float(relative_residual),
                          residuals, {"elastic_assembly": stiffness_s, "preload_and_factor": preload_s,
                                      "geometric_assembly": geometric_s, "eigenmodes": perf_counter() - start})

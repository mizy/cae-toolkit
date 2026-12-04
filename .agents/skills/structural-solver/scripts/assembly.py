#!/usr/bin/env python3
"""Linear elastic FE assembly and solve for T4/T10 tetrahedra (small strain)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from orthotropic import OrthotropicMaterial

# --- materials (SI: Pa) -------------------------------------------------------
@dataclass(frozen=True)
class Material:
    name: str
    E: float
    nu: float

    def __post_init__(self):
        if not np.isfinite(self.E) or self.E <= 0 or not -1 < self.nu < 0.5:
            raise ValueError("material requires finite E > 0 and -1 < Poisson's ratio < 0.5")

    def report(self) -> dict:
        return {"name": self.name, "young_modulus_pa": self.E, "poisson_ratio": self.nu}


MATERIALS: dict[str, Material] = {
    "steel": Material("steel", 210.0e9, 0.30),
    "aluminum": Material("aluminum", 69.0e9, 0.33),
    "titanium": Material("titanium", 116.0e9, 0.34),
    "cast_iron": Material("cast_iron", 110.0e9, 0.26),
}

# --- quadrature -----------------------------------------------------------------
# 4-point symmetric rule on the reference tetrahedron (sum w = 1).
_SQRT5 = np.sqrt(5.0)
GAUSS4_RST = np.array(
    [
        [(5.0 - _SQRT5) / 20.0] * 3,
        [(5.0 + 3.0 * _SQRT5) / 20.0, (5.0 - _SQRT5) / 20.0, (5.0 - _SQRT5) / 20.0],
        [(5.0 - _SQRT5) / 20.0, (5.0 + 3.0 * _SQRT5) / 20.0, (5.0 - _SQRT5) / 20.0],
        [(5.0 - _SQRT5) / 20.0, (5.0 - _SQRT5) / 20.0, (5.0 + 3.0 * _SQRT5) / 20.0],
    ]
)
GAUSS4_W = np.full(4, 0.25)

# T4 shape function gradients in reference coords (constant).
TET4_DN = np.array(
    [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)
VOIGT_TO_TENSOR = np.array([[0, 3, 5], [3, 1, 4], [5, 4, 2]])


def elasticity_D(E: float, nu: float) -> np.ndarray:
    """Isotropic elasticity matrix (Voigt: exx, eyy, ezz, gxy, gyz, gzx)."""
    c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
    D = np.zeros((6, 6))
    D[0, 0] = D[1, 1] = D[2, 2] = 1.0 - nu
    D[0, 1] = D[0, 2] = D[1, 0] = D[1, 2] = D[2, 0] = D[2, 1] = nu
    D[3, 3] = D[4, 4] = D[5, 5] = (1.0 - 2.0 * nu) / 2.0
    return c * D


def material_elasticity(material: Material | OrthotropicMaterial) -> np.ndarray:
    """Return global engineering Voigt stiffness in Pa for a solid material."""
    if isinstance(material, OrthotropicMaterial):
        return material.stiffness_pa
    return elasticity_D(material.E, material.nu)


def tet10_dN_ref(r, s, t) -> np.ndarray:
    """Quadratic tet gradients of shape (..., 10, 3) at reference coordinates.

    Node order (gmsh/VTK): corners 0..3, edge midpoints 4..9 on edges
    (0-1, 1-2, 2-0, 0-3, 1-3, 2-3).
    """
    r, s, t = np.broadcast_arrays(r, s, t)
    l0 = 1.0 - r - s - t
    dN = np.zeros((*l0.shape, 10, 3))
    # corner nodes: N_i = L_i * (2 L_i - 1)
    dN[..., 0, :] = (1.0 - 4.0 * l0)[..., None]
    dN[..., 1, 0] = 4.0 * r - 1.0
    dN[..., 2, 1] = 4.0 * s - 1.0
    dN[..., 3, 2] = 4.0 * t - 1.0
    # edge midpoints: N = 4 L_i L_j
    dN[..., 4, 0] = 4.0 * (l0 - r)  # edge 0-1
    dN[..., 4, 1] = dN[..., 4, 2] = -4.0 * r
    dN[..., 5, 0], dN[..., 5, 1] = 4.0 * s, 4.0 * r  # edge 1-2
    dN[..., 6, 1] = 4.0 * (l0 - s)  # edge 2-0
    dN[..., 6, 0] = dN[..., 6, 2] = -4.0 * s
    dN[..., 7, 2] = 4.0 * (l0 - t)  # edge 0-3
    dN[..., 7, 0] = dN[..., 7, 1] = -4.0 * t
    dN[..., 8, 0], dN[..., 8, 2] = 4.0 * t, 4.0 * r  # edge 1-3
    dN[..., 9, 1], dN[..., 9, 2] = 4.0 * t, 4.0 * s  # edge 2-3
    return dN


TET10_GAUSS_DN = tuple(tet10_dN_ref(*point) for point in GAUSS4_RST)
TET10_CENTROID_DN = tet10_dN_ref(0.25, 0.25, 0.25)


def strain_displacement_matrix(dNdx: np.ndarray) -> np.ndarray:
    """Build strain-displacement matrices for one element or a batch."""
    x, y, z = np.moveaxis(dNdx, -1, 0)
    B = np.zeros((*dNdx.shape[:-2], 6, 3 * dNdx.shape[-2]))
    B[..., 0, 0::3] = B[..., 3, 1::3] = B[..., 5, 2::3] = x
    B[..., 1, 1::3] = B[..., 3, 0::3] = B[..., 4, 2::3] = y
    B[..., 2, 2::3] = B[..., 4, 1::3] = B[..., 5, 0::3] = z
    return B


def tetrahedron_jacobian(nodes: np.ndarray, reference_gradients: np.ndarray, order: int):
    """Use the corner map for affine tetrahedra and the full map for curved T10s."""
    affine = nodes[..., 1:4, :] - nodes[..., :1, :]
    if order == 1:
        return affine
    a, b = (0, 1, 2, 0, 1, 2), (1, 2, 0, 3, 3, 3)
    midpoints = .5 * (nodes[..., a, :] + nodes[..., b, :])
    straight = np.all(nodes[..., 4:10, :] == midpoints, axis=(-2, -1))
    if np.all(straight):
        return affine
    curved = reference_gradients.T @ (nodes - nodes[..., :1, :])
    return np.where(straight[..., None, None], affine, curved)


def physical_gradients(nodes: np.ndarray, reference_gradients: np.ndarray, order: int):
    J = tetrahedron_jacobian(nodes, reference_gradients, order)
    detJ = np.linalg.det(J)
    if not np.all(np.isfinite(detJ) & (detJ > 0)):
        raise RuntimeError(f"non-positive or non-finite Jacobian {np.min(detJ):.3e} in order-{order} element")
    return reference_gradients @ np.swapaxes(np.linalg.inv(J), -1, -2), detJ


def element_stiffness(nodes: np.ndarray, D: np.ndarray, order: int) -> np.ndarray:
    """Element stiffness for coordinates shaped (..., nodes per element, 3)."""
    ndof = 3 * nodes.shape[-2]
    Ke = np.zeros((*nodes.shape[:-2], ndof, ndof))
    if order == 2:
        gradients, weights = TET10_GAUSS_DN, GAUSS4_W
    else:
        gradients, weights = (TET4_DN,), (1.0,)
    for dN, weight in zip(gradients, weights):
        dNdx, detJ = physical_gradients(nodes, dN, order)
        B = strain_displacement_matrix(dNdx)
        Ke += (weight * detJ)[..., None, None] * (np.swapaxes(B, -1, -2) @ D @ B)
    return Ke / 6.0


def assemble(nodes: np.ndarray, elements: np.ndarray, D: np.ndarray, order: int, *,
             element_stiffness_scale: np.ndarray | None = None):
    """Assemble the global CSR stiffness and per-element volumes.

    An optional positive scale multiplies the constitutive matrix in each element.
    """
    if element_stiffness_scale is not None:
        element_stiffness_scale = np.asarray(element_stiffness_scale, dtype=float)
        if (element_stiffness_scale.shape != (len(elements),)
                or not np.all(np.isfinite(element_stiffness_scale) & (element_stiffness_scale > 0.))):
            raise ValueError("element_stiffness_scale requires one finite positive scalar per element")
    ndof = 3 * len(nodes)
    nn = 10 if order == 2 else 4
    local_dofs = 3 * nn
    index_type = np.int32 if ndof <= np.iinfo(np.int32).max else np.int64
    connectivity = elements[:, :nn].astype(index_type, copy=False)
    dofs = (3 * connectivity[..., None] + np.arange(3, dtype=index_type)).reshape(-1, local_dofs)
    values = np.empty((len(elements), local_dofs, local_dofs))
    volumes = np.empty(len(elements))
    centroid_dN = TET10_CENTROID_DN if order == 2 else TET4_DN
    # Bound temporary dense matrices while assembling all sparse entries once.
    batch_size = 512
    for start in range(0, len(elements), batch_size):
        batch = slice(start, start + batch_size)
        coordinates = nodes[connectivity[batch]]
        values[batch] = element_stiffness(coordinates, D, order)
        if element_stiffness_scale is not None:
            values[batch] *= element_stiffness_scale[batch, None, None]
        volumes[batch] = np.linalg.det(tetrahedron_jacobian(coordinates, centroid_dN, order)) / 6.0
    rows = np.repeat(dofs, local_dofs, axis=1).ravel()
    cols = np.tile(dofs, (1, local_dofs)).ravel()
    K = coo_matrix((values.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsr()
    K.eliminate_zeros()
    return K, volumes


def apply_dirichlet(K, b: np.ndarray, fixed: np.ndarray) -> tuple:
    """Apply homogeneous constraints in CSR and retain unit fixed diagonals."""
    fixed = np.unique(fixed)
    constrained = K.tocsr(copy=True)
    fixed_mask = np.zeros(constrained.shape[0], dtype=bool)
    fixed_mask[fixed] = True
    fixed_rows = np.repeat(fixed_mask, np.diff(constrained.indptr))
    constrained.data[fixed_rows | fixed_mask[constrained.indices]] = 0
    constrained.eliminate_zeros()
    identity = csr_matrix((np.ones(len(fixed), dtype=constrained.dtype), (fixed, fixed)), shape=constrained.shape)
    b = b.copy()
    b[..., fixed] = 0.0
    return constrained + identity, b


def solve_linear(nodes, elements, D, order, load_vector, fixed_dofs, mat):
    """Full linear static solve. Returns result dict."""
    ndof = 3 * len(nodes)
    K, volumes = assemble(nodes, elements, D, order)
    Kc, bc = apply_dirichlet(K, load_vector, fixed_dofs)
    u = spsolve(Kc, bc)
    # reaction forces at fixed DOFs (sign: force applied BY supports)
    r_full = K @ u - load_vector
    strain_energy = 0.5 * float(u @ (K @ u))
    return {
        "u": u,
        "K": K,
        "reactions": r_full,
        "volumes": volumes,
        "strain_energy": strain_energy,
        "fixed_dofs": fixed_dofs,
    }


def element_stress(nodes, elements, order, D, u, volumes) -> np.ndarray:
    """Node-averaged Voigt stress (6,) per node, volume-weighted."""
    n = len(nodes)
    acc = np.zeros((n, 6))
    wacc = np.zeros(n)
    for e, conn in enumerate(elements):
        nn = 10 if order == 2 else 4
        xe = nodes[conn[:nn]]
        ue = u[3 * conn[:nn][:, None] + np.arange(3)[None, :]].ravel()
        vol = volumes[e]
        sig = None
        if order == 2:
            sig = np.zeros(6)
            for dN, w in zip(TET10_GAUSS_DN, GAUSS4_W):
                dNdx, _ = physical_gradients(xe, dN, order)
                B = strain_displacement_matrix(dNdx)
                sig += w * (D @ (B @ ue))
        else:
            dNdx, _ = physical_gradients(xe, TET4_DN, order)
            B = strain_displacement_matrix(dNdx)
            sig = D @ (B @ ue)
        acc[conn[:nn]] += vol * sig
        wacc[conn[:nn]] += vol
    return acc / wacc[:, None]


def von_mises(sigma: np.ndarray) -> np.ndarray:
    sxx, syy, szz = sigma[:, 0], sigma[:, 1], sigma[:, 2]
    txy, tyz, tzx = sigma[:, 3], sigma[:, 4], sigma[:, 5]
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (txy**2 + tyz**2 + tzx**2)
    )

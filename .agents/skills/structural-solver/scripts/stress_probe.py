"""Evaluate finite-element stress over fixed physical boxes inside a solid."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from assembly import TET4_DN, strain_displacement_matrix, tet10_dN_ref, von_mises


def parse_stress_probe(spec: str) -> np.ndarray:
    """Parse a lower and upper XYZ corner in the requested length units."""
    try:
        bounds = np.array([[float(value) for value in corner.split(",")] for corner in spec.split(":")])
    except ValueError as error:
        raise ValueError("stress probe requires xmin,ymin,zmin:xmax,ymax,zmax") from error
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or not np.all(bounds[0] < bounds[1]):
        raise ValueError("stress probe requires finite lower and upper XYZ corners, with lower < upper")
    return bounds


def _box_quadrature(order):
    points, weights = np.polynomial.legendre.leggauss(order)
    coordinates = np.stack(np.meshgrid(points, points, points, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = np.einsum("i,j,k->ijk", weights, weights, weights).ravel() / 8
    return coordinates, weights


BOX_POINTS, BOX_WEIGHTS = _box_quadrature(12)
TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def _shape_and_gradient(coordinates):
    bary = np.column_stack((1 - coordinates.sum(axis=1), coordinates))
    midsides = [4 * bary[:, a] * bary[:, b] for a, b in TET_EDGES]
    shape = np.column_stack((bary * (2 * bary - 1), *midsides))
    return shape, tet10_dN_ref(*coordinates.T)


def _mapping_solve(jacobian, error):
    determinant = np.linalg.det(jacobian)
    valid = np.isfinite(determinant) & (determinant != 0)
    result = np.full_like(error, np.nan)
    result[valid] = np.linalg.solve(jacobian[valid], error[valid, :, None])[..., 0]
    return result


def _tet_gradients(points, coordinates, order):
    """Return physical shape gradients for points inside the given cells."""
    origin = coordinates[:, 0]
    affine_jacobian = np.swapaxes(coordinates[:, 1:4] - origin[:, None, :], -1, -2)
    reference = _mapping_solve(affine_jacobian, points - origin)
    located = np.isfinite(reference).all(axis=1)
    if order == 2:
        located[:] = False
        scale = np.linalg.norm(np.ptp(coordinates, axis=1), axis=1)
        for iteration in range(12):
            active = np.flatnonzero(~located & np.isfinite(reference).all(axis=1))
            if not len(active):
                break
            shape, dn_ref = _shape_and_gradient(reference[active])
            selected = coordinates[active]
            error = np.einsum("ij,ijk->ik", shape, selected) - points[active]
            hit = np.linalg.norm(error, axis=1) <= 1e-9 * scale[active]
            located[active[hit]] = True
            if iteration < 11 and np.any(~hit):
                jacobian = np.swapaxes(dn_ref[~hit], -1, -2) @ selected[~hit]
                reference[active[~hit]] -= _mapping_solve(np.swapaxes(jacobian, -1, -2), error[~hit])
    inside = located & (reference >= -1e-8).all(axis=1) & (reference.sum(axis=1) <= 1 + 1e-8)
    dn_ref = TET4_DN if order == 1 else tet10_dN_ref(*reference[inside].T)
    jacobian = np.swapaxes(dn_ref, -1, -2) @ coordinates[inside]
    det = np.linalg.det(jacobian)
    valid = np.isfinite(det) & (det > 0)
    inside[np.flatnonzero(inside)] &= valid
    if order == 2:
        dn_ref = dn_ref[valid]
    gradient = dn_ref @ np.swapaxes(np.linalg.inv(jacobian[valid]), -1, -2)
    return gradient, inside


def _tet_bounds(mesh, width):
    corners = mesh.nodes[mesh.elements[:, :4]]
    if width == 10:
        # The quadratic Bézier control hull encloses the curved tetrahedron.
        midsides = mesh.nodes[mesh.elements[:, 4:10]]
        midpoints = np.stack([(corners[:, a] + corners[:, b]) / 2 for a, b in TET_EDGES], axis=1)
        corners = np.concatenate((corners, 2 * midsides - midpoints), axis=1)
    return corners.min(axis=1), corners.max(axis=1)


def _locate_probe(mesh, points, lower, upper, width):
    possible = np.flatnonzero(((lower <= points.max(axis=0)) & (upper >= points.min(axis=0))).all(axis=1))
    if not len(possible):
        raise ValueError("quadrature points are outside the solid")
    bounds_min, bounds_max = lower[possible], upper[possible]
    # Cap temporary point-cell comparisons for a wide probe on a fine grid.
    chunk_size = max(1, 262144 // len(possible))
    connections, gradients = [], []
    for start in range(0, len(points), chunk_size):
        chunk = points[start:start + chunk_size]
        sample, candidate = np.nonzero(((bounds_min <= chunk[:, None, :]) &
                                       (chunk[:, None, :] <= bounds_max)).all(axis=2))
        conn = mesh.elements[possible[candidate], :width]
        gradient, inside = _tet_gradients(chunk[sample], mesh.nodes[conn], mesh.order)
        located, first = np.unique(sample[inside], return_index=True)
        if len(located) != len(chunk):
            raise ValueError("quadrature points are outside the solid or in an invalid element")
        connections.append(conn[inside][first])
        gradients.append(gradient[first])
    return np.concatenate(connections), np.concatenate(gradients)


@dataclass(frozen=True)
class StressProbe:
    bounds: np.ndarray
    connectivity: np.ndarray
    operators: np.ndarray

    def evaluate(self, displacement, elasticity, stress_factor):
        local = displacement.reshape(-1, 3)[self.connectivity].reshape(len(self.connectivity), -1, 1)
        stress = (self.operators @ local)[..., 0] @ elasticity.T
        if not np.isfinite(stress).all():
            raise ValueError("stress probe produced a non-finite stress")
        return {"bounds": self.bounds.tolist(), "sample_count": len(stress),
                "mean_von_mises": float(BOX_WEIGHTS @ von_mises(stress)) * stress_factor,
                "mean_stress_tensor": (BOX_WEIGHTS @ stress * stress_factor).tolist()}


def compile_stress_probes(mesh, probes, length_factor):
    """Locate and differentiate fixed probes once for any number of load cases."""
    if not probes:
        return []
    width = 10 if mesh.order == 2 else 4
    lower, upper = _tet_bounds(mesh, width)
    margin = np.linalg.norm(upper - lower, axis=1)[:, None] * 1e-9
    lower -= margin
    upper += margin
    result = []
    for index, bounds in enumerate(probes, 1):
        start, end = bounds / length_factor
        points = (end + start) / 2 + BOX_POINTS * ((end - start) / 2)
        try:
            conn, gradient = _locate_probe(mesh, points, lower, upper, width)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise ValueError(f"stress probe {index}: {error}") from error
        result.append(StressProbe(bounds, conn, strain_displacement_matrix(gradient)))
    return result


def evaluate_stress_probes(mesh, displacement, elasticity, probes, length_factor, stress_factor):
    """@entry Return volume-averaged stresses in the report's length and stress units."""
    return [probe.evaluate(displacement, elasticity, stress_factor)
            for probe in compile_stress_probes(mesh, probes, length_factor)]

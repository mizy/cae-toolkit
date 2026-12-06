"""Manufactured validation of staggered interpolation and independent flux integration."""

import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "scripts/external-accuracy")
)
from immersed_wall_audit import (
    area_metrics,
    mass_balance,
    raw_interpolation,
    surface_quadrature,
)


def staggered_affine(edges, matrix, constant):
    centres = [(e[1:] + e[:-1]) / 2 for e in edges]
    faces = []
    for component in range(3):
        axes = [edges[k] if k == component else centres[k] for k in range(3)]
        z, y, x = np.meshgrid(*axes[::-1], indexing="ij")
        points = np.stack((x, y, z), axis=-1)
        faces.append(points @ matrix[component] + constant[component])
    return faces


def test_native_face_interpolation_reproduces_oblique_affine_field():
    edges = tuple(np.array(a) for a in ([0, 1, 2, 4], [0, 0.5, 2], [0, 0.2, 1, 1.5]))
    matrix = np.array([[1.0, 1.75, 0.5], [-1.75, 0.5, 0.5], [0.5, -0.25, -0.25]])
    base = np.array([2, -1, 0.25])
    points = np.array([[0.89, 0.78, 0.42], [1.98, 0.92, 0.71], [1.25, 0.06, 1.13]])
    observed, continued = raw_interpolation(
        edges, staggered_affine(edges, matrix, base), points
    )
    np.testing.assert_allclose(observed, points @ matrix.T + base, atol=1e-14)
    np.testing.assert_array_equal(continued, [False, False, True])


def test_full_domain_flux_closes_including_voxel_solid_and_all_outer_planes():
    edges = tuple(np.array(a) for a in ([0, 1, 2, 4], [0, 0.5, 2], [0, 0.2, 1, 1.5]))
    faces = staggered_affine(edges, np.diag([1, 0.5, -0.25]), [2, 0, 0])
    solid = np.zeros((3, 2, 3), dtype=bool)
    solid[1, 0, 2] = True
    report, speed, inlet_flow = mass_balance(edges, faces, solid, density=1.25)
    np.testing.assert_allclose(
        [
            speed,
            inlet_flow,
            report["outlet_mass_flow_kg_s"],
            report["all_boundary_net_outward_flow_m3_s"],
            report["port_mismatch_m3_s"],
            report["integrated_all_cell_divergence_m3_s"],
            report["max_abs_voxel_solid_divergence_s_inv"],
        ],
        [2, 6, 22.5, 15, 12, 15, 1.25],
    )
    assert report["all_boundary_to_all_cell_closes"]


def test_signed_wall_flux_cannot_hide_normal_leakage_and_tangential_slip():
    cube = trimesh.creation.box()
    points, normals, area = surface_quadrature(cube.triangles, np.full(3, 0.2))
    velocity = np.broadcast_to([2, 0, 0], points.shape)
    inside = np.zeros(len(points), dtype=bool)
    metrics = area_metrics(velocity, normals, area, 2, 8, inside, inside)
    np.testing.assert_allclose(
        [
            metrics["area_m2"],
            metrics["signed_body_outward_flux_m3_s"],
            metrics["absolute_leakage_m3_s"],
            metrics["normal"]["rms_over_inlet_speed"],
            metrics["tangential"]["rms_over_inlet_speed"],
        ],
        [6, 0, 4, np.sqrt(1 / 3), np.sqrt(2 / 3)],
        atol=1e-14,
    )

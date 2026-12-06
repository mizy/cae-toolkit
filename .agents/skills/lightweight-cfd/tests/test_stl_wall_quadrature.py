import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from stl_wall_quadrature import wall_markers


def test_graded_quadrature_is_independent_of_planar_tessellation():
    axes = tuple(np.asarray(a) for a in ([0, 0.31, 0.67, 1], [0, 0.3, 1], [0, 0.12, 0.56, 1]))

    def triangulate(divisions):
        edges = np.linspace(0, 1, divisions + 1)
        triangles = []
        for x0, x1 in zip(edges[:-1], edges[1:]):
            for z0, z1 in zip(edges[:-1], edges[1:]):
                a, b, c, d = (x0, 0.3, z0), (x1, 0.3, z0), (x1, 0.3, z1), (x0, 0.3, z1)
                triangles.extend(((a, b, c), (a, c, d)))
        return triangles

    expected = [
        [(x0 + x1) / 2, 0.3, (z0 + z1) / 2, (x1 - x0) * (z1 - z0)]
        for x0, x1 in zip(axes[0][:-1], axes[0][1:])
        for z0, z1 in zip(axes[2][:-1], axes[2][1:])
    ]
    np.testing.assert_allclose(wall_markers(triangulate(1), axes), expected, rtol=0, atol=1e-13)
    np.testing.assert_allclose(wall_markers(triangulate(24), axes), expected, rtol=0, atol=1e-13)


def test_sloped_triangle_preserves_area_and_first_moment():
    axes = tuple(np.asarray(a) for a in ([0, 0.3, 0.7, 1], [0, 0.2, 0.8, 1], [0, 0.4, 0.7, 1]))
    triangle = np.array([[0, 0, 0.3], [1, 0, 0.7], [0, 1, 0.8]])
    markers = np.asarray(wall_markers([triangle], axes))
    area = 0.5 * np.linalg.norm(np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0]))
    x, y, z, weights = markers.T

    assert len(markers) > 5
    np.testing.assert_allclose(weights.sum(), area, rtol=0, atol=1e-13)
    np.testing.assert_allclose(weights @ markers[:, :3], area * triangle.mean(axis=0), atol=1e-13)
    np.testing.assert_allclose(z, 0.3 + 0.4 * x + 0.5 * y, rtol=0, atol=1e-13)


def test_floor_contact_excludes_downward_caps_and_preserves_exposed_walls():
    axes = tuple(np.array([0, 1]) for _ in range(3))
    triangles = np.array([
        [(0, 0, 0), (1, 0, 0), (0, 0, 1)],  # Downward floor cap.
        [(0, 0.2, 0), (1, 0.2, 0), (0, 0.2, 1)],  # Exposed downward face.
        [(0.25, 0, 0), (0.25, 1, 0), (0.25, 0, 1)],  # Side meets the floor.
        [(0.75, 0, 0), (0.75, 0, 1), (0.75, 1, 0)],  # Opposite side in the same cell.
    ])
    expected = [
        [0.75, 1 / 3, 1 / 3, 0.5],
        [0.25, 1 / 3, 1 / 3, 0.5],
        [1 / 3, 0.2, 1 / 3, 0.5],
    ]
    np.testing.assert_allclose(wall_markers(triangles, axes), expected, rtol=0, atol=1e-13)

import numpy as np
import pytest

from assembly import elasticity_D
from buckling import solve_buckling
from mesh_tet import build_tet_mesh


def test_fixed_column_matches_euler_and_is_independent_of_reference_shortening():
    mesh = build_tet_mesh("box:4,4,120", 2.5, 2, "mm")
    top = np.isclose(mesh.nodes[:, 2], 0.12)
    ends = top | np.isclose(mesh.nodes[:, 2], 0.)
    fixed = np.flatnonzero(ends.repeat(3))
    values = np.where(top[fixed // 3] & (fixed % 3 == 2), -0.00005, 0.)
    elasticity = elasticity_D(2.4e9, 0.)
    first = solve_buckling(mesh, elasticity, fixed, values, n_modes=2)
    doubled = solve_buckling(mesh, elasticity, fixed, 2 * values, n_modes=2)
    force = -first.preload_reactions[top, 2].sum()
    critical = force * first.load_factors
    euler = 4 * np.pi**2 * 2.4e9 * (0.004**4 / 12) / 0.12**2
    assert critical[0] == pytest.approx(euler, rel=0.02)
    assert critical[1] == pytest.approx(critical[0], rel=0.002)
    np.testing.assert_allclose(first.load_factors, 2 * doubled.load_factors, rtol=1e-8)
    np.testing.assert_allclose(first.preload_reactions * 2, doubled.preload_reactions, rtol=1e-10)
    np.testing.assert_allclose(first.modes[:, ends], 0.)
    np.testing.assert_allclose(np.linalg.norm(first.modes, axis=2).max(axis=1), 1.)
    assert first.preload_relative_residual < 1e-9
    assert first.eigen_relative_residuals.max() < 1e-7

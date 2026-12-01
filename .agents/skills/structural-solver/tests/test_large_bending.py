import numpy as np
import pytest
from scipy.integrate import solve_bvp

from benchmark_large_bending import elastica


def test_elastica_has_the_linear_slender_beam_limit():
    load, _, shape = elastica(1e-4, [0., .5, 1.])
    assert load / 3e-4 == pytest.approx(1., rel=1e-6)
    assert shape[0].tolist() == [0., 0.]
    assert shape[-1, 1] == pytest.approx(1e-4, abs=1e-12)


def test_elastica_quadrature_matches_independent_boundary_value_solution():
    displacement = .60
    stations = np.linspace(0., 1., 9)

    def derivatives(_, state, params):
        angle, rotation_rate, _, _ = state
        return np.vstack((rotation_rate, -params[0] * np.cos(angle), np.cos(angle), np.sin(angle)))

    def boundary(left, right, _):
        return np.array([left[0], right[1], left[2], left[3], right[3] - displacement])

    initial = np.array([1.8 * (stations - .5 * stations**2), 1.8 * (1 - stations),
                        .76 * stations, displacement * stations**2])
    independent = solve_bvp(derivatives, boundary, stations, initial, p=[3.], tol=1e-9, max_nodes=4000)
    assert independent.success
    load, angle, shape = elastica(displacement, stations)
    assert load == pytest.approx(independent.p[0], rel=1e-8)
    assert angle == pytest.approx(independent.y[0, -1], rel=1e-8)
    np.testing.assert_allclose(shape, independent.sol(stations)[2:].T, atol=1e-8)

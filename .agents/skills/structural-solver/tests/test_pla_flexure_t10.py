import numpy as np
import pytest

from benchmark_pla_flexure import ThreePointBendGeometry, make_mesh, nodal_conditions
from benchmark_pla_flexure_holdout import LINEAR_FIT_MM, STATIONS
from benchmark_pla_flexure_t10 import fit_seated_path


def test_heldout_coupon_mesh_places_drive_and_support_lines_at_published_dimensions(tmp_path):
    geometry = ThreePointBendGeometry(154., 12.7, 8., 128.)
    nodes, _ = make_mesh(tmp_path / "bar.msh", 5., geometry)
    fixture, _ = nodal_conditions(nodes, geometry)
    support_dofs = np.asarray(fixture["fixed_dofs"])
    supports = nodes[support_dofs[support_dofs % 3 == 2] // 3] * 1000
    assert set(np.round(supports[:, 0], 8)) == {-64., 64.}
    np.testing.assert_allclose(supports[:, 2], 0.)
    driver = nodes[fixture["load_nodes"]] * 1000
    np.testing.assert_allclose(driver[:, 0], 0.)
    np.testing.assert_allclose(driver[:, 2], 8.)
    np.testing.assert_allclose(driver[[0, -1], 1], [0., 12.7])


def test_seated_path_recovers_preload_and_elastic_force_scaling():
    travel = np.linspace(0., 8., 65)
    force = 31. * travel * (1. + .004 * travel**2)
    scale = 1.08
    seating = 20.
    origin = np.interp(seating, scale * force, travel)
    fit = LINEAR_FIT_MM
    increase = np.interp(origin + fit, travel, scale * force) - seating
    slope = fit @ increase / (fit @ fit)
    prediction, fitted_origin, fitted_scale = fit_seated_path(travel, force, seating, slope, STATIONS)
    assert fitted_scale == pytest.approx(scale)
    assert fitted_origin == pytest.approx(origin)
    assert prediction[0] == pytest.approx(seating)
    np.testing.assert_allclose(prediction, np.interp(origin + STATIONS, travel, scale * force))

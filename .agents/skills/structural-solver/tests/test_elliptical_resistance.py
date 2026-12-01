from math import pi

import numpy as np
import pytest

from benchmark_elliptical_resistance import holdout_calibration
from benchmark_elliptical_tube_transfer import ellipse_profiles, section_area
from elliptical_resistance import equivalent_diameter_critical_stress_mpa, resistance_reduction, section_resistance_n


def test_offset_area_matches_circle_and_independent_polygon_integration():
    assert section_area((30., 30., 2.)) == pytest.approx(pi * (15**2 - 13**2))
    dims = (105.07, 35.01, 2.72)
    outside, inside = ellipse_profiles(dims, 8192)
    def polygon_area(loop):
        x, y = loop.T
        return .5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))
    assert section_area(dims) == pytest.approx(polygon_area(outside) - polygon_area(inside), rel=2e-7)
    with pytest.raises(ValueError, match="radius of curvature"):
        section_area((100., 25., 4.))


def test_published_steel_design_example_and_piecewise_limits():
    # McCann et al. (2016), Example 2, using the printed equations and inputs.
    critical = equivalent_diameter_critical_stress_mpa(500., 250., 8., 216400., .3)
    assert critical == pytest.approx(2096., abs=1.)
    assert section_resistance_n(9492., 2., critical, 413., 1.58 / 8) == pytest.approx(3523000., rel=.001)
    assert resistance_reduction(.288, 1., 0.) == 1.
    assert resistance_reduction(2., 1., 0.) == pytest.approx(.62 / 4.)
    assert resistance_reduction(.288 + 1e-9, 2., .05) == pytest.approx(1., abs=1e-8)


def test_held_out_peak_cannot_change_its_prediction():
    rows = {
        "A": {"batch": "first", "published_peak_n": 80.,
              "predictions_n": {"geometry_only_elastic_material_cap": 100.}},
        "B": {"batch": "second", "published_peak_n": 90.,
              "predictions_n": {"geometry_only_elastic_material_cap": 100.}},
    }
    group = lambda row: row["batch"]
    before = holdout_calibration(rows, group)["folds"]["first"]
    rows["A"]["published_peak_n"] = 81.
    after = holdout_calibration(rows, group)["folds"]["first"]
    assert before["training"] == ["B"]
    assert before["estimated_n"] == after["estimated_n"] == {"A": 90.}
    assert before["scores"] != after["scores"]

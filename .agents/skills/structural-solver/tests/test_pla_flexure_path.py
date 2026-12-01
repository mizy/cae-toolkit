import numpy as np
import pytest

from benchmark_pla_flexure import SPAN_MM, TENSILE_E_MPA, THICKNESS_MM, WIDTH_MM
from benchmark_pla_flexure_path import STRAIN_TO_TRAVEL, STRESS_TO_FORCE, roller_force


@pytest.mark.parametrize("radius", [0., 2.5, 5.])
def test_roller_geometry_has_the_small_displacement_beam_limit(radius):
    travel = 1e-5
    inertia = WIDTH_MM * THICKNESS_MM**3 / 12
    expected = 48 * TENSILE_E_MPA * inertia * travel / SPAN_MM**3
    result = roller_force(travel, radius)
    assert result["load_n"] == pytest.approx(expected, rel=2e-6)
    assert result["half_arc_mm"] == pytest.approx(SPAN_MM / 2, abs=1e-5)


def test_apparent_stress_and_strain_convert_to_the_linear_deflection_law():
    strain = .005
    load = TENSILE_E_MPA * strain * STRESS_TO_FORCE
    travel = strain * STRAIN_TO_TRAVEL
    expected = 48 * TENSILE_E_MPA * WIDTH_MM * THICKNESS_MM**3 / (12 * SPAN_MM**3)
    np.testing.assert_allclose(load / travel, expected)

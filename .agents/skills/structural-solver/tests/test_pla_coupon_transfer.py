import numpy as np
import pytest

from benchmark_pla_coupon_transfer import CouponCurve, THICKNESS_MM, WIDTH_MM, bend_section, section_path
from benchmark_pla_flexure_path import roller_force


def _elastic(modulus, maximum_strain=.05):
    return CouponCurve(np.array([0., maximum_strain]), np.array([0., modulus * maximum_strain]))


def test_section_matches_bimodular_elastic_solution():
    et, ec = 2450., 1370.
    model = section_path(_elastic(et), _elastic(ec), .022, thickness=THICKNESS_MM, width=WIDTH_MM, samples=13)
    inertia = WIDTH_MM * THICKNESS_MM**3 / 12
    equivalent_e = 4 * et * ec / (np.sqrt(et) + np.sqrt(ec))**2
    np.testing.assert_allclose(model["moment_nmm"][1:] / model["curvature_per_mm"][1:] / inertia,
                               equivalent_e, rtol=5e-11)
    np.testing.assert_allclose(model["compressive_strain"][1:] / model["tensile_strain"][1:],
                               np.sqrt(et / ec), rtol=5e-11)
    assert model["max_axial_residual_n"] < 1e-8


def test_section_obeys_the_compression_data_limit():
    model = section_path(_elastic(2450.), _elastic(1370., .008), .022,
                         thickness=THICKNESS_MM, width=WIDTH_MM, samples=9)
    assert model["limit"] == "compressive yield strain"
    assert model["compressive_strain"][-1] == pytest.approx(.008)
    assert model["tensile_strain"][-1] < .008


def test_nonlinear_integration_recovers_the_linear_material_roller_elastica():
    modulus = 2400.
    model = section_path(_elastic(modulus), _elastic(modulus), .022,
                         thickness=THICKNESS_MM, width=WIDTH_MM, samples=13)
    for sample in bend_section(model, 2.5)[1:]:
        expected = roller_force(sample["travel_mm"], 2.5, modulus)["load_n"]
        assert sample["load_n"] == pytest.approx(expected, rel=1e-8)

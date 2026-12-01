"""Constitutive rotation and all normal/shear fields in the native solid solve."""
import numpy as np
import pytest

from assembly import assemble, elasticity_D
from boundary import face_nodes
from mesh_tet import build_tet_mesh
from orthotropic import OrthotropicMaterial
from solve import NATIVE_BIN, solve_core


PROPERTIES = {
    "young_moduli_mpa": [3200, 2400, 1850],
    "poisson_ratios": {"12": 0.30, "13": 0.24, "23": 0.27},
    "shear_moduli_mpa": {"12": 1000, "13": 710, "23": 650},
}


def axes_at(angle):
    c, s = np.cos(angle), np.sin(angle)
    return [[c, 0, -s], [0, 1, 0], [s, 0, c]]


def test_rotated_compliance_matches_uniaxial_analytical_formula():
    angle = np.deg2rad(37)
    mat = OrthotropicMaterial.from_properties({**PROPERTIES, "axes": axes_at(angle)})
    c, s = np.cos(angle), np.sin(angle)
    e1, _, e3 = PROPERTIES["young_moduli_mpa"]
    g13 = PROPERTIES["shear_moduli_mpa"]["13"]
    nu13 = PROPERTIES["poisson_ratios"]["13"]
    compliance = c**4 / e1 + s**4 / e3 + (1 / g13 - 2 * nu13 / e1) * c**2 * s**2
    assert np.linalg.inv(mat.stiffness_pa)[0, 0] * 1e6 == pytest.approx(compliance, rel=1e-12)
    assert np.linalg.cholesky(mat.stiffness_pa).shape == (6, 6)


def test_orthotropic_isotropic_limit_is_invariant_under_rotation():
    e, nu = 2400, 0.36
    mat = OrthotropicMaterial.from_properties({
        "young_moduli_mpa": [e] * 3, "poisson_ratios": dict.fromkeys(("12", "13", "23"), nu),
        "shear_moduli_mpa": dict.fromkeys(("12", "13", "23"), e / (2 * (1 + nu))),
        "axes": axes_at(0.7),
    })
    np.testing.assert_allclose(mat.stiffness_pa, elasticity_D(e * 1e6, nu), rtol=1e-13, atol=1e-6)


@pytest.mark.parametrize(("change", "message"), [
    ({"axes": [[1, 0, 0], [0, 1, 0], [0, 0, -1]]}, "right-handed"),
    ({"poisson_ratios": {"12": 1.4, "13": 0.24, "23": 0.27}}, "positive definite"),
])
def test_rejects_invalid_material_contract(change, message):
    with pytest.raises(ValueError, match=message):
        OrthotropicMaterial.from_properties({**PROPERTIES, **change})


def test_native_solves_manufactured_rotated_normal_and_shear_fields():
    mat = OrthotropicMaterial.from_properties({**PROPERTIES, "axes": axes_at(0.63)})
    mesh = build_tet_mesh("box:30,10,8", 4, 2, "mm")
    # This affine displacement vanishes at x=0 and produces three nonzero strains.
    coefficients = np.array([0.0011, -0.0022, 0.00034])
    expected_u = (mesh.nodes[:, :1] * coefficients).ravel()
    K, _ = assemble(mesh.nodes, mesh.elements, mat.stiffness_pa, 2)
    rhs = K @ expected_u
    fixed = (3 * face_nodes(mesh.nodes, "x_min")[:, None] + np.arange(3)).ravel()
    loaded = np.flatnonzero(np.linalg.norm(rhs.reshape(-1, 3), axis=1) > 1e-6)
    u, stress, summary = solve_core(mesh.nodes, mesh.elements, 2, mat, rhs, fixed, ["x_min"], [], "cpu",
                                    cad_load_nodes=loaded)
    if NATIVE_BIN.is_file():
        assert summary["native"]["backend"] == "cpu"
    strain = np.array([coefficients[0], 0, 0, coefficients[1], 0, coefficients[2]])
    expected_stress = mat.stiffness_pa @ strain
    np.testing.assert_allclose(u, expected_u, atol=1e-12, rtol=1e-7)
    np.testing.assert_allclose(stress, np.broadcast_to(expected_stress, stress.shape), atol=1e-4, rtol=1e-8)

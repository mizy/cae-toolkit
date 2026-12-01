"""Validate browser inputs against assembled FEM equations and boundary semantics."""
import json
import subprocess

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import export_web_case
from assembly import apply_dirichlet
from export_web_case import export_case


def test_export_multiple_loads_and_reference(tmp_path):
    output = tmp_path / "beam.json"
    metadata = export_case("box:0.1,0.01,0.01", "m", 0.01, 1, "steel",
                           ["x_min", "x_min"], ["x_max: fx=50", "x_max: fz=-100"], output)
    case = json.loads(output.read_text())
    matrix = csr_matrix((case["values"], case["colIdx"], case["rowPtr"]))
    rhs, u = np.array(case["rhs"]), np.array(case["reference"])
    assert np.linalg.norm(matrix @ u - rhs) / np.linalg.norm(rhs) < 1e-9
    assert np.allclose(rhs.reshape(-1, 3).sum(axis=0), [50, 0, -100])
    assert np.asarray(case["coordinates"]).shape == (len(rhs) // 3, 3)
    assert metadata["coordinate_unit"] == metadata["displacement_unit"] == "m"
    assert len(metadata["loads"]) == 2
    assert metadata["load_distribution"] == "equal nodal forces"
    assert metadata["reference_solver"] == "SciPy spsolve"
    assert "reuseReference" not in case


@pytest.mark.parametrize("load", ["x_min: fx=100", "y_max: fz=-100"])
def test_reject_load_on_or_intersecting_fixed_face(tmp_path, load):
    with pytest.raises(ValueError, match="overlaps a fixed face"):
        export_case("box:0.1,0.01,0.01", "m", 0.01, 1, "steel",
                    "x_min", load, tmp_path / "bad.json")


def test_dirichlet_preserves_free_couplings_and_original_reaction_inputs():
    dense = np.array([[4., -1., 0., 0.], [-1., 5., 0., -2.], [0., 0., 0., 0.], [0., -2., 0., 6.]])
    original = csr_matrix(dense)
    rhs = np.array([1., 2., 3., 4.])
    matrix, force = apply_dirichlet(original, rhs, np.array([2, 0, 2]))
    expected = np.array([[1., 0., 0., 0.], [0., 5., 0., -2.], [0., 0., 1., 0.], [0., -2., 0., 6.]])
    np.testing.assert_array_equal(matrix.toarray(), expected)
    np.testing.assert_array_equal(force, [0., 2., 0., 4.])
    np.testing.assert_array_equal(original.toarray(), dense)
    np.testing.assert_array_equal(rhs, [1., 2., 3., 4.])


def test_two_compliant_drives_match_an_explicit_spring_matrix():
    dense = np.array([[5., -1., 0.5], [-1., 6., -2.], [0.5, -2., 7.]])
    rhs = np.array([[1., 0., 4.], [0., 0., 0.], [0., 0., 0.]])
    command = np.array([[0., .1, -.2], [0., 0., 0.], [0., -.05, .15]])
    drives = [(np.array([1]), .2), (np.array([2]), .1)]
    actual, residuals, _, _ = export_web_case._solve_compliant_cases(csr_matrix(dense), rhs, command,
                                                                      np.array([1, 2]), drives)
    spring = np.array([0., 5., 10.])
    expected = np.linalg.solve(dense + np.diag(spring), (rhs + command * spring).T).T
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    assert np.max(residuals) < 1e-12


@pytest.mark.skipif(not export_web_case.NATIVE_BIN.is_file(), reason="requires the built native solver")
def test_native_reference_matches_scipy_on_the_same_csr():
    matrix = csr_matrix([[4., -1., 0.], [-1., 4., -1.], [0., -1., 3.]])
    rhs = np.array([2., 1., -4.])
    native, residual, algorithm = export_web_case._reference_displacement(matrix, rhs, True)
    reference, _, _ = export_web_case._reference_displacement(matrix, rhs, False)
    assert algorithm == "faer sparse Cholesky"
    assert residual < 1e-12
    np.testing.assert_allclose(native, reference, rtol=1e-13, atol=1e-15)


@pytest.mark.skipif(not export_web_case.NATIVE_BIN.is_file(), reason="requires the built native solver")
def test_native_reference_rejects_truncated_csr(tmp_path):
    source = tmp_path / "equations.bin"
    target = tmp_path / "displacement.bin"
    np.array([3, 4, 0], dtype="<u8").tofile(source)
    run = subprocess.run([export_web_case.NATIVE_BIN, "--solve-csr", source, target], capture_output=True, text=True)
    assert run.returncode != 0
    assert "CSR data does not match its dimensions" in run.stderr
    assert not target.exists()


def test_invalid_native_reference_falls_back_to_scipy(monkeypatch, tmp_path):
    executable = tmp_path / "native"
    executable.touch()
    monkeypatch.setattr(export_web_case, "NATIVE_BIN", executable)
    monkeypatch.setattr(export_web_case, "solve_native_csr", lambda matrix, rhs: (np.zeros_like(rhs), "test"))
    with pytest.warns(UserWarning, match="native reference residual"):
        displacement, residual, solver = export_web_case._reference_displacement(csr_matrix([[2.]]), np.array([3.]), True)
    assert solver == "SciPy spsolve"
    assert residual == 0
    np.testing.assert_array_equal(displacement, [1.5])


def test_local_cpu_reference_requires_symmetric_matrix_and_cpu_residual():
    asymmetric = csr_matrix([[4., 0.], [1., 5.]])
    symmetric = csr_matrix([[4., 1.], [1., 5.]])
    reference = np.ones(2)
    rhs = np.array([5., 6.])
    backend = "faer sparse Cholesky"
    assert export_web_case._local_cpu_result(asymmetric, rhs, reference, 0., backend) is None
    assert export_web_case._local_cpu_result(symmetric, rhs, reference, 2e-8, backend) is None
    assert export_web_case._local_cpu_result(symmetric, rhs, reference, 0., "SciPy spsolve") is None
    assert export_web_case._local_cpu_result(symmetric, rhs, reference * 2, 0., backend) is None

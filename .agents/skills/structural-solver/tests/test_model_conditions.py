from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import export_web_case
from mesh_tet import build_tet_mesh
from native_solver import NATIVE_BIN
from serve_web import prepare_case, prepare_load_cases


def test_cli_help_runs_with_only_the_standard_library():
    cli = Path(__file__).resolve().parents[1] / "scripts" / "analyze.py"
    result = subprocess.run([sys.executable, "-E", "-S", str(cli), "--help"],
                            check=True, capture_output=True, text=True)
    assert "--model" in result.stdout and "--conditions" in result.stdout


def test_mm_and_m_geometry_are_equivalent():
    m = build_tet_mesh('box:0.1,0.01,0.01', 0.005, 2, 'm')
    mm = build_tet_mesh('box:100,10,10', 5, 2, 'mm')
    assert np.allclose(np.ptp(m.nodes, axis=0), np.ptp(mm.nodes, axis=0))
    assert len(m.elements) == len(mm.elements)


def test_automatic_solid_mesh_and_input_boundaries():
    conditions = {'material':'steel','fixes':['x_min'],'loads':['x_max: fx=1000']}
    case = prepare_case({'geometry':'box:100,10,10','units':'mm'}, conditions)
    assert case['metadata']['order'] == 2
    assert case['metadata']['mesh_size'] == 5
    assert case['model']['units'] == 'mm'
    assert case['metadata']['coordinate_unit'] == 'm'
    assert case['reuseReference'] is True
    with pytest.raises(ValueError):
        prepare_case({'geometry':'box:100,0,10','units':'mm'}, conditions)
    with pytest.raises(ValueError):
        prepare_case({'geometry':'shell','units':'mm'}, conditions)


def test_prepared_custom_material_has_explicit_units_and_scales_displacement():
    model = {"geometry": "box:40,10,10", "units": "mm"}
    material = {"young_modulus_mpa": 2600, "poisson_ratio": 0.37}
    conditions = {"material": material, "fixes": ["x_min"], "loads": ["x_max: fz=-5"]}
    first = prepare_case(model, conditions)
    second = prepare_case(model, {**conditions, "material": {**material, "young_modulus_mpa": 5200}})

    assert first["metadata"]["material"] == "custom"
    assert first["metadata"]["material_properties"] == {
        "young_modulus_pa": 2.6e9, "poisson_ratio": 0.37,
    }
    assert first["conditions"]["material"] == material
    np.testing.assert_array_equal(first["coordinates"], second["coordinates"])
    np.testing.assert_allclose(first["reference"], 2 * np.array(second["reference"]),
                               rtol=1e-8, atol=1e-12)


def test_orthotropic_material_axes_change_prepared_axial_displacement():
    model = {"geometry": "box:100,10,10", "units": "mm"}
    aligned = {"young_moduli_mpa": [3200, 2400, 1850],
               "poisson_ratios": {"12": 0.30, "13": 0.24, "23": 0.27},
               "shear_moduli_mpa": {"12": 1000, "13": 710, "23": 650}}
    rotated = {**aligned, "axes": [[0, 0, -1], [0, 1, 0], [1, 0, 0]]}
    boundary = {"fixes": ["x_min"], "loads": ["x_max: fx=10"]}
    first = prepare_case(model, {"material": aligned, **boundary})
    second = prepare_case(model, {"material": rotated, **boundary})
    assert second["metadata"]["material"] == "orthotropic"
    assert second["metadata"]["material_properties"] == rotated
    assert first["metadata"]["material_properties"]["axes"] == np.eye(3).tolist()
    np.testing.assert_array_equal(first["coordinates"], second["coordinates"])
    np.testing.assert_array_equal(first["rhs"], second["rhs"])
    first_work = np.dot(first["rhs"], first["reference"])
    second_work = np.dot(second["rhs"], second["reference"])
    assert second_work / first_work == pytest.approx(3200 / 1850, rel=0.02)
    assert second["metadata"]["reference_relative_residual"] < 1e-7


@pytest.mark.skipif(not NATIVE_BIN.is_file(), reason="requires the built native solver")
def test_local_cpu_preparation_returns_checked_displacement_without_serializing_csr():
    model = {"geometry": "box:40,10,10", "units": "mm"}
    conditions = {"material": "steel", "fixes": ["x_min"], "loads": ["x_max: fz=-5"]}
    normal = prepare_case(model, conditions)
    local = prepare_case(model, conditions, cpu_only=True)
    assert "rowPtr" not in local and "values" not in local
    assert "reuseReference" not in local
    assert local["metadata"] == normal["metadata"]
    assert local["cpu_result"]["backend"] == "rust-cpu-reference-f64"
    assert local["cpu_result"]["relativeResidual"] <= 1e-8
    np.testing.assert_array_equal(local["cpu_result"]["solution"], normal["reference"])


@pytest.mark.parametrize("native", [False, True])
def test_load_case_batch_matches_single_cases(native, monkeypatch, tmp_path):
    model = {"geometry": "box:40,10,10", "units": "mm"}
    cases = [{"name": "down", "loads": ["x_max: fz=-5"]},
             {"name": "side", "loads": ["x_max: fy=4"]}]
    common = {"material": "steel", "fixes": ["x_min"], "loads": ["x_max: fx=1"]}
    if native and not NATIVE_BIN.is_file():
        pytest.skip("requires the native executable")
    one_call = []
    if native:
        original = export_web_case.solve_native_csr

        def count(matrix, forces):
            one_call.append(forces.shape[0])
            return original(matrix, forces)

        monkeypatch.setattr(export_web_case, "solve_native_csr", count)
    else:
        monkeypatch.setattr(export_web_case, "NATIVE_BIN", tmp_path / "missing-native")
    result = prepare_load_cases(model, {**common, "load_cases": cases})
    assert [case["name"] for case in result["cases"]] == ["down", "side"]
    assert result["metadata"]["reference_solver"] == ("faer sparse Cholesky" if native else "SciPy splu")
    if native:
        assert one_call == [2]
    for declared, measured in zip(cases, result["cases"]):
        single = prepare_case(model, {**common, "loads": common["loads"] + declared["loads"]})
        assert measured["relativeResidual"] < 1e-8
        np.testing.assert_array_equal(result["coordinates"], single["coordinates"])
        np.testing.assert_allclose(measured["solution"], single["reference"], rtol=1e-9, atol=1e-12)
        assert measured["integrated_loads"]["reference_reaction_n"] == pytest.approx(
            single["metadata"]["integrated_loads"]["reference_reaction_n"], abs=1e-8)


def test_batch_rejects_per_case_fixture_override():
    conditions = {"material": "steel", "fixes": ["x_min"],
                  "load_cases": [{"name": "wrong fixture", "loads": ["x_max: fx=4"], "fixes": ["x_max"]}]}
    with pytest.raises(ValueError, match="each load case requires"):
        prepare_load_cases({"geometry": "box:40,10,10", "units": "mm"}, conditions)


@pytest.mark.parametrize(("second", "message"), [
    ({"x_max": {"y": 0}}, "same displacement faces and components"),
    ({"x_max": {"x": True}}, "finite numbers"),
])
def test_batch_rejects_invalid_displacement_layouts(second, message):
    conditions = {"material": "steel", "fixes": ["x_min"], "load_cases": [
        {"name": "start", "displacements": {"x_max": {"x": 0}}},
        {"name": "end", "displacements": second},
    ]}
    with pytest.raises(ValueError, match=message):
        prepare_load_cases({"geometry": "box:40,10,10", "units": "mm"}, conditions)


def test_batch_rejects_displacement_overlapping_fixed_dofs():
    conditions = {"material": "steel", "fixes": ["x_min"], "load_cases": [
        {"name": "conflict", "displacements": {"y_min": {"y": 0.1}}},
    ]}
    with pytest.raises(ValueError, match="overlaps another constraint"):
        prepare_load_cases({"geometry": "box:40,10,10", "units": "mm"}, conditions)


@pytest.mark.parametrize(("compliance", "message"), [
    ({"x_max": {"x": -0.01}}, "finite non-negative"),
    ({"x_max": {"y": 0.01}}, "components prescribed"),
    (None, "requires an object"),
])
def test_series_compliance_rejects_invalid_components(compliance, message):
    conditions = {"material": "steel", "fixes": ["x_min"], "series_compliance": compliance,
                  "load_cases": [{"name": "test", "displacements": {"x_max": {"x": .1}}}]}
    with pytest.raises(ValueError, match=message):
        prepare_load_cases({"geometry": "box:40,10,10", "units": "mm"}, conditions)


@pytest.mark.parametrize("material", [
    {"young_modulus_mpa": 0, "poisson_ratio": 0.37},
    {"young_modulus_mpa": 2600, "poisson_ratio": 0.5},
    {"young_modulus_mpa": float("inf"), "poisson_ratio": 0.37},
    {"young_modulus_mpa": True, "poisson_ratio": 0.37},
    {"young_modulus_mpa": 2600},
    {"young_moduli_mpa": [3200, 2400, 1850], "axes": np.eye(3).tolist()},
    "unknown",
])
def test_rejects_invalid_material_conditions(material):
    model = {"geometry": "box:40,10,10", "units": "mm"}
    with pytest.raises(ValueError, match="material|young_modulus_mpa"):
        prepare_case(model, {"material": material, "fixes": ["x_min"], "loads": ["x_max: fz=-5"]})


def test_stl_upload_payload_with_gravity(tmp_path):
    import base64
    from validate_loads import make_plate
    path=tmp_path/'plate.stl'
    make_plate(path)
    model={'geometry':'stl','units':'m','stl_base64':base64.b64encode(path.read_bytes()).decode()}
    conditions={'material':'steel','fixes':['x_min'],'gravity':[0,0,-9.80665],'density':7850,'loads':[]}
    case=prepare_case(model,conditions)
    assert case['metadata']['integrated_loads']['gravity']['mass_kg']>0
    assert case['metadata']['integrated_loads']['reference_force_balance']<1e-6
    assert 'stl_base64' not in case['model']

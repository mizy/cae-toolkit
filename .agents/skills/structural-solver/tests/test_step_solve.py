"""Regression tests for external tetrahedra and CAD-face structural loads."""
import gmsh
import numpy as np
import pytest

import export_web_case
import solve
from assembly import Material
from benchmark_print import make_bracket_step
from boundary import build_load_vector, face_nodes
from mesh_tet import build_tet_mesh, write_msh22
from serve_web import prepare_case, prepare_load_cases
from solve import run_solve
from step_volume import inspect_step, mesh_step


def test_msh_import_respects_mm_and_infers_t4(tmp_path):
    path = tmp_path / "bar.msh"
    mesh = build_tet_mesh("box:100,10,10", 5, 1, "mm")
    # An unused node should not affect extremum-based selection or leave a free DOF.
    points = np.vstack((mesh.nodes * 1000, [1000, 1000, 1000]))
    write_msh22(points, mesh.elements, mesh.order, path)
    conditions = dict(units="mm", material=Material("test", 2.4e9, 0.36),
                      fixes=["x_min"], loads=["x_max: fx=10"], backend="cpu")
    result = run_solve(mesh_file=str(path), **conditions)
    reference = run_solve(geometry="box:100,10,10", mesh_size=5, order=1, with_benchmarks=False, **conditions)
    assert result["input"]["order"] == 1
    assert result["results"]["field_summary"] == pytest.approx(reference["results"]["field_summary"])
    assert all(gate["passed"] for gate in result["gates"].values())
    assert all(bench["passed"] for bench in result["validation"]["benchmarks"])
    with pytest.raises(ValueError, match="mesh order is 1"):
        run_solve(mesh_file=str(path), order=2, **conditions)


def test_step_solve_on_bore_and_mounting_face(tmp_path):
    path = tmp_path / "bracket.step"
    make_bracket_step(path)
    catalog = inspect_step(path, "mm")
    volume_mm3 = 18 * 24 * 8 + 38 * 20 * 4 - np.pi * 3.2**2 * 4
    assert catalog["solid_volume_m3"] * 1e9 == pytest.approx(volume_mm3)
    base = next(f["id"] for f in catalog["faces"] if abs(f["center"][2]) < 1e-6)
    bore = next(f["id"] for f in catalog["faces"] if f["type"] == "Cylinder")

    mesh, regions, _ = mesh_step(path, "mm", 3, 2)
    force = [10, 0, -10]
    specs = [f"{bore}: fx=10,fz=-10"]
    rhs, records = build_load_vector(mesh.nodes, 3 * len(mesh.nodes), specs, cad_faces=regions)
    rhs = rhs.reshape(-1, 3)
    bore_nodes = face_nodes(mesh.nodes, bore, regions)
    radius = np.linalg.norm(mesh.nodes[bore_nodes, :2] * 1000 - [46, 12], axis=1)
    assert radius == pytest.approx(np.full(len(bore_nodes), 3.2), abs=1e-6)
    assert set(np.flatnonzero(np.any(rhs, axis=1))) <= set(bore_nodes)
    assert rhs.sum(axis=0) == pytest.approx(force, abs=1e-10)
    assert records[0]["area_m2"] * 1e6 == pytest.approx(2 * np.pi * 3.2 * 4, rel=0.01)
    assert np.cross(mesh.nodes, rhs).sum(axis=0) == pytest.approx(
        np.cross([0.046, 0.012, 0.006], force), abs=2e-4)
    with pytest.raises(ValueError, match="unknown STEP face"):
        face_nodes(mesh.nodes, "cad-999", regions)

    result = run_solve(step_file=path, units="mm", mesh_size=3, material=Material("test", 2.4e9, 0.36),
                       fixes=[base], loads=specs, backend="cpu", with_benchmarks=False)
    assert result["load_cases"]["fixes"] == [base]
    assert result["load_cases"]["loads"][0]["face"] == bore
    assert result["load_cases"]["fixed_nodes"] == len(face_nodes(mesh.nodes, base, regions))
    assert result["results"]["reaction_sum"] == pytest.approx([-10, 0, 10], abs=1e-6)
    assert result["results"]["field_summary"]["load_point_delta"] > 0
    assert all(gate["passed"] for gate in result["gates"].values())


@pytest.mark.parametrize(("units", "native"), [("m", False), ("mm", True)])
@pytest.mark.parametrize("compliance", [0., 5e-7])
def test_step_prescribed_displacements_share_factorization_and_report_reaction(tmp_path, monkeypatch, units, native,
                                                                              compliance):
    path = tmp_path / "driven-bar.step"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.occ.addBox(0, 0, 0, 40, 8, 4)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    factor = 1000 if units == "mm" else 1
    catalog = inspect_step(path, units)["faces"]
    left = next(face["id"] for face in catalog if np.isclose(face["center"][0], 0))
    right = next(face["id"] for face in catalog if np.isclose(face["center"][0], 0.04 * factor))
    calls = []
    solve_forces = export_web_case._solve_load_vectors

    def count(stiffness, forces):
        calls.append(forces.shape[0])
        return solve_forces(stiffness, forces)

    monkeypatch.setattr(export_web_case, "_solve_load_vectors", count)
    if not native:
        monkeypatch.setattr(export_web_case, "NATIVE_BIN", tmp_path / "missing-native")
    amounts = [0, 0.0001, -0.0002, 0.0001]
    cases = [{"name": f"step {i}", "displacements": {right: {"x": amount * factor}}}
             for i, amount in enumerate(amounts)]
    cases[-1]["loads"] = [f"{right}: fx=5"]
    model = {"geometry": "step", "units": units, "mesh_size": 0.003 * factor}
    settings = {"material": {"young_modulus_mpa": 2400, "poisson_ratio": 0}, "fixes": [left], "load_cases": cases}
    settings["series_compliance"] = {right: {"x": compliance * factor}}
    lower = ",".join(f"{value * factor:g}" for value in (0.015, 0.002, 0.001))
    upper = ",".join(f"{value * factor:g}" for value in (0.020, 0.004, 0.003))
    settings["stress_probes"] = [f"{lower}:{upper}"]
    result = prepare_load_cases(model, settings, step_path=path)
    assert calls == ([1] if compliance else [3])
    if native and export_web_case.NATIVE_BIN.is_file():
        assert result["metadata"]["reference_solver"] == "faer sparse Cholesky"
    else:
        assert result["metadata"]["reference_solver"] == "SciPy splu"
    coordinates = np.array(result["coordinates"])
    stiffness_n_per_m = 2.4e9 * 0.008 * 0.004 / 0.04
    for case, amount, force_n in zip(result["cases"], amounts, [0, 0, 0, 5], strict=True):
        assert case["relativeResidual"] <= 1e-8
        assert case["integrated_loads"]["reference_force_balance"] <= 1e-8
        assert case["integrated_loads"]["reference_reaction_n"] == pytest.approx([-force_n, 0, 0], abs=1e-7)
        drive, = case["displacement_reactions"]
        assert drive["face"] == right
        part_motion = (amount + compliance * force_n) / (1 + compliance * stiffness_n_per_m)
        assert drive["displacement_m"] == pytest.approx({"x": part_motion})
        assert drive["reaction_n"] == pytest.approx({"x": stiffness_n_per_m * part_motion - force_n}, abs=1e-7)
        if compliance:
            assert drive["commanded_displacement_m"] == pytest.approx({"x": amount})
            assert drive["series_compliance_m_per_n"] == pytest.approx({"x": compliance})
        else:
            assert "commanded_displacement_m" not in drive
        u = np.array(case["solution"]).reshape(-1, 3)
        np.testing.assert_allclose(u[:, 0], coordinates[:, 0] / 0.04 * part_motion, atol=1e-12)
        np.testing.assert_allclose(u[:, 1:], 0, atol=1e-12)
        probe, = case["stress_probes"]
        modulus = 2400 if units == "mm" else 2.4e9
        assert probe["mean_stress_tensor"][0] == pytest.approx(modulus * part_motion / 0.04)


def test_step_refinement_reuses_last_grid_and_records_peak_sensitivity(tmp_path, monkeypatch):
    path = tmp_path / "bracket.step"
    make_bracket_step(path)
    catalog = inspect_step(path, "mm")
    assert 6e-6 < catalog["solid_volume_m3"] < 7e-6
    faces = catalog["faces"]
    base = next(face["id"] for face in faces if abs(face["center"][2]) < 1e-6)
    bore = next(face["id"] for face in faces if face["type"] == "Cylinder")
    attempted_sizes = []

    def record_size(path, units, size, order, **kwargs):
        attempted_sizes.append(size)
        return mesh_step(path, units, size, order, **kwargs)

    monkeypatch.setattr(solve, "mesh_step", record_size)
    result = run_solve(step_file=path, units="mm", mesh_size=3, material=Material("test", 2.4e9, 0.36),
                       fixes=[base], loads=[f"{bore}: fx=10,fz=-10"], with_benchmarks=False,
                       refinement_tolerance=0.01, stress_probes=["19,8,6.4:22,16,7.8"])
    study = result["validation"]["convergence"]
    assert attempted_sizes == [3, 2.25, 1.6875]
    assert study["passed"] and study["stop_reason"] == "tolerance_met"
    assert study["levels"][1]["relative_displacement_change"] > 0.01
    assert study["relative_change"] < 0.01
    assert study["levels"][-1]["relative_peak_stress_change"] > 0.05
    assert result["input"]["mesh_size"] == study["levels"][-1]["mesh_size"]
    assert result["results"]["field_summary"]["load_point_delta"] == study["levels"][-1]["load_point_delta"]
    probes = [level["stress_probes"][0] for level in study["levels"]]
    assert probes[0]["relative_mean_von_mises_change"] is None
    assert probes[2]["relative_mean_von_mises_change"] is not None
    final, = result["results"]["stress_probes"]
    assert all(probe["bounds"] == final["bounds"] for probe in probes)
    assert probes[-1]["mean_von_mises"] == final["mean_von_mises"]


def test_refinement_rejects_equal_grid_counts():
    result = run_solve(geometry="box:10,10,10", units="mm", mesh_size=100,
                       fixes=["x_min"], loads=["x_max: fx=10"], with_benchmarks=False,
                       refinement_tolerance=0.01, max_refinements=1)
    study = result["validation"]["convergence"]
    assert len(study["levels"]) == 2
    assert not study["levels"][-1]["mesh_grew"]
    assert study["relative_change"] < 0.01
    assert not study["passed"]
    assert study["stop_reason"] == "refinement_limit"
    assert not result["gates"]["收敛性(相邻网格 δ 变化)"]["passed"]


def test_step_bearing_resolves_force_pressure_and_moment(tmp_path):
    path = tmp_path / "bracket.step"
    make_bracket_step(path)
    catalog = inspect_step(path, "mm")
    assert 6e-6 < catalog["solid_volume_m3"] < 7e-6
    base = next(f["id"] for f in catalog["faces"] if abs(f["center"][2]) < 1e-6)
    bore = next(f["id"] for f in catalog["faces"] if f["type"] == "Cylinder")
    conditions = dict(step_file=path, units="mm", mesh_size=3, material=Material("test", 2.4e9, 0.36),
                      fixes=[base], with_benchmarks=False)
    result = run_solve(bearing=[f"{bore}: fx=6,fy=8"], **conditions)
    load, = result["load_cases"]["loads"]
    assert load["type"] == "bearing"
    assert load["center_m"] == pytest.approx([0.046, 0.012, 0.006], abs=1e-10)
    assert load["relative_resultant_error"] < 1e-4
    assert load["pressure_scale_pa"] == pytest.approx(20 / (np.pi * 0.0032 * 0.004), rel=0.001)
    assert np.linalg.norm(load["moment_about_center_nm"]) < 1e-6
    assert np.array(result["results"]["reaction_sum"]) == pytest.approx(-np.asarray(load["resultant_force_n"]), abs=1e-7)
    assert all(gate["passed"] for gate in result["gates"].values())
    with pytest.raises(ValueError, match="perpendicular"):
        run_solve(bearing=[f"{bore}: fz=10"], **conditions)
    with pytest.raises(ValueError, match="cylindrical STEP face"):
        run_solve(bearing=[f"{base}: fx=10"], **conditions)


def test_step_bearing_detects_tilted_bore_axis_and_rejects_outer_wall(tmp_path):
    path = tmp_path / "rotated-ring.step"
    angle = 0.61
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        occ = gmsh.model.occ
        outside = occ.addCylinder(0, 0, 0, 0, 0, 4, 6)
        hole = occ.addCylinder(0, 0, -1, 0, 0, 6, 3)
        ring, _ = occ.cut([(3, outside)], [(3, hole)])
        occ.rotate(ring, 0, 0, 0, 0, 1, 0, angle)
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    faces = inspect_step(path, "mm")["faces"]
    inner, outer = sorted([f for f in faces if f["type"] == "Cylinder"], key=lambda f: f["area"])
    mesh, regions, info = mesh_step(path, "mm", 2, 1, bearing_faces=[inner["id"]])
    bore = info["bearing_bores"][inner["id"]]
    expected_axis = [np.sin(angle), 0, np.cos(angle)]
    assert abs(np.dot(bore["axis"], expected_axis)) == pytest.approx(1, abs=1e-10)
    assert bore["radius_m"] == pytest.approx(0.003)
    force = np.array([0, 10, 0])
    _, loads = build_load_vector(mesh.nodes, 3 * len(mesh.nodes), [], cad_faces=regions,
                                 bearing_loads=[(inner["id"], force)], cad_bores=info["bearing_bores"])
    assert loads[0]["relative_resultant_error"] < 0.005
    with pytest.raises(ValueError, match="interior STEP bore"):
        mesh_step(path, "mm", 2, 1, bearing_faces=[outer["id"]])


def test_step_batch_reuses_bore_geometry_and_matches_single_cases(tmp_path, monkeypatch):
    step = tmp_path / "lug.step"
    make_bracket_step(step)
    catalog = inspect_step(step, "mm")
    assert 6e-6 < catalog["solid_volume_m3"] < 7e-6
    base = next(face["id"] for face in catalog["faces"] if abs(face["center"][2]) < 1e-6)
    bore = next(face["id"] for face in catalog["faces"] if face["type"] == "Cylinder")
    end = next(face["id"] for face in catalog["faces"] if abs(face["center"][0] - 56) < 1e-6)
    model = {"geometry": "step", "mesh_size": 3, "units": "mm", "name": step.name}
    common = {"material": {"young_modulus_mpa": 2400, "poisson_ratio": 0.36}, "fixes": [base]}
    loads = [{"name": "bearing", "bearing": [f"{bore}: fx=6,fy=8"]},
             {"name": "combined", "bearing": [f"{bore}: fy=-10"], "loads": [f"{end}: fz=-1"]}]
    with pytest.raises(ValueError, match="local STEP model"):
        prepare_load_cases({**model, "path": str(step)}, {**common, "load_cases": loads})
    compiled = []
    prepare_probes = export_web_case.compile_stress_probes

    def count_probes(mesh, probes, scale):
        compiled.append(len(probes))
        return prepare_probes(mesh, probes, scale)

    monkeypatch.setattr(export_web_case, "compile_stress_probes", count_probes)
    result = prepare_load_cases(model, {**common, "load_cases": loads, "stress_probes": ["19,8,6.4:22,16,7.8"]},
                                step_path=step)
    assert compiled == [1]
    assert set(result["metadata"]["step"]["bearing_bores"]) == {bore}
    assert result["metadata"]["stress_unit"] == "MPa"
    for load, batch in zip(loads, result["cases"]):
        single = prepare_case(model, {**common, **load}, step_path=step)
        assert batch["relativeResidual"] < 1e-8
        assert batch["loads"] == single["metadata"]["loads"]
        np.testing.assert_array_equal(result["coordinates"], single["coordinates"])
        np.testing.assert_allclose(batch["solution"], single["reference"], rtol=1e-9, atol=1e-12)
        assert batch["integrated_loads"]["reference_reaction_n"] == pytest.approx(
            single["metadata"]["integrated_loads"]["reference_reaction_n"], abs=1e-8)
        assert batch["stress_probes"][0]["sample_count"] == 1728
        assert batch["stress_probes"][0]["mean_von_mises"] > 0

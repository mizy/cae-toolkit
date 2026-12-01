import json
from pathlib import Path
import subprocess
import sys

import gmsh
import numpy as np
import pytest
import trimesh

from mesh_tet import write_msh22
from step_volume import inspect_step


CLI = Path(__file__).resolve().parents[1] / "scripts" / "analyze.py"
ISOTROPIC = {"young_modulus_mpa": 1500., "poisson_ratio": 0.}


def _launch(path, conditions, destination, *options):
    settings = destination.with_name("conditions.json")
    settings.write_text(json.dumps(conditions))
    return subprocess.run([sys.executable, str(CLI), "--model", str(path), "--conditions", str(settings),
                           "--units", "mm", "--output", str(destination), *options],
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("suffix", ("stl", "step"))
def test_model_displacement_path_matches_homogeneous_solution(tmp_path, suffix):
    source = tmp_path / f"block.{suffix}"
    if suffix == "stl":
        surface = trimesh.creation.box(extents=[4., 5., 8.])
        surface.apply_translation([2., 2.5, 4.])
        surface.export(source)
        bottom, top, options = "z_min", "z_max", ()
    else:
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.occ.addBox(0., 0., 0., 4., 5., 8.)
            gmsh.model.occ.synchronize()
            gmsh.write(str(source))
        finally:
            gmsh.finalize()
        faces = inspect_step(source, "mm")["faces"]
        bottom = min(faces, key=lambda row: row["center"][2])["id"]
        top = max(faces, key=lambda row: row["center"][2])["id"]
        options = ("--mesh-size", "3")

    path = {"displacements": {top: {"z": -.16}}, "scales": [.25, .5, 1.]}
    conditions = {"material": ISOTROPIC, "fixes": [bottom], "loads": [], "displacement_path": path}
    destination = tmp_path / "report.json"
    result = _launch(source, conditions, destination, *options)
    assert result.returncode == 0, result.stderr
    report = json.loads(destination.read_text())
    assert report["converged"] and report["solution_scale"] == 1
    assert report["metadata"]["order"] == 2
    assert "stl_base64" not in report["model"]
    np.testing.assert_allclose(np.ptp(report["coordinates"], axis=0), [.004, .005, .008])
    assert len(report["solution"]) == 3 * len(report["coordinates"])
    for row in report["steps"]:
        stretch = 1 - .16 * row["scale"] / 8
        expected = 1500 * (4 * 5) * stretch * (stretch**2 - 1) / 2
        drive, = row["displacement_reactions"]
        assert drive["reaction_n"]["z"] == pytest.approx(expected, rel=1e-7, abs=1e-9)
        assert drive["displacement_m"]["z"] == pytest.approx(-.00016 * row["scale"])
        assert np.linalg.norm(row["force_balance_n"]) < 1e-4
        assert row["relativeResidual"] < 1e-8
    assert [s["scale"] for s in report["steps"] if s["requested"]] == path["scales"]
    assert report["steps"][-1]["integrated_work_j"] > 0


def test_msh_path_preserves_last_equilibrium_on_failure(tmp_path):
    source = tmp_path / "tet.msh"
    nodes = np.array([[0., 0., 0.], [4., 0., 0.], [0., 5., 0.], [0., 0., 8.]])
    write_msh22(nodes, np.array([[0, 1, 2, 3]]), 1, source)
    material = {"young_moduli_mpa": [1600., 1700., 1500.], "poisson_ratios": dict.fromkeys(("12", "13", "23"), 0.),
                "shear_moduli_mpa": dict.fromkeys(("12", "13", "23"), 500.)}
    path = {"displacements": {"z_max": {"x": 0., "y": 0., "z": -8.}}, "scales": [.2, 1.1]}
    destination = tmp_path / "partial.json"
    result = _launch(source, {"material": material, "fixes": "z_min", "displacement_path": path}, destination)
    assert result.returncode == 1 and "Last equilibrium saved" in result.stderr
    report = json.loads(destination.read_text())
    assert not report["converged"] and report["metadata"]["order"] == 1
    assert report["metadata"]["material"] == "orthotropic"
    assert report["failure"]["first_unmet_requested_scale"] == 1.1
    assert .2 < report["solution_scale"] < 1
    assert report["failure"]["failed_attempt_scale"] > 1
    assert [s["scale"] for s in report["steps"] if s["requested"]] == [.2]
    assert min(s["minimum_deformation_jacobian"] for s in report["steps"]) > 0
    assert report["solution"][-1] == pytest.approx(-.008 * report["solution_scale"])


def test_displacement_path_rejects_gpu_before_solving(tmp_path):
    source = tmp_path / "block.msh"
    conditions = {"material": ISOTROPIC, "fixes": ["z_min"],
                  "displacement_path": {"displacements": {"z_max": {"z": -.1}}, "scales": [1]}}
    result = _launch(source, conditions, tmp_path / "result.json", "--backend", "gpu")
    assert result.returncode == 1
    assert "CPU tangent" in result.stderr
    assert not (tmp_path / "result.json").exists()

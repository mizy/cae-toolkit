"""Exercise the solved-field export with native units and tetrahedral sections."""
import base64
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pyvista as pv
import pytest

from postprocess_report import write_displacement_path_html


def _result_payload(output):
    return json.loads(re.search(r'<script type="application/json" id="result-data">(.*?)</script>',
                                output.read_text(), re.S)[1])


def test_vtu_postprocess_recovers_original_geometry_and_embeds_sections(tmp_path):
    xyz = np.array([[0., 0., 0.], [.02, 0., 0.], [0., .01, 0.], [0., 0., .01]])
    displacement = np.tile([.1, 0., 0.], (4, 1))
    mesh = pv.UnstructuredGrid([4, 0, 1, 2, 3], [pv.CellType.TETRA], xyz + displacement * .002)
    mesh.point_data["displacement"] = displacement
    mesh.point_data["stress_tensor"] = np.tile([1., 2., 3., 0., 0., 0.], (4, 1))
    mesh.cell_data["von_mises_stress"] = [1.73]
    mesh.cell_data["material_id"] = [7]
    mesh.point_data["wind"] = np.tile([3., 4., 0.], (4, 1))
    mesh.field_data["geometry_displacement_scale"] = [2.]
    source = tmp_path / "solved.vtu"
    mesh.save(source)
    output = tmp_path / "report.html"
    cli = Path(__file__).resolve().parents[1] / "scripts" / "solve.py"
    subprocess.run(
        [sys.executable, str(cli), "postprocess", "--mesh", str(source), "--units", "mm",
         "--mesh-units", "m", "--volume-sections", "--conclusion", "线弹性 <筛查>",
         "--output", str(output)],
        check=True,
    )
    assert "线弹性 &lt;筛查&gt;" in output.read_text()
    payload = _result_payload(output)
    points = np.frombuffer(base64.b64decode(payload["points"]), dtype=np.float32).reshape(-1, 3)
    assert points.min(axis=0) == pytest.approx([0, 0, 0])
    assert points.max(axis=0) == pytest.approx([20, 10, 10])
    fields = {item["label"]: item for item in payload["fields"]}
    assert fields["von Mises 等效应力"]["association"] == "cell"
    assert fields["最大主应力"]["max"] == pytest.approx(3.)
    assert fields["material_id (单元)"]["max"] == 7
    assert fields["wind · 幅值 (点)"]["max"] == 5
    assert all(len(payload["sections"][axis]) == 5 for axis in "xyz")
    assert payload["sections"]["x"][2]["position"] == pytest.approx(10.)
    assert "loadPath" not in payload


def _path_fixture():
    steps = []
    for scale, requested in ((0., False), (.25, True), (.375, False)):
        steps.append({"scale": scale, "requested": requested, "relativeResidual": 1e-10 * scale,
                      "strain_energy_j": .05 * scale**2, "displacement_reactions": [
                          {"face": "z_max", "displacement_m": {"z": -.001 * scale, "x": 0.},
                           "reaction_n": {"z": -100 * scale, "x": 20 * scale}},
                      ]})
    return {"analysis": "geometrically_nonlinear_displacement_path",
            "converged": False, "failure": {"first_unmet_requested_scale": .5}, "steps": steps,
            "coordinates": [[0., 0., 0.], [.004, 0., 0.], [0., .005, 0.], [0., 0., .008]],
            "elements": [[0, 1, 2, 3]], "solution": [0.] * 11 + [-.000375], "solution_scale": .375,
            "metadata": {"order": 1, "model_unit": "mm", "coordinate_unit": "m", "displacement_unit": "m",
                         "force_unit": "N", "connectivity_index_base": 0, "dof_order": "node-major xyz"}}


def test_path_report_preserves_partial_steps_and_converts_only_lengths(tmp_path):
    source = tmp_path / "path.json"
    source.write_text(json.dumps(_path_fixture()))
    measured = tmp_path / "curve.json"
    measured.write_text(json.dumps({"face": "z_max", "axis": "z", "label": "Reference <sample>",
                                    "displacement_m": [0., -.0002], "reaction_n": [0., -18.]}))
    output = tmp_path / "path.html"
    cli = Path(__file__).resolve().parents[1] / "scripts" / "solve.py"
    subprocess.run([sys.executable, str(cli), "postprocess", "--displacement-report", str(source),
                    "--reference-curve", str(measured), "--volume-sections", "--output", str(output)], check=True)
    model = _result_payload(output)
    assert model["unit"] == "mm"
    assert model["fields"][0]["max"] == pytest.approx(.375)
    path = model["loadPath"]
    assert path["finalScale"] == .375
    assert path["unmetScale"] == .5
    assert [step["requested"] for step in path["steps"]] == [False, True, False]
    z, x = path["drives"]
    assert z["x"] == [0., -.25, -.375]
    assert z["y"] == [0., -25., -37.5]
    assert z["reference"] == {"label": "Reference <sample>", "x": [0., -.2], "y": [0., -18.]}
    assert "reference" not in x and x["y"] == [0., 5., 7.5]
    assert model["sections"]["z"][2]["position"] == pytest.approx(4.)


def test_path_report_rejects_mismatching_state_scale(tmp_path):
    data = _path_fixture()
    data["solution_scale"] = .25
    source = tmp_path / "wrong-step.json"
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="last path step"):
        write_displacement_path_html(source, tmp_path / "bad.html", units=None, title="fixture")


def test_path_report_rejects_reference_for_another_actuator(tmp_path):
    source = tmp_path / "path.json"
    source.write_text(json.dumps(_path_fixture()))
    measured = tmp_path / "wrong-face.json"
    measured.write_text(json.dumps({"face": "x_max", "axis": "z", "label": "Unmatched",
                                    "displacement_m": [0., -.0002], "reaction_n": [0., -18.]}))
    with pytest.raises(ValueError, match="matching actuator"):
        write_displacement_path_html(source, tmp_path / "bad.html", units=None, title="fixture",
                                     reference_curve=measured)


def test_path_report_shows_finite_strain_cell_fields(tmp_path):
    source = tmp_path / "path.json"
    fixture = _path_fixture()
    fixture["metadata"].update(material="custom", material_properties={"young_modulus_pa": 1.5e9, "poisson_ratio": 0.})
    source.write_text(json.dumps(fixture))
    output = tmp_path / "stress.html"
    cli = Path(__file__).resolve().parents[1] / "scripts" / "solve.py"
    subprocess.run([sys.executable, str(cli), "postprocess", "--displacement-report", str(source),
                    "--recover-stress", "--volume-sections", "--output", str(output)], check=True)
    model = _result_payload(output)
    fields = {item["label"]: item for item in model["fields"]}
    stretch = 1 - .375 / 8.
    green = .5 * (stretch**2 - 1)
    cauchy = 1500 * stretch * green
    equivalent = fields[model["defaultField"]]
    assert equivalent["unit"] == "MPa" and equivalent["association"] == "cell"
    assert equivalent["max"] == pytest.approx(-cauchy)
    compression = fields["平均 Cauchy 应力 · 最小主应力"]
    assert compression["signed"] and compression["min"] == pytest.approx(cauchy)
    assert fields["平均 Green–Lagrange 应变 · 最小主应变"]["min"] == pytest.approx(100 * green)
    assert any(item["label"] == model["defaultField"]
               for item in model["sections"]["z"][2]["fields"])

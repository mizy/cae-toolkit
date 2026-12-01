"""Analytical benchmarks: tension bar and cantilever beam."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import benchmark_print
from solve import run_solve


def test_tension_bar_t10():
    """delta = F*L/(E*A), mean von Mises = F/A; rel error < 1%."""
    r = run_solve(geometry="box:0.1,0.01,0.01", units="m", material_name="steel",
                  order=2, mesh_size=0.005, fixes=["x_min"], loads=["x_max: fx=1000"],
                  scale=1.0, output_dir=None, with_benchmarks=False, name="t")
    s = r["results"]["field_summary"]
    delta_an = 1000 * 0.1 / (210e9 * 0.01 * 0.01)
    sigma_an = 1000 / (0.01 * 0.01)
    assert abs(s["load_point_delta"] - delta_an) / delta_an < 0.01
    assert abs(s["mean_von_mises"] - sigma_an) / sigma_an < 0.03


def test_cantilever_t10():
    """delta = F*L^3/(3*E*I), k = 3*E*I/L^3; rel error < 5%."""
    r = run_solve(geometry="box:0.1,0.01,0.01", units="m", material_name="steel",
                  order=2, mesh_size=0.0025, fixes=["x_min"], loads=["x_max: fz=-1000"],
                  scale=1.0, output_dir=None, with_benchmarks=False, name="c")
    s = r["results"]["field_summary"]
    I = 0.01 * 0.01**3 / 12
    delta_an = 1000 * 0.1**3 / (3 * 210e9 * I)
    k_an = 3 * 210e9 * I / 0.1**3
    assert abs(s["load_point_delta"] - delta_an) / delta_an < 0.05
    assert abs(s["stiffness"] - k_an) / k_an < 0.05


def test_t4_tension_bar():
    """T4 must be close (slightly stiff); allow 10%."""
    r = run_solve(geometry="box:0.1,0.01,0.01", units="m", material_name="steel",
                  order=1, mesh_size=0.0025, fixes=["x_min"], loads=["x_max: fx=1000"],
                  scale=1.0, output_dir=None, with_benchmarks=False, name="t4")
    s = r["results"]["field_summary"]
    delta_an = 1000 * 0.1 / (210e9 * 0.01 * 0.01)
    assert abs(s["load_point_delta"] - delta_an) / delta_an < 0.10


def test_reaction_balance_gate():
    r = run_solve(geometry="box:0.1,0.01,0.01", units="m", material_name="steel",
                  order=2, mesh_size=0.005, fixes=["x_min"], loads=["x_max: fx=1000"],
                  scale=1.0, output_dir=None, with_benchmarks=False, name="g")
    gates = r["gates"]
    assert gates["反力平衡 |ΣR+F|/|F|"]["passed"]
    assert gates["能量一致性 |SE-0.5u·f|/(0.5u·f)"]["passed"]


def test_native_benchmark_keeps_decimal_labels_in_distinct_output_stems(tmp_path, monkeypatch):
    def run(args, **kwargs):
        conditions = json.loads(Path(args[2]).read_text())
        prefix = Path(args[3])
        np.asarray([conditions["value"]], dtype="<f8").tofile(prefix.with_suffix(".u.bin"))
        prefix.with_suffix(".summary.json").write_text(json.dumps({
            "time_total_s": 0., "time_assembly_s": 0., "time_lu_s": 0., "time_stress_s": 0.,
            "reaction_balance": 0., "mean_von_mises_pa": 0., "max_von_mises_pa": 0.,
        }))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(benchmark_print.subprocess, "run", run)
    for value in (.25, .5):
        benchmark_print.measure_native(f"ratio-{value}", "native", "cpu", "mesh.msh", tmp_path,
                                       {"value": value}, 1)
    for value in (.25, .5):
        output = np.fromfile(tmp_path / f"ratio-{value}-result.u.bin", dtype="<f8")
        assert output.tolist() == [value]

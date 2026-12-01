#!/usr/bin/env python3
"""Benchmark STEP bore pressure, force balance and displacement on a mounting lug."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from assembly import Material
from benchmark_print import make_bracket_step, reference_solution
from boundary import build_load_vector, face_nodes, parse_load
from solve import NATIVE_BIN, run_solve
from step_volume import inspect_step, mesh_step


FORCE = np.array([6.0, 8.0, 0.0])
ANALYTICAL_PRESSURE = 2 * np.linalg.norm(FORCE) / (np.pi * 0.0032 * 0.004)
PROBE = "47.5,15.5,4.8:49,17.5,7.2"


def solve_sample(conditions, mesh_size, **loads):
    timings = []
    for _ in range(3):
        start = perf_counter()
        report = run_solve(mesh_size=mesh_size, **conditions, **loads)
        timings.append(perf_counter() - start)
    if not all(gate["passed"] for gate in report["gates"].values()):
        raise RuntimeError(f"numerical checks failed on the {mesh_size:g} mm mesh")
    load, = report["load_cases"]["loads"]
    probe, = report["results"]["stress_probes"]
    return {
        "displacement_mm": report["results"]["field_summary"]["load_point_delta"],
        "probe_von_mises_mpa": probe["mean_von_mises"],
        "wall_median_s": median(timings), "wall_samples_s": timings, "load": load,
    }


def main():
    """@entry Compare analytical load integrals and an independent P2 solve."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not NATIVE_BIN.is_file():
        parser.error("build the native release binary first")
    try:
        import skfem
    except ImportError:
        parser.error("install the benchmark-only dependency scikit-fem==12.0.2")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    step = output / "mounting-lug.step"
    make_bracket_step(step)
    faces = inspect_step(step, "mm")["faces"]
    base = next(face["id"] for face in faces if abs(face["center"][2]) < 1e-6)
    bore = next(face["id"] for face in faces if face["type"] == "Cylinder")
    spec = f"{bore}: fx=6,fy=8"
    material = Material("example polymer", 2.4e9, 0.36)
    conditions = {"step_file": step, "units": "mm", "order": 2, "material": material, "fixes": [base],
                  "backend": "cpu", "with_benchmarks": False, "stress_probes": [PROBE]}

    cases = {}
    for size in (3, 2, 1.5):
        result = solve_sample(conditions, size, bearing=[spec])
        result["peak_pressure_error"] = abs(result["load"]["pressure_scale_pa"] / ANALYTICAL_PRESSURE - 1)
        cases[f"{size:g}mm"] = result
    uniform = solve_sample(conditions, 2, loads=[spec])

    mesh, regions, info = mesh_step(step, "mm", 2, 2, bearing_faces=[bore])
    fixed = (3 * face_nodes(mesh.nodes, base, regions)[:, None] + np.arange(3)).ravel()
    parsed = [parse_load(spec)]
    samples = []
    for _ in range(5):
        start = perf_counter()
        rhs, _ = build_load_vector(mesh.nodes, 3 * len(mesh.nodes), [], cad_faces=regions,
                                   bearing_loads=parsed, cad_bores=info["bearing_bores"])
        samples.append(perf_counter() - start)
    reference = reference_solution(mesh, material, rhs, fixed)
    magnitude = np.linalg.norm(rhs.reshape(-1, 3).sum(axis=0))
    delta = float(reference @ rhs / magnitude) * 1000
    reference_error = abs(cases["2mm"]["displacement_mm"] / delta - 1)
    finer_error = abs(cases["2mm"]["displacement_mm"] / cases["1.5mm"]["displacement_mm"] - 1)
    passed = (reference_error < 0.001 and finer_error < 0.01
              and all(case["peak_pressure_error"] < 0.001 for case in cases.values())
              and all(case["load"]["relative_resultant_error"] < 0.001 for case in cases.values())
              and all(np.linalg.norm(case["load"]["moment_about_center_nm"]) < 1e-6 for case in cases.values()))
    data = {
        "platform": platform.platform(), "analytical_pressure_pa": ANALYTICAL_PRESSURE,
        "requested_force_n": FORCE.tolist(), "probe_bounds_mm": PROBE, "bearing": cases,
        "uniform_2mm": uniform, "independent_same_mesh_displacement_mm": delta,
        "independent_reference": f"scikit-fem {skfem.__version__}, P2, quadrature order 5",
        "independent_same_mesh_relative_difference": reference_error,
        "finer_mesh_relative_displacement_difference": finer_error,
        "bearing_integration_median_s": median(samples), "passed": passed,
    }
    report = output / "benchmark.json"
    report.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

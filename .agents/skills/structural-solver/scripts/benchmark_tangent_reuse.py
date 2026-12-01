#!/usr/bin/env python3
"""Compare step-local and path-wide tangent factorization for nonlinear T10 compression."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform

import numpy as np

from benchmark_abs_compression import E_MPA, POISSON
from benchmark_elliptical_buckling import compress
from benchmark_elliptical_tube_transfer import SOURCE, sweep_tube
from benchmark_nonlinear_compression import (
    BEAM_BOW_MM, BEAM_E_MPA, BEAM_LENGTH_MM, BEAM_WIDTH_MM, abs_compression_targets, inward_mode, run_compression,
)
from mesh_tet import build_tet_mesh


CASES = {"EHS21-48x20": ("EHS21", (48, 20)), "EHS21-72x28": ("EHS21", (72, 28)),
         "EHS22-48x20": ("EHS22", (48, 20))}


def run_pair(mesh, modulus, nu, targets, library, *, lock_upper=False, reverse=False, reuse_structure=False):
    paths = {}
    alternate = "structure" if reuse_structure else "path"
    policies = ("step", alternate)
    for name in reversed(policies) if reverse else policies:
        paths[name] = run_compression(mesh, modulus, nu, targets, library, lock_upper=lock_upper,
                                      reuse_across_steps=name == "path", reuse_factorization_structure=name == "structure")
        result, _ = paths[name]
        print(f"  {name}: {result['solve_seconds']:.2f} s, {sum(result['tangent_builds'])} tangent builds, "
              f"{sum(result['symbolic_refactors'])} symbolic refactors", flush=True)

    step, step_states = paths["step"]
    path, path_states = paths[alternate]
    by_step = {s.scale: s for s in step_states}
    by_path = {s.scale: s for s in path_states}
    matched = [(by_step[x], by_path[x]) for x in targets if x in by_step and x in by_path]
    matched_scales = [a.scale for a, _ in matched]
    step_force = np.interp(matched_scales, step["platen_displacement_mm"], step["force_n"])
    path_force = np.interp(matched_scales, path["platen_displacement_mm"], path["force_n"])
    relative_field, maximum_node_mm = [], []
    for a, b in matched:
        delta = b.displacement_m - a.displacement_m
        relative_field.append(float(np.linalg.norm(delta) / np.linalg.norm(a.displacement_m)))
        maximum_node_mm.append(float(np.linalg.norm(delta.reshape(-1, 3), axis=1).max() * 1000))
    return {
        "step": step, alternate: path, "first_policy": alternate if reverse else "step",
        "requested_steps": len(targets), "matched_target_scales_mm": matched_scales,
        "speedup": step["solve_seconds"] / path["solve_seconds"],
        "max_relative_reaction_difference": float(np.max(np.abs(path_force / step_force - 1))) if matched else None,
        "max_relative_displacement_difference": max(relative_field, default=None),
        "max_nodal_displacement_difference_mm": max(maximum_node_mm, default=None),
    }


def beam_trial(library, reuse_structure):
    length, width, modulus, bow = BEAM_LENGTH_MM, BEAM_WIDTH_MM, BEAM_E_MPA, BEAM_BOW_MM
    critical = 4 * np.pi**2 * modulus * (width**4 / 12) / length**2
    fractions = np.linspace(.1, .8, 12)
    exact_force = fractions * critical
    amplitude = bow / (1 - fractions)
    targets = exact_force * length / (modulus * width**2) + np.pi**2 * (amplitude**2 - bow**2) / (4 * length)
    mesh = build_tet_mesh(f"box:{width},{width},{length}", 2.5, 2, "mm")
    mesh.nodes[:, 0] += bow * (1 - np.cos(2 * np.pi * mesh.nodes[:, 2] * 1000 / length)) / 2000
    result = run_pair(mesh, modulus, 0., targets, library, lock_upper=True, reuse_structure=reuse_structure)
    result["euler_critical_force_n"] = critical
    for mode in ("step", "structure" if reuse_structure else "path"):
        row = result[mode]
        if row["convergence_failure"] is None:
            reaction = np.interp(targets, row["platen_displacement_mm"], row["force_n"])
            row["max_relative_error_vs_imperfect_beam"] = float(np.max(np.abs(reaction / exact_force - 1)))
    return result


def tube_trial(case, grid, library, reverse, reuse_structure):
    dims = case["geometry"]["measured_mm"]
    mesh, _ = sweep_tube(dims, *grid)
    _, modes = compress(mesh, E_MPA, POISSON, False, accelerate_library=library)
    distortion = inward_mode(mesh, modes[0], dims, *grid) * (.5 * dims[2] / 1000)
    mesh = replace(mesh, nodes=mesh.nodes + distortion)
    return {"grid": grid, "relative_imperfection": .5,
            **run_pair(mesh, E_MPA, POISSON, abs_compression_targets(case), library, reverse=reverse,
                       reuse_structure=reuse_structure)}


def plot_comparison(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (time, rebuilds) = plt.subplots(1, 2, figsize=(9.8, 4.2), layout="constrained")
    cases = sorted(cases.items(), key=lambda item: (item[0] != "beam", item[0]))
    labels = ["Beam" if name == "beam" else name.replace("-", "\n", 1) for name, _ in cases]
    centers = np.arange(len(cases))
    for shift, key, label, color in (
        (-.17, "step", "Fresh factor at each refresh", "#758391"),
        (.17, "structure", "Refactor in retained storage", "#23778A"),
    ):
        ratios = [case[key]["solve_seconds"] / case["step"]["solve_seconds"] for _, case in cases]
        time.bar(centers + shift, ratios, width=.30, color=color, label=label)
        full = [sum(case[key]["tangent_builds"]) - sum(case[key]["symbolic_refactors"]) for _, case in cases]
        rebuilds.bar(centers + shift, full, width=.30, color=color, label=label)
    time.set_title("First nonlinear solve", loc="left")
    time.set_ylabel("Relative elapsed time")
    rebuilds.set_title("Tangent updates using a fresh factor", loc="left")
    rebuilds.set_ylabel("Count in accepted steps")
    for axis in (time, rebuilds):
        axis.set_xticks(centers, labels)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    fig.legend(*time.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    """@entry Compare converged paths while preserving the full solid equilibrium check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abs-benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path)
    parser.add_argument("--reuse-structure", action="store_true",
                        help="Compare fixed sparsity refactoring with a fresh factor at every rebuild")
    parser.add_argument("--cases", nargs="+", choices=("beam", *CASES), default=["beam", *CASES])
    args = parser.parse_args()
    source = json.loads(args.abs_benchmark.read_text())
    if source["source"] != SOURCE:
        raise ValueError("expected the McCann et al. ABS benchmark")
    result = {"source": SOURCE, "source_pdf_sha256": source["source_pdf_sha256"],
              "machine": platform.machine(), "backend": "Accelerate" if args.accelerate_library else "SuperLU",
              "cases": {}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "benchmark.json"
    for i, name in enumerate(args.cases):
        print(name, flush=True)
        if name == "beam":
            result["cases"][name] = beam_trial(args.accelerate_library, args.reuse_structure)
        else:
            specimen, grid = CASES[name]
            result["cases"][name] = tube_trial(source["cases"][specimen], grid, args.accelerate_library,
                                                reverse=bool(i % 2), reuse_structure=args.reuse_structure)
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.reuse_structure:
        plot_comparison(result["cases"], args.output_dir / "comparison.png")
    print(report)


if __name__ == "__main__":
    main()

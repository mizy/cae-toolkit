#!/usr/bin/env python3
"""Verify reduced nonlinear compression against full T10 equilibrium."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from assembly import elasticity_D
from benchmark_abs_compression import E_MPA, POISSON
from benchmark_elliptical_buckling import compress
from benchmark_elliptical_tube_transfer import SOURCE, sweep_tube
from benchmark_nonlinear_compression import abs_compression_targets, compression_boundary, inward_mode, run_compression
from nonlinear_solid import InvertedElement, TotalLagrangianSolid
from reduced_nonlinear import (
    ReducedElasticEnergy, append_equilibrium_directions, compression_basis, solve_reduced_path,
)


CASES = {"EHS21-48x20": ("EHS21", (48, 20)), "EHS21-72x28": ("EHS21", (72, 28)),
         "EHS22-48x20": ("EHS22", (48, 20))}
IMPERFECTION = .5


def audit_reduced_path(solid, basis, projection, fixed, top_z, expected_force, anchors):
    free = np.setdiff1d(np.arange(solid.dof_count), fixed)
    samples = []
    first_inverted = None
    started = perf_counter()
    for q, expected, derivative in zip(projection.coordinates[1:], expected_force,
                                       projection.projected_force[1:]):
        try:
            state = solid.evaluate(basis @ q)
        except InvertedElement:
            first_inverted = float(q[0])
            break
        force = float(-state.force_n[top_z].sum())
        samples.append({
            "shortening_mm": float(q[0]), "anchor_displacement": bool(q[0] in anchors),
            "top_reaction_n": force, "projected_reaction_n": float(1000 * derivative),
            "relative_top_reaction_error": float(force / expected - 1),
            "relative_projected_reaction_error": float(1000 * derivative / expected - 1),
            "relative_full_residual": float(np.linalg.norm(state.force_n[free])
                                            / max(1., np.linalg.norm(state.force_n[fixed]))),
            "minimum_det_f": state.min_det_f,
        })
    return samples, perf_counter() - started, first_inverted


def solve_variant(solid, basis, targets, force, fixed, top_z, anchors, basis_seconds):
    started = perf_counter()
    energy = ReducedElasticEnergy(solid, basis)
    integration_s = perf_counter() - started
    started = perf_counter()
    path = solve_reduced_path(energy, targets)
    solve_s = perf_counter() - started
    samples, audit_s, inverted = audit_reduced_path(solid, basis, path, fixed, top_z, force, anchors)
    held_out = [point for point in samples if not point["anchor_displacement"]]
    summary = {
        "basis_dimension": basis.shape[1], "basis_seconds": basis_seconds,
        "energy_integration_seconds": integration_s, "reduced_solve_seconds": solve_s,
        "full_residual_audit_seconds": audit_s, "requested_steps": len(targets), "audited_steps": len(samples),
        "first_unconverged_projection_mm": path.failed_scale, "first_inverted_audit_mm": inverted, "samples": samples,
        "max_held_out_top_reaction_error": max((abs(s["relative_top_reaction_error"]) for s in held_out), default=None),
        "max_held_out_projected_reaction_error": max((abs(s["relative_projected_reaction_error"])
                                                     for s in held_out), default=None),
        "max_held_out_full_residual": max((s["relative_full_residual"] for s in held_out), default=None),
    }
    guesses = targets[:, None] * basis[:, 0]
    guesses[:len(samples)] = path.coordinates[1:len(samples) + 1] @ basis.T
    return summary, guesses


def force_difference(reference, corrected):
    source = np.array(reference["platen_displacement_mm"])
    destination = np.array(corrected["platen_displacement_mm"])
    shared = np.intersect1d(source[source > 0], destination[destination > 0])
    if not len(shared):
        return None
    expected = np.interp(shared, source, reference["force_n"])
    measured = np.interp(shared, destination, corrected["force_n"])
    return float(np.max(np.abs(measured / expected - 1)))


def timing_totals(case):
    comparison = case["full_equilibrium_comparison"]
    if comparison is None:
        return None
    baseline = comparison["baseline"]
    full = baseline["prep_seconds"] + baseline["solve_seconds"]
    result = {"full_equilibrium_seconds": full}
    if "corrected" in comparison:
        basis = case["variants"]["equilibrium_anchors"]
        training = case["training_run"]
        corrected = comparison["corrected"]
        prepare = (case["reference_solid_setup_seconds"] + training["prep_seconds"] + training["solve_seconds"]
                   + basis["basis_seconds"] + basis["energy_integration_seconds"])
        online = (basis["reduced_solve_seconds"] + basis["full_residual_audit_seconds"]
                  + corrected["prep_seconds"] + corrected["solve_seconds"])
        result.update(off_line_preparation_seconds=prepare, audited_online_solve_seconds=online,
                      first_path_with_preparation_seconds=prepare + online, repeated_path_speedup=full / online)
    if "static_corrected" in comparison:
        variant = case["variants"]["static_derivatives"]
        static = comparison["static_corrected"]
        solid_setup = variant.get("solid_preparation_seconds", case["reference_solid_setup_seconds"])
        static_total = (solid_setup + variant["basis_seconds"]
                        + variant["energy_integration_seconds"] + variant["reduced_solve_seconds"]
                        + variant["full_residual_audit_seconds"] + static["prep_seconds"] + static["solve_seconds"])
        result["first_path_from_static_derivatives_seconds"] = static_total
        result["first_path_from_static_derivatives_speedup"] = full / static_total
    return result


def run_case(name, grid, observed, reference, library, *, time_full):
    data = observed["cases"][name]
    archived = reference["abs_cases"][name][f"{grid[0]}x{grid[1]}-0.5t"]
    dims = data["geometry"]["measured_mm"]
    started = perf_counter()
    mesh, _ = sweep_tube(dims, *grid)
    _, modes = compress(mesh, E_MPA, POISSON, False, accelerate_library=library)
    imperfection = inward_mode(mesh, modes[0], dims, *grid)
    mesh = replace(mesh, nodes=mesh.nodes + imperfection * (IMPERFECTION * dims[2] / 1000))
    mesh_and_modes_s = perf_counter() - started
    _, _, top_z, fixed, motion = compression_boundary(mesh)
    started = perf_counter()
    solid = TotalLagrangianSolid(mesh, elasticity_D(E_MPA * 1e6, POISSON))
    solid_setup_s = perf_counter() - started
    targets = abs_compression_targets(data)
    last = targets[-1]
    if archived["platen_displacement_mm"][-1] < last:
        raise ValueError("the archived full equilibrium path does not cover the benchmark targets")
    archived_force = np.interp(targets, archived["platen_displacement_mm"], archived["force_n"])
    indices = np.unique(np.abs(targets[:, None] - last * np.array([.20, .45, .62, .80, 1.])).argmin(axis=0))
    anchors = targets[indices]

    modes_m = modes.reshape(len(modes), -1).T * .001
    started = perf_counter()
    modal = compression_basis(solid, fixed, motion, modes_m, static_derivatives=False, accelerate_library=library)
    modal_s = perf_counter() - started
    result = {}
    result["modal"], _ = solve_variant(solid, modal, targets, archived_force, fixed, top_z, anchors, modal_s)
    started = perf_counter()
    static = compression_basis(solid, fixed, motion, modes_m, static_derivatives=True, accelerate_library=library)
    static_s = perf_counter() - started
    result["static_derivatives"], static_guesses = solve_variant(solid, static, targets, archived_force, fixed,
                                                                top_z, anchors, static_s)
    print(f"{name} {grid}: checked modal and static bases", flush=True)

    anchor_record, steps = run_compression(mesh, E_MPA, POISSON, anchors, library)
    equilibria = [state for state in steps if state.scale in anchors]
    guesses = None
    if len(equilibria) == len(anchors):
        started = perf_counter()
        enriched = append_equilibrium_directions(modal, anchors, np.stack([s.displacement_m for s in equilibria]))
        enriched_s = modal_s + perf_counter() - started
        result["equilibrium_anchors"], guesses = solve_variant(solid, enriched, targets, archived_force, fixed, top_z,
                                                               anchors, enriched_s)
    print(f"{name} {grid}: {len(equilibria)} equilibrated training points", flush=True)

    comparison = None
    if time_full:
        baseline, _ = run_compression(mesh, E_MPA, POISSON, targets, library)
        static_corrected, _ = run_compression(mesh, E_MPA, POISSON, targets, library,
                                               initial_guesses_m=static_guesses)
        comparison = {
            "baseline": baseline, "static_corrected": static_corrected,
            "static_corrected_relative_reaction_difference": force_difference(baseline, static_corrected),
            "baseline_vs_archived_reaction_difference": force_difference(archived, baseline),
        }
        if guesses is not None:
            corrected, _ = run_compression(mesh, E_MPA, POISSON, targets, library, initial_guesses_m=guesses)
            comparison.update(corrected=corrected, relative_reaction_difference=force_difference(baseline, corrected),
                              corrected_speedup_with_prepared_basis=baseline["solve_seconds"] / corrected["solve_seconds"])
        print(f"{name} {grid}: completed full-equilibrium timing comparison", flush=True)
    case = {
        "case": name, "grid": grid, "dofs": solid.dof_count, "elements": len(mesh.elements),
        "common_mesh_and_mode_seconds": mesh_and_modes_s, "reference_solid_setup_seconds": solid_setup_s,
        "reference_force_n": archived_force.tolist(), "target_shortening_mm": targets.tolist(),
        "anchor_shortening_mm": anchors.tolist(), "training_run": anchor_record, "variants": result,
        "full_equilibrium_comparison": comparison,
    }
    case["timing_totals"] = timing_totals(case)
    return case


def plot_comparison(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = "EHS21-48x20" if "EHS21-48x20" in cases else next(iter(cases))
    case = cases[chosen]
    fig, (force, residual) = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    travel = case["target_shortening_mm"]
    exact = np.asarray(case["reference_force_n"])
    force.plot(travel, exact / 1000, color="#30383A", lw=1.7, label="Full T10 reference")
    for method, label, color in (
        ("modal", "Buckling modes", "#77828E"),
        ("static_derivatives", "Static derivatives", "#AE5935"),
        ("equilibrium_anchors", "Equilibrium anchors", "#286C82"),
    ):
        if method not in case["variants"]:
            continue
        points = case["variants"][method]["samples"]
        steps = [row["shortening_mm"] for row in points]
        force.plot(steps, np.array([row["top_reaction_n"] for row in points]) / 1000, color=color, lw=1.4,
                   label=label)
        held_out = [row for row in points if not row["anchor_displacement"]]
        residual.plot([s["shortening_mm"] for s in held_out],
                      [max(s["relative_full_residual"], 1e-16) for s in held_out],
                      color=color, lw=1.3, marker="o", markersize=3, label=label)
    if "equilibrium_anchors" in case["variants"]:
        for anchor in case["anchor_shortening_mm"]:
            index = travel.index(anchor)
            force.scatter(anchor, exact[index] / 1000, facecolor="white", edgecolor="#286C82", zorder=5, s=22)
    force.set_title(f"{chosen.split('-')[0]} axial reaction", loc="left")
    force.set_ylabel("Force (kN)")
    residual.axhline(1e-8, color="#30383A", lw=1., ls="--", label="Full equilibrium tolerance")
    residual.set(yscale="log", ylabel="Relative free-DOF residual")
    residual.set_title("Equilibrium at held-out points", loc="left")
    for axis in (force, residual):
        axis.set_xlabel("Platen shortening (mm)")
        axis.grid(axis="y", alpha=.20)
        axis.set_axisbelow(True)
        axis.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    """@entry Validate reduced and subsequently corrected equilibrium cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--abs-benchmark", type=Path, required=True)
    parser.add_argument("--nonlinear-benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--time-full", action="store_true")
    args = parser.parse_args()
    observed = json.loads(args.abs_benchmark.read_text())
    reference = json.loads(args.nonlinear_benchmark.read_text())
    if (observed["source"] != SOURCE or reference["source"] != SOURCE
            or observed["source_pdf_sha256"] != reference["source_pdf_sha256"]):
        raise ValueError("ABS and nonlinear references must describe the same experiment")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = {}
    for key in args.cases:
        name, grid = CASES[key]
        cases[key] = run_case(name, grid, observed, reference, args.accelerate_library, time_full=args.time_full)
    result = {"source": SOURCE, "source_pdf_sha256": reference["source_pdf_sha256"],
              "imperfection_in_wall_thicknesses": IMPERFECTION, "cases": cases}
    (args.output_dir / "benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_comparison(cases, args.output_dir / "comparison.png")


if __name__ == "__main__":
    main()

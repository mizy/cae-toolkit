#!/usr/bin/env python3
"""Refine the low-load part of a checked cylindrical lattice bending path."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from assembly import assemble, elasticity_D
from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, pad_nodes
from benchmark_lattice_unilateral_contact import (
    check_roller_exterior, contact_state, force_interpolation_terms, roller_layout, solve_contact,
    seed_roller_stages, source_deck, window_stiffness_bounds,
)
from benchmark_pla_lattice_transfer import loading_slope
from benchmark_print import measure_native
from contact_constraint_solver import prepare_contact_constraints
from mesh_tet import read_msh22
from native_solver import NATIVE_BIN, assemble_native_csr


def accepted_samples(reference, reference_dir):
    samples = reference["stages"].copy()
    for field, folder in (("independent_seating_midpoint_check", "seating-interpolation-check"),
                          ("independent_midpoint_check", "interpolation-check")):
        check = reference[field]
        step = reference_dir / folder / f"contact-{len(check['linear_solves']):02d}"
        samples.append({"head_travel_mm": check["travel_mm"], "calibrated_force_n": check["actual_force_n"],
                        "converged_conditions": str(step.with_name(step.name + "-conditions.json")),
                        "converged_displacement": str(step.with_name(step.name + "-result.u.bin"))})
    return sorted(samples, key=lambda step: step["head_travel_mm"])


def force_windows(samples, windows, series, gaps, dofs, on_head, tied, scale):
    travel = np.array([0., *(step["head_travel_mm"] for step in samples)])
    force = np.array([0., *(step["calibrated_force_n"] for step in samples)])
    if np.any(np.diff(force) <= 0.) or np.any(np.diff(travel) <= 0.):
        raise ValueError("seating samples must be strictly increasing in load and travel")
    signs = np.where(on_head, 1., -1.)
    states = [(gaps, np.zeros(len(gaps)))]
    for step in samples:
        path = Path(step["converged_displacement"])
        stats = json.loads(path.with_name(path.name.replace(".u.bin", ".summary.json")).read_text())
        limit = signs * gaps - np.where(on_head, step["head_travel_mm"] / 1000., 0.)
        states.append(contact_state(np.memmap(path, dtype="<f8", mode="r"), stats["prescribed_reactions_n"],
                                    dofs, signs, limit))
    terms = force_interpolation_terms(states, 1000. * tied, scale)
    margins = [float(np.sqrt(floor + .25 * cross)) for floor, cross in terms]
    stiffness = [loading_slope(travel + series * force, force, (lo / force[-1], hi / force[-1]))["stiffness"]
                 for lo, hi in windows]
    return {"force_n": force.tolist(), "travel_mm": travel.tolist(), "stiffness_n_per_mm": stiffness,
            "force_interpolation_bounds_n": margins,
            "stiffness_interpolation_bounds_n_per_mm": window_stiffness_bounds(force, travel, np.asarray(margins), windows, series),
            "pointwise_stiffness_interpolation_bounds_n_per_mm": window_stiffness_bounds(
                force, travel, np.asarray(margins), windows, series, local_terms=terms,
            )}


def compare_cached_trial(solver, condition, dofs):
    """Time the identical, already-cached active set with and without field recovery."""
    nodal = condition["nodal"]
    previews, recoveries = [], []
    for attempt in range(3):
        u, reactions, seconds = solver.preview(nodal["fixed_dofs"], nodal["prescribed_displacements_m"], dofs)
        stats, field = solver.solve(nodal)
        if attempt:
            previews.append(seconds)
            recoveries.append(stats["time_total_s"])
    expected = dict(stats["prescribed_reactions_n"])
    displacement_error = float(np.max(np.abs(field[dofs] - u)))
    force_error = max(abs(reactions[i] - expected[i]) for i in expected)
    if displacement_error > 1e-9 or force_error > 1e-6:
        raise RuntimeError("projected quantities differed from their recovered values")
    return {"cached_preview_seconds": median(previews), "cached_full_recovery_seconds": median(recoveries),
            "maximum_displacement_difference_m": displacement_error, "maximum_reaction_difference_n": force_error}


def check_native(step, conditions, mesh, output):
    directory = output / "native-check"
    directory.mkdir(exist_ok=True)
    stats, independent = measure_native("check", NATIVE_BIN, "cpu", mesh, directory, conditions, 1, timeout=450.)
    if independent is None:
        raise RuntimeError(stats["error"])
    path = Path(step["converged_displacement"])
    actual = np.fromfile(path, dtype="<f8")
    recovered = json.loads(path.with_name(path.name.replace(".u.bin", ".summary.json")).read_text())
    expected_force = dict(stats["prescribed_reactions_n"])
    relative = float(np.linalg.norm(actual - independent) / np.linalg.norm(independent))
    difference = max(abs(force - expected_force[i]) for i, force in recovered["prescribed_reactions_n"])
    if relative > 1e-8 or difference > 1e-6 or stats["reaction_balance"] > 1e-7:
        raise RuntimeError("independent native equilibrium did not match the recovered sample")
    return {"force_n": step["calibrated_force_n"], "relative_displacement_error": relative,
            "maximum_reaction_difference_n": difference, "seconds": stats["seconds"]["native"]}


def main():
    """@entry Add independently checked stations while retaining the original experiment and fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--accelerate-library", type=Path, required=True)
    parser.add_argument("--projection-batch-width", type=int, choices=(8, 16, 32), default=8)
    parser.add_argument("--projection-cache", type=Path, help="reuse the stored responses for this elastic operator")
    parser.add_argument("--finer-grid", type=int, choices=(5, 6))
    parser.add_argument("--reference-seating", type=Path, help="checked seating samples on the original grid")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if (args.finer_grid is None) != (args.reference_seating is None):
        parser.error("a finer-grid check requires the original seating refinement report")
    reference = json.loads(args.reference.read_text())
    root, output = args.outputs_root, args.output_dir
    source_path = root / "structural-lattice-bending-contact/benchmark.json"
    source = json.loads(source_path.read_text())
    if reference["source_report_sha256"] != sha256(source_path.read_bytes()).hexdigest():
        raise ValueError("the reference path must use the same test and calibration")
    grid = args.finer_grid if args.finer_grid is not None else reference["grid"]
    if args.finer_grid is not None and grid <= reference["grid"]:
        raise ValueError("the comparison grid must be finer than the source grid")
    deck = source_deck(root, grid)
    mesh = deck / "lattice-t10.msh"
    mesh_digest = sha256(mesh.read_bytes()).hexdigest()
    if args.finer_grid is None and reference["mesh_sha256"] != mesh_digest:
        raise ValueError("the reference path must use the same mesh")
    nodes, cells, order = read_msh22(mesh)
    case = json.loads((deck / "t10-conditions.json").read_text())
    groups, _ = pad_nodes(nodes, case, PAD_HALF_WIDTH_MM)
    dofs, on_head, gaps, _, _, _, outside = roller_layout(
        case, nodes, groups, reference["radius_mm_assumed"], reference["head_tilt_deg_assumed"],
    )
    samples = accepted_samples(reference, args.reference.parent)
    first = json.loads(Path(samples[0]["converged_conditions"]).read_text())
    material = first["material"]
    elasticity = np.asarray(material["stiffness_pa"]) if "stiffness_pa" in material else elasticity_D(material["E"], material["nu"])
    calibration = reference["calibration"]
    scale, series = calibration["material_compliance_scale"], calibration["series_compliance_mm_per_n"]
    pad = source["fully_seated_bcc_pads"]["grids"][str(grid)]["cases"]["all-pads"]
    if pad["mesh_sha256"] != mesh_digest:
        raise ValueError("the interpolation reference must share the input grid")
    tied = pad["stiffness_n_per_mm"]
    seeds = None
    if args.reference_seating is None:
        baseline = force_windows(samples, reference["force_windows_n"], series, gaps, dofs, on_head, tied, scale)
        requested_forces = np.linspace(*reference["force_windows_n"][0], 5)
        extra_travel = np.interp(requested_forces, baseline["force_n"], baseline["travel_mm"])
    else:
        seating = json.loads(args.reference_seating.read_text())
        if Path(seating["reference"]).resolve() != args.reference.resolve() or seating["mesh_sha256"] != reference["mesh_sha256"]:
            raise ValueError("the seating report does not belong to the original path")
        samples = sorted(samples + seating["stages"], key=lambda step: step["head_travel_mm"])
        seeds = seed_roller_stages(root, {**reference, "stages": samples}, nodes, groups)
        baseline = seating["refined"]
        requested_forces = [sample["calibrated_force_n"] for sample in samples]
        extra_travel = [sample["head_travel_mm"] for sample in samples]
    extra = []
    start = perf_counter()
    with ExitStack() as stack:
        if seeds is None:
            stiffness, _ = assemble(nodes, cells, elasticity, order)
        else:
            stiffness = stack.enter_context(assemble_native_csr(mesh, material))
        assembled = perf_counter()
        print(f"Elastic operator ready: {assembled - start:.2f} s, {stiffness.nnz} entries", flush=True)
        solver = stack.enter_context(prepare_contact_constraints(
            stiffness, case["nodal"]["fixed_dofs"], dofs, args.accelerate_library,
            response_batch_width=args.projection_batch_width, projection_cache=args.projection_cache,
        ))
        ready = perf_counter()
        print(f"Contact factor ready: {ready - assembled:.2f} s", flush=True)
        for i, (target, travel) in enumerate(zip(requested_forces, extra_travel, strict=True), 1):
            if seeds is None:
                seed = min(samples + extra, key=lambda step: abs(step["head_travel_mm"] - travel))
                fixed = json.loads(Path(seed["converged_conditions"]).read_text())["nodal"]["fixed_dofs"]
                active = np.isin(dofs, fixed)
            else:
                active = seeds[i - 1][1]
            step = solve_contact(case, mesh, output / f"refine-{i:02d}", nodes, groups, material,
                                 initial=active, travel_m=travel / 1000., initial_gap_m=gaps,
                                 reuse=args.reuse, max_iterations=64, condensed=solver, projection_limit=256,
                                 boundary_trials=True, head_entry_limit=64 if seeds is not None else None)
            step["calibrated_force_n"] = step["head_force_n"] / scale
            step["nominal_force_n"] = float(target)
            step["minimum_gap_outside_candidate_bands_m"] = check_roller_exterior(step, outside)
            extra.append(step)
            print(f"Sample {i}: {step['calibrated_force_n']:.4f} N, {len(step['linear_solves'])} trials", flush=True)
        solved = perf_counter()
        representative = min(extra, key=lambda step: abs(step["calibrated_force_n"] - 22.5))
        conditions = json.loads(Path(representative["converged_conditions"]).read_text())
        timing = compare_cached_trial(solver, conditions, dofs)
        projection_counts = {"computed_columns": solver.computed_columns, "loaded_columns": solver.loaded_columns}
    del solver, stiffness
    check = check_native(representative, conditions, mesh, output)
    checked_stations = sorted(samples + extra, key=lambda step: step["head_travel_mm"]) if seeds is None else extra
    refined = force_windows(checked_stations,
                             reference["force_windows_n"], series, gaps, dofs, on_head, tied, scale)
    result = {"reference": str(args.reference), "grid": grid, "mesh_sha256": mesh_digest,
              "reference_seating": str(args.reference_seating) if args.reference_seating else None,
              "projection_batch_width": args.projection_batch_width,
              "projection_counts": projection_counts,
              "force_windows_n": reference["force_windows_n"], "measured_stiffness_n_per_mm": reference["measured_median_n_per_mm"],
              "baseline": baseline, "refined": refined, "stages": extra, "cached_trial_check": timing, "native_check": check,
              "timing": {"assembly_seconds": assembled - start, "factor_seconds": ready - assembled,
                         "sample_path_seconds_with_setup": solved - start, "reused_saved_steps": args.reuse}}
    if seeds is None:
        result["timing"]["five_sample_path_seconds_with_setup"] = solved - start
    report = output / "benchmark.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare cylindrical-head tilt assumptions on the same checked lattice grid."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, pad_nodes
from benchmark_lattice_seating_refinement import check_native, force_windows
from benchmark_lattice_unilateral_contact import check_roller_exterior, head_tilt_gap, roller_layout, solve_contact, source_deck
from contact_constraint_solver import prepare_contact_constraints
from mesh_tet import read_msh22
from native_solver import assemble_native_csr


def angle_response(angle, base_angle, reference, initial_sets, mesh, nodes, groups, body, material, solver, output, *, reuse):
    """Use the reference stations as initial states, then solve all unilateral constraints."""
    dofs, on_head, gaps, _, _, width_gap, outside = roller_layout(body, nodes, groups, reference["radius_mm"], angle)
    y = nodes[dofs[on_head] // 3, 1]
    width = (y.min(), y.max())
    scale, series = reference["scale"], reference["series"]
    samples = []
    start = perf_counter()
    computed_start, loaded_start = solver.computed_columns, solver.loaded_columns
    for i, (base, active) in enumerate(zip(reference["samples"], initial_sets, strict=True), 1):
        centroid_m = base["contact_groups"]["head"]["force_weighted_y_mm"] / 1000.
        # The shift keeps the initial travel near the corresponding reference force.
        shift = head_tilt_gap(centroid_m, angle, width) - head_tilt_gap(centroid_m, base_angle, width)
        travel = base["head_travel_mm"] / 1000. + float(shift)
        target = output / f"sample-{i:02d}"
        sample = solve_contact(body, mesh, target, nodes, groups, material, initial=active,
                               travel_m=travel, initial_gap_m=gaps, reuse=reuse, max_iterations=64,
                               condensed=solver, projection_limit=256, boundary_trials=True, head_entry_limit=64)
        sample["calibrated_force_n"] = sample["head_force_n"] / scale
        sample["reference_force_n"] = base["calibrated_force_n"]
        sample["minimum_gap_outside_candidate_bands_m"] = check_roller_exterior(sample, outside)
        samples.append(sample)
        print(f"Tilt {angle:.2f}, sample {i}/{len(initial_sets)}: {sample['calibrated_force_n']:.3f} N", flush=True)
    fit = force_windows(samples, reference["windows"], series, gaps, dofs, on_head, reference["tied"], scale)
    result = {"head_tilt_deg_assumed": angle, "head_edge_gap_mm": width_gap, "stages": samples, "fit": fit,
              "computed_columns": solver.computed_columns - computed_start,
              "loaded_columns": solver.loaded_columns - loaded_start, "sample_path_seconds": perf_counter() - start}
    (output / "benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def refinement_forces(forces, interval, spacing):
    """Split sampled force segments that overlap the regression interval."""
    lower, upper = interval
    return [float(new_force) for left, right in zip(forces[:-1], forces[1:], strict=True)
            if right > lower and left < upper
            for new_force in np.linspace(left, right, ceil((right - left) / spacing) + 1)[1:-1]]


def refine_angle(previous, reference, mesh, nodes, groups, body, material, solver, output, *, reuse):
    angle = previous["head_tilt_deg_assumed"]
    prior = previous["fit"]
    samples = previous["stages"].copy()
    dofs, on_head, gaps, _, _, _, outside = roller_layout(body, nodes, groups, reference["radius_mm"], angle)
    scale, series = reference["scale"], reference["series"]
    targets = refinement_forces(prior["force_n"], (reference["windows"][1][0], reference["windows"][-1][-1]), 5.)
    travels = np.interp(targets, prior["force_n"], prior["travel_mm"])
    extra = []
    start = perf_counter()
    computed_start, loaded_start = solver.computed_columns, solver.loaded_columns
    for i, (target_force, travel) in enumerate(zip(targets, travels, strict=True), 1):
        seed = min(samples + extra, key=lambda row: abs(row["head_travel_mm"] - travel))
        fixed = json.loads(Path(seed["converged_conditions"]).read_text())["nodal"]["fixed_dofs"]
        step = solve_contact(body, mesh, output / f"refine-{i:02d}", nodes, groups, material,
                             initial=np.isin(dofs, fixed), travel_m=travel / 1000., initial_gap_m=gaps,
                             reuse=reuse, max_iterations=64, condensed=solver, projection_limit=256,
                             boundary_trials=True, head_entry_limit=64)
        step["calibrated_force_n"] = step["head_force_n"] / scale
        step["nominal_force_n"] = target_force
        step["minimum_gap_outside_candidate_bands_m"] = check_roller_exterior(step, outside)
        extra.append(step)
        print(f"Tilt {angle:.2f}, refinement {i}/{len(targets)}: {step['calibrated_force_n']:.3f} N", flush=True)
    fit = force_windows(sorted(samples + extra, key=lambda row: row["head_travel_mm"]), reference["windows"],
                        series, gaps, dofs, on_head, reference["tied"], scale)
    result = {"head_tilt_deg_assumed": angle, "previous_fit": prior, "fit": fit, "added_stages": extra,
              "computed_columns": solver.computed_columns - computed_start,
              "loaded_columns": solver.loaded_columns - loaded_start, "sample_path_seconds": perf_counter() - start}
    (output / "benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main():
    """@entry Compare two angular changes with the existing 0.30 degree fixture benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path, required=True)
    parser.add_argument("--projection-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--refine-from", type=Path, help="densify the 30–70 N range of the original tilt report")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    base = json.loads(args.reference.read_text())
    model = json.loads(Path(base["reference"]).read_text())
    source_path = args.outputs_root / "structural-lattice-bending-contact/benchmark.json"
    source = json.loads(source_path.read_text())
    if model["source_report_sha256"] != sha256(source_path.read_bytes()).hexdigest():
        raise ValueError("the tilted fixtures must share the same experiment")
    deck = source_deck(args.outputs_root, base["grid"])
    mesh = deck / "lattice-t10.msh"
    if sha256(mesh.read_bytes()).hexdigest() != base["mesh_sha256"]:
        raise ValueError("the sensitivity study must use the checked grid")
    nodes, _, order = read_msh22(mesh)
    body = json.loads((deck / "t10-conditions.json").read_text())
    groups, _ = pad_nodes(nodes, body, PAD_HALF_WIDTH_MM)
    dofs, _, _, _, _, _, _ = roller_layout(body, nodes, groups, model["radius_mm_assumed"], model["head_tilt_deg_assumed"])
    active, material = [], None
    for sample in base["stages"]:
        conditions = json.loads(Path(sample["converged_conditions"]).read_text())
        if material is not None and conditions["material"] != material:
            raise ValueError("the base samples must share a material")
        material = conditions["material"]
        active.append(np.isin(dofs, conditions["nodal"]["fixed_dofs"]))
    base_angle = model["head_tilt_deg_assumed"]
    if base_angle != .30 or order != 2:
        raise ValueError("this sensitivity comparison requires the 0.30 degree T10 benchmark")
    tied = source["fully_seated_bcc_pads"]["grids"][str(base["grid"])]["cases"]["all-pads"]
    if tied["mesh_sha256"] != base["mesh_sha256"]:
        raise ValueError("the interpolation bound requires the same tied operator")
    properties = {"radius_mm": model["radius_mm_assumed"], "scale": model["calibration"]["material_compliance_scale"],
                  "series": model["calibration"]["series_compliance_mm_per_n"], "windows": base["force_windows_n"],
                  "samples": base["stages"], "tied": tied["stiffness_n_per_mm"]}
    prior_cases = None
    if args.refine_from is not None:
        previous = json.loads(args.refine_from.read_text())
        if (Path(previous["reference"]).resolve() != args.reference.resolve()
                or previous["mesh_sha256"] != base["mesh_sha256"]):
            raise ValueError("the tilt report must refer to the same checked grid and path")
        if "refined_from" in previous or [row["head_tilt_deg_assumed"] for row in previous["responses"]] != [.25, .35]:
            raise ValueError("the refinement requires the original 0.25 and 0.35 degree responses")
        prior_cases = sorted([*previous["responses"], {"head_tilt_deg_assumed": base_angle,
                             "stages": base["stages"], "fit": base["refined"]}],
                             key=lambda row: row["head_tilt_deg_assumed"])
    responses = []
    started = perf_counter()
    with assemble_native_csr(mesh, material) as stiffness:
        assembled = perf_counter()
        with prepare_contact_constraints(stiffness, body["nodal"]["fixed_dofs"], dofs, args.accelerate_library,
                                         response_batch_width=32, projection_cache=args.projection_cache) as solver:
            ready = perf_counter()
            print(f"Shared elastic operator and factor: {ready - started:.2f} s", flush=True)
            if prior_cases is None:
                for angle in (.25, .35):
                    directory = args.output_dir / f"angle-{angle:.2f}".replace(".", "p")
                    responses.append(angle_response(angle, base_angle, properties, active, mesh, nodes, groups,
                                                    body, material, solver, directory, reuse=args.reuse))
            else:
                for prior in prior_cases:
                    angle = prior["head_tilt_deg_assumed"]
                    directory = args.output_dir / f"angle-{angle:.2f}".replace(".", "p")
                    responses.append(refine_angle(prior, properties, mesh, nodes, groups, body, material,
                                                  solver, directory, reuse=args.reuse))
    del stiffness, solver
    check_stages = responses[-1]["stages"] if prior_cases is None else responses[-1]["added_stages"]
    check_force = 60. if prior_cases is None else 40.
    sample = min(check_stages, key=lambda row: abs(row["calibrated_force_n"] - check_force))
    conditions = json.loads(Path(sample["converged_conditions"]).read_text())
    ref_check = check_native(sample, conditions, mesh, args.output_dir)
    result = {"reference": str(args.reference), "grid": base["grid"], "mesh_sha256": base["mesh_sha256"],
              "force_windows_n": base["force_windows_n"], "baseline": base["refined"],
              "baseline_head_tilt_deg": base_angle, "measured_stiffness_n_per_mm": base["measured_stiffness_n_per_mm"],
              "assembly_seconds": assembled - started, "factor_and_cache_preparation_seconds": ready - assembled,
              "responses": responses, "native_check": {"head_tilt_deg_assumed": .35, **ref_check}}
    if args.refine_from is not None:
        result["refined_from"] = str(args.refine_from)
    report = args.output_dir / "benchmark.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()

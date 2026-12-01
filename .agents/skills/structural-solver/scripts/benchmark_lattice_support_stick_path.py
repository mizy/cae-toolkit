#!/usr/bin/env python3
"""Continue an ideal support-sticking branch while recomputing normal contact."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, pad_nodes
from benchmark_lattice_seating_refinement import check_native
from benchmark_lattice_unilateral_contact import FORCE_TOLERANCE_N, check_roller_exterior, roller_layout, solve_contact, source_deck
from benchmark_pla_lattice_transfer import loading_slope
from contact_constraint_solver import prepare_contact_constraints
from mesh_tet import read_msh22
from native_solver import assemble_native_csr


def stiffness_in_window(samples, low, high):
    ordered = sorted(samples, key=lambda row: row["head_travel_mm"])
    force = np.array([row["calibrated_force_n"] for row in ordered])
    stroke = np.array([row["head_travel_mm"] for row in ordered])
    if force[0] >= low or force[-1] < high or np.any(np.diff(force) <= 0.):
        raise ValueError("the sticking path must rise through the entire load window")
    return loading_slope(stroke, force, (low / force[-1], high / force[-1]))["stiffness"]


def support_traction(nodes, reactions):
    active = [node for node in nodes if 3 * node + 2 in reactions]
    pressure = np.array([reactions[3 * node + 2] for node in active])
    tangential = np.array([[reactions.get(3 * node + i, 0.) for i in (0, 1)] for node in active])
    magnitude = np.linalg.norm(tangential, axis=1)
    carrying = magnitude > FORCE_TOLERANCE_N
    unsupported = carrying & (pressure <= 0.)
    normal = float(pressure.sum())
    if normal <= 0.:
        raise ValueError("support traction summary needs a compressive normal resultant")
    peak = None if np.any(unsupported) else float(np.max(magnitude[carrying] / pressure[carrying], initial=0.))
    return {"active_nodes": len(active), "nodal_peak_required_friction_ratio": peak,
            "sum_tangential_norm_to_normal_force": float(magnitude.sum() / normal),
            "nodes_with_finite_shear_at_nonpositive_pressure": int(unsupported.sum())}


def solve_station(label, travel_mm, seed, *, output, body, mesh, nodes, groups, material, dofs, on_head, gaps,
                  outside, scale, solver, reuse):
    fixed = json.loads(Path(seed["converged_conditions"]).read_text())["nodal"]["fixed_dofs"]
    active = np.isin(dofs, fixed)
    previous = np.memmap(seed["converged_displacement"], dtype="<f8", mode="r").reshape(-1, 3)
    support_motion = previous[dofs // 3, :2]
    result = solve_contact(body, mesh, output / label, nodes, groups, material, initial=np.isin(dofs, fixed),
                           travel_m=travel_mm / 1000., initial_gap_m=gaps, reuse=reuse, max_iterations=64,
                           condensed=solver, projection_limit=256, boundary_trials=True, head_entry_limit=64,
                           support_tangential_motion=support_motion, support_stick_mask=active & ~on_head)
    result["calibrated_force_n"] = result["head_force_n"] / scale
    result["minimum_gap_outside_candidate_bands_m"] = check_roller_exterior(result, outside)
    displacement = Path(result["converged_displacement"])
    stats = json.loads(displacement.with_name(displacement.name.replace(".u.bin", ".summary.json")).read_text())
    reactions = dict(stats["prescribed_reactions_n"])
    result["support_traction"] = {name: support_traction(groups[name], reactions) for name in ("left", "right")}
    print(f"{label}: {result['calibrated_force_n']:.4f} N", flush=True)
    return result


def main():
    """@entry Compare a high-load sticking branch with the frictionless window fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path, required=True)
    parser.add_argument("--projection-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    report = json.loads(args.reference.read_text())
    original_sensitivity = json.loads(Path(report["refined_from"]).read_text())
    baseline = json.loads(Path(report["reference"]).read_text())
    model = json.loads(Path(baseline["reference"]).read_text())
    angle = .35
    branch = next(row for row in report["responses"] if row["head_tilt_deg_assumed"] == angle)
    initial = next(row for row in original_sensitivity["responses"] if row["head_tilt_deg_assumed"] == angle)
    samples = sorted(initial["stages"] + branch["added_stages"], key=lambda row: row["calibrated_force_n"])
    anchor = max((row for row in samples if row["calibrated_force_n"] < 50.), key=lambda row: row["calibrated_force_n"])
    end = min((row for row in samples if row["calibrated_force_n"] >= 70.), key=lambda row: row["calibrated_force_n"])
    coarse = [row for row in samples if anchor["head_travel_mm"] < row["head_travel_mm"] <= end["head_travel_mm"]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    deck = source_deck(args.outputs_root, report["grid"])
    mesh = deck / "lattice-t10.msh"
    if sha256(mesh.read_bytes()).hexdigest() != report["mesh_sha256"]:
        raise ValueError("the support path requires the same reference mesh")
    nodes, _, _ = read_msh22(mesh)
    body = json.loads((deck / "t10-conditions.json").read_text())
    groups, _ = pad_nodes(nodes, body, PAD_HALF_WIDTH_MM)
    dofs, on_head, gaps, _, _, _, outside = roller_layout(body, nodes, groups, model["radius_mm_assumed"], angle)
    reference_u = np.memmap(anchor["converged_displacement"], dtype="<f8", mode="r")
    if reference_u.shape != (3 * len(nodes),):
        raise ValueError("the anchor does not contain a full reference displacement")
    extra_dofs = (3 * (dofs[~on_head] // 3)[:, None] + np.arange(2)).ravel()
    material = json.loads(Path(anchor["converged_conditions"]).read_text())["material"]
    scale = model["calibration"]["material_compliance_scale"]
    if model["calibration"]["series_compliance_mm_per_n"] != 0.:
        raise ValueError("the support path uses the reference case's zero series compliance")
    kwargs = {"output": args.output_dir, "body": body, "mesh": mesh, "nodes": nodes, "groups": groups, "material": material,
              "dofs": dofs, "on_head": on_head, "gaps": gaps, "outside": outside, "scale": scale,
              "reuse": args.reuse}
    start = perf_counter()
    with assemble_native_csr(mesh, material) as stiffness:
        with prepare_contact_constraints(stiffness, body["nodal"]["fixed_dofs"], dofs, args.accelerate_library,
                                         response_batch_width=32, projection_cache=args.projection_cache,
                                         extra_dofs=extra_dofs) as solver:
            ready = perf_counter()
            print(f"Shared operator and factor prepared in {ready - start:.2f} s", flush=True)
            kwargs["solver"] = solver
            accepted = [anchor]
            for i, station in enumerate(coarse, 1):
                accepted.append(solve_station(f"station-{i:02d}", station["head_travel_mm"], accepted[-1], **kwargs))
            coarse_stiffness = stiffness_in_window(accepted, 50., 70.)
            refined_samples = [anchor]
            for i, (left, right) in enumerate(zip([anchor, *coarse[:-1]], coarse, strict=True), 1):
                midpoint = (left["head_travel_mm"] + right["head_travel_mm"]) * .5
                refined_samples.append(solve_station(f"refined-{i:02d}-a", midpoint, refined_samples[-1], **kwargs))
                refined_samples.append(solve_station(f"refined-{i:02d}-b", right["head_travel_mm"], refined_samples[-1], **kwargs))
            refined_stiffness = stiffness_in_window(refined_samples, 50., 70.)
            counts = {"computed_columns": solver.computed_columns, "loaded_columns": solver.loaded_columns,
                      "supplemental_columns": sum(int(i >= len(solver.candidates)) for i in solver.projections)}
            spent = perf_counter() - ready
    del stiffness, solver, kwargs
    result = {"reference": str(args.reference), "mesh_sha256": report["mesh_sha256"], "head_tilt_deg_assumed": angle,
              "anchor_force_n": anchor["calibrated_force_n"], "anchor_displacement": anchor["converged_displacement"],
              "force_window_n": [50., 70.], "measured_median_stiffness_n_per_mm": report["measured_stiffness_n_per_mm"][-1],
              "frictionless_stiffness_n_per_mm": branch["fit"]["stiffness_n_per_mm"][-1],
              "ideal_stick_coarse_stiffness_n_per_mm": coarse_stiffness, "ideal_stick_refined_stiffness_n_per_mm": refined_stiffness,
              "coarse_samples": accepted[1:], "samples": refined_samples[1:],
              "elastic_preparation_seconds": ready - start, "path_seconds": spent, "native_check": None, **counts}
    path = args.output_dir / "benchmark.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    representative = min(refined_samples[1:], key=lambda row: abs(row["calibrated_force_n"] - 60.))
    conditions = json.loads(Path(representative["converged_conditions"]).read_text())
    result["native_check"] = check_native(representative, conditions, mesh, args.output_dir)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()

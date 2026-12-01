#!/usr/bin/env python3
"""Measure the stiffness effect of tangential sticking on checked contact sets."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, pad_nodes
from benchmark_lattice_unilateral_contact import FORCE_TOLERANCE_N, GAP_TOLERANCE_M, contact_state, roller_layout, source_deck
from benchmark_print import measure_native
from contact_constraint_solver import prepare_contact_constraints
from mesh_tet import read_msh22
from native_solver import NATIVE_BIN, assemble_native_csr


PROBE_TRAVEL_M = 1e-4
MODES = ("sliding", "support-stick", "all-stick")


def tangent_deck(nodal, material, stuck_nodes):
    head = np.asarray(nodal["load_nodes"], dtype=np.int64)
    tangential = (3 * np.asarray(stuck_nodes, dtype=np.int64)[:, None] + np.arange(2)).ravel()
    fixed = np.union1d(nodal["fixed_dofs"], tangential)
    if not set(3 * head + 2).issubset(fixed):
        raise ValueError("all driven head nodes must be in the reference contact set")
    return {"material": material, "nodal": {"fixed_dofs": fixed.tolist(), "load_nodes": head.tolist(),
            "load_vector": nodal["load_vector"],
            "prescribed_displacements_m": [[3 * int(node) + 2, -PROBE_TRAVEL_M] for node in head]}}


def first_normal_change(clearance, pressure, active, delta_gap, delta_pressure):
    """Return the allowable probe multiplier before a normal inequality changes."""
    close = ~active & (delta_gap < 0.)
    release = active & (delta_pressure < 0.)
    return min(float(np.min(np.maximum(clearance[close], 0.) / -delta_gap[close], initial=np.inf)),
               float(np.min(np.maximum(pressure[release], 0.) / -delta_pressure[release], initial=np.inf)))


def load_increment_support(initial_gap, initial_pressure, active, delta_gap, delta_pressure,
                           tangential_norm, stick, probe_force):
    """Audit a 1 N increment from the baseline with zero initial tangential force."""
    multiple = 1. / probe_force
    at_gap = initial_gap + multiple * delta_gap
    at_pressure = initial_pressure + multiple * delta_pressure
    allowed = (np.min(at_gap[~active], initial=0.) >= -GAP_TOLERANCE_M
               and np.min(at_pressure[active], initial=0.) >= -FORCE_TOLERANCE_N)
    limit = first_normal_change(initial_gap, initial_pressure, active, delta_gap, delta_pressure)
    required = None
    carrying_tangent = stick & (tangential_norm * multiple > FORCE_TOLERANCE_N)
    if allowed and np.any(stick) and np.all(at_pressure[carrying_tangent] > 0.):
        required = float(np.max(tangential_norm[carrying_tangent] * multiple / at_pressure[carrying_tangent], initial=0.))
    return {"fixed_normal_set_valid_for_one_newton": bool(allowed),
            "first_normal_change_n": probe_force * limit if np.isfinite(limit) else None,
            "nodal_friction_ratio_required_for_one_newton": required}


def summarize(stats, step, source, old_u, old_reactions, dofs, on_head, gaps, nodes, stuck, scale):
    signs = np.where(on_head, 1., -1.)
    full = stats["prescribed_reactions_n"]
    tangent = dict(full)
    motion = np.where(on_head, -PROBE_TRAVEL_M, 0.)
    _, pressure_step = contact_state(step, full, dofs, signs, motion)
    probe_force = float(pressure_step[on_head].sum()) / scale
    work = probe_force * scale * PROBE_TRAVEL_M
    if (probe_force <= 0. or stats["reaction_balance"] > 1e-7 or stats["relative_free_residual"] > 1e-8
            or not np.isclose(2. * stats["strain_energy_j"], work, rtol=1e-6, atol=0.)):
        raise RuntimeError("the tangent did not pass equilibrium and energy checks")
    base_limit = signs * gaps - np.where(on_head, source["head_travel_mm"] / 1000., 0.)
    gap, pressure = contact_state(old_u, old_reactions, dofs, signs, base_limit)
    if gap.min() < -GAP_TOLERANCE_M or pressure.min() < -FORCE_TOLERANCE_N:
        raise RuntimeError("the archived normal contact state failed replay")
    active = np.isin(dofs, list(dict(old_reactions)))
    stick = np.isin(nodes, stuck)
    tangential = np.hypot([tangent.get(3 * int(node), 0.) for node in nodes],
                          [tangent.get(3 * int(node) + 1, 0.) for node in nodes])
    increment = load_increment_support(gap, pressure, active, signs * (motion - step[dofs]),
                                       pressure_step, tangential, stick, probe_force)
    return {"tangent_stiffness_n_per_mm": probe_force / (1000. * PROBE_TRAVEL_M),
            "fixed_tangential_nodes": len(stuck), "equilibrium_relative_error": stats["relative_free_residual"],
            "energy_relative_error": abs(2. * stats["strain_energy_j"] / work - 1.),
            "time_seconds": stats.get("time_total_s", stats.get("seconds", {}).get("native")), **increment}


def main():
    """@entry Test tangent stiffness at the low, middle, and high ends of the upper force window."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path, required=True)
    parser.add_argument("--projection-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    refined = json.loads(args.reference.read_text())
    previous = json.loads(Path(refined["refined_from"]).read_text())
    baseline = json.loads(Path(refined["reference"]).read_text())
    model = json.loads(Path(baseline["reference"]).read_text())
    angle = .35
    subset = next(row for row in refined["responses"] if row["head_tilt_deg_assumed"] == angle)
    earlier = next(row for row in previous["responses"] if row["head_tilt_deg_assumed"] == angle)
    samples = subset["added_stages"] + earlier["stages"]
    selected = [min(samples, key=lambda row: abs(row["calibrated_force_n"] - force)) for force in (50., 60., 70.)]
    deck = source_deck(args.outputs_root, refined["grid"])
    mesh = deck / "lattice-t10.msh"
    digest = sha256(mesh.read_bytes()).hexdigest()
    if digest != refined["mesh_sha256"] or digest != previous["mesh_sha256"]:
        raise ValueError("the tangent cases must use the reference grid")
    coordinates, _, _ = read_msh22(mesh)
    body = json.loads((deck / "t10-conditions.json").read_text())
    groups, _ = pad_nodes(coordinates, body, PAD_HALF_WIDTH_MM)
    dofs, on_head, gaps, *_ = roller_layout(body, coordinates, groups, model["radius_mm_assumed"], angle)
    nodes = dofs // 3
    scale = model["calibration"]["material_compliance_scale"]
    series = model["calibration"]["series_compliance_mm_per_n"]
    if series != 0.:
        raise ValueError("the tangent study currently uses the calibrated zero series compliance")
    cases = [json.loads(Path(row["converged_conditions"]).read_text()) for row in selected]
    material = cases[0]["material"]
    if any(case["material"] != material or any(case["nodal"]["load_vector"]) for case in cases):
        raise ValueError("the reference states must share elasticity and use displacement loading")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    entries = [{"reference_force_n": row["calibrated_force_n"], "reference": row["converged_conditions"], "modes": {}}
               for row in selected]
    started = perf_counter()
    with assemble_native_csr(mesh, material) as stiffness:
        with prepare_contact_constraints(stiffness, body["nodal"]["fixed_dofs"], dofs, args.accelerate_library,
                                         response_batch_width=32, projection_cache=args.projection_cache) as solver:
            setup = perf_counter() - started
            for i, (sample, case, entry) in enumerate(zip(selected, cases, entries, strict=True), 1):
                tangent = tangent_deck(case["nodal"], material, [])
                nodal = tangent["nodal"]
                state = solver.projected_state(nodal["fixed_dofs"], nodal["prescribed_displacements_m"], dofs)
                stats, field = solver.recover_projected(state)
                baseline_path = Path(sample["converged_displacement"])
                old = json.loads(baseline_path.with_name(baseline_path.name.replace(".u.bin", ".summary.json")).read_text())
                baseline_u = np.memmap(baseline_path, dtype="<f8", mode="r")
                entry["modes"]["sliding"] = summarize(stats, field, sample, baseline_u, old["prescribed_reactions_n"],
                                                        dofs, on_head, gaps, nodes, [], scale)
                print(f"Sliding tangent {i}/3: {entry['modes']['sliding']['tangent_stiffness_n_per_mm']:.3f} N/mm", flush=True)
            projection_columns = solver.computed_columns
    del stiffness, solver, field
    for i, (sample, case, entry) in enumerate(zip(selected, cases, entries, strict=True), 1):
        baseline_path = Path(sample["converged_displacement"])
        old = json.loads(baseline_path.with_name(baseline_path.name.replace(".u.bin", ".summary.json")).read_text())
        baseline_u = np.memmap(baseline_path, dtype="<f8", mode="r")
        active = np.isin(dofs, case["nodal"]["fixed_dofs"])
        folder = output / f"state-{i:02d}"
        folder.mkdir(exist_ok=True)
        for mode, stuck in (("support-stick", nodes[active & ~on_head]), ("all-stick", nodes[active])):
            tangent = tangent_deck(case["nodal"], material, stuck)
            summary = folder / f"{mode}-result.summary.json"
            if args.reuse and summary.exists():
                saved = json.loads((folder / f"{mode}-conditions.json").read_text())
                if saved != {**tangent, "backend": "cpu"}:
                    raise ValueError("cached tangent conditions are incompatible")
                stats = json.loads(summary.read_text())
                field = np.fromfile(folder / f"{mode}-result.u.bin", dtype="<f8")
            else:
                stats, field = measure_native(mode, NATIVE_BIN, "cpu", mesh, folder, tangent, 1, timeout=450.)
                if field is None:
                    raise RuntimeError(stats["error"])
            row = summarize(stats, field, sample, baseline_u, old["prescribed_reactions_n"], dofs, on_head,
                            gaps, nodes, stuck, scale)
            entry["modes"][mode] = row
            print(f"State {i}/3, {mode}: {row['tangent_stiffness_n_per_mm']:.3f} N/mm", flush=True)
        stiffnesses = [entry["modes"][mode]["tangent_stiffness_n_per_mm"] for mode in MODES]
        if any(b < a * (1. - 1e-7) for a, b in zip(stiffnesses[:-1], stiffnesses[1:], strict=True)):
            raise RuntimeError("adding tangential constraints reduced the elastic stiffness")
    result = {"reference": str(args.reference), "mesh_sha256": digest, "head_tilt_deg_assumed": angle,
              "probe_travel_mm": 1000. * PROBE_TRAVEL_M, "states": entries, "elastic_preparation_seconds": setup,
              "computed_projection_columns": projection_columns}
    path = output / "benchmark.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()

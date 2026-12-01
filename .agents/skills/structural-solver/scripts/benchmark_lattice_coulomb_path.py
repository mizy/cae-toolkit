#!/usr/bin/env python3
"""Solve incremental Coulomb support contact on the verified BCC bending fixture."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, pad_nodes
from benchmark_lattice_support_stick_path import stiffness_in_window
from benchmark_lattice_unilateral_contact import (
    CONTACT_STIFFNESS_N_PER_M, FORCE_TOLERANCE_N, GAP_TOLERANCE_M, check_roller_exterior,
    next_contact_set, roller_layout, source_deck,
)
from benchmark_print import measure_native
from contact_constraint_solver import prepare_contact_constraints
from contact_coulomb import (
    FRICTION_FORCE_TOLERANCE_N, FixedNormalFriction, YAW_LENGTH_M, lateral_rigid_basis,
    recover_friction_fields, solve_friction_disks,
)
from mesh_tet import read_msh22
from native_solver import NATIVE_BIN, assemble_native_csr


def rigid_shift(field, nodes, motion, *, direction=1.):
    displacement = field.reshape(-1, 3)
    displacement[:, 0] += direction * (motion[0] - motion[2] * nodes[:, 1] / YAW_LENGTH_M)
    displacement[:, 1] += direction * (motion[1] + motion[2] * nodes[:, 0] / YAW_LENGTH_M)


@dataclass(frozen=True)
class CoulombStation:
    contact: FixedNormalFriction
    traction: np.ndarray
    motion: np.ndarray
    normal_displacement: np.ndarray
    reactions: dict
    head_nodes: list
    sample: dict

    def support_motion(self, nodes, dofs):
        coordinates = nodes[dofs[::2] // 3]
        return self.contact.tangential_response(self.traction, dofs) + (lateral_rigid_basis(coordinates) @ self.motion).ravel()


def solve_station(solver, nodes, dofs, on_head, gaps, pinned_lateral, old_fixed, old_motion, travel_mm, mu, scale):
    active = np.isin(dofs, old_fixed)
    signs = np.where(on_head, 1., -1.)
    limits = signs * gaps - np.where(on_head, travel_mm / 1000., 0.)
    seen = set()
    pressure_iterations = 0
    start = perf_counter()
    for normal_iteration in range(1, 65):
        key = active.tobytes()
        if key in seen:
            raise RuntimeError("Coulomb normal active set repeated")
        seen.add(key)
        support = active & ~on_head
        if not np.any(support) or not np.any(active & on_head):
            raise RuntimeError("the provisional contact set lost a support or the head")
        held = np.union1d(pinned_lateral, dofs[active])
        boundary = [[int(i), float(d)] for i, d in zip(dofs[active], limits[active], strict=True) if d != 0.]
        tangential = (dofs[support, None] - 2 + np.arange(2)).ravel()
        basis = lateral_rigid_basis(nodes[dofs[support] // 3])
        contact = FixedNormalFriction(solver, held, boundary, dofs, tangential)
        drift = contact.tangential_motion - old_motion(tangential)
        pressure = np.array([max(contact.base.reactions[i], 0.) for i in dofs[support]])
        previous_residual = None
        relaxation = .7
        traction = None
        for _ in range(64):
            traction, motion, _ = solve_friction_disks(contact.compliance, drift, basis, mu * pressure, traction)
            movement, reactions = contact.normal_response(traction)
            updated = np.maximum([reactions[i] for i in dofs[support]], 0.)
            pressure_iterations += 1
            residual = updated - pressure
            if np.max(np.abs(residual)) <= 2e-7:
                break
            if previous_residual is not None:
                # Scalar Aitken relaxation of the coupled pressure fixed point.
                change = residual - previous_residual
                magnitude = change @ change
                if magnitude > 0.:
                    relaxation = float(np.clip(-relaxation * (previous_residual @ change) / magnitude, .25, 1.5))
            pressure = np.maximum(pressure + relaxation * residual, 0.)
            previous_residual = residual
        else:
            raise RuntimeError("the coupled friction and normal pressures did not converge")
        gap = signs * (limits - movement)
        normal_force = -signs * np.array([reactions.get(i, 0.) for i in dofs])
        if (gap.min() >= -GAP_TOLERANCE_M and normal_force.min() >= -FORCE_TOLERANCE_N
                and np.max(np.abs(gap[active]), initial=0.) <= GAP_TOLERANCE_M):
            break
        active = next_contact_set(normal_force - CONTACT_STIFFNESS_N_PER_M * gap, active, on_head, 64)
    else:
        raise RuntimeError("Coulomb normal contact did not converge")

    head_nodes = (dofs[active & on_head] // 3).tolist()
    sample = {"head_travel_mm": travel_mm, "calibrated_force_n": float(normal_force[on_head].sum() / scale),
              "active_support_nodes": int(support.sum()), "normal_trials": normal_iteration,
              "pressure_iterations": pressure_iterations, "minimum_gap_m": float(gap.min()),
              "minimum_compression_n": float(normal_force.min()), "lateral_rigid_motion_m": motion.tolist(),
              "projection_seconds": perf_counter() - start}
    return CoulombStation(contact, traction, motion, movement, reactions, head_nodes, sample)


def archive_station(station, recovered_field, previous, nodes, dofs, lateral, mu, target, material, scale, outside):
    start = perf_counter()
    stats, field, loads = recovered_field
    recovered = dict(stats["prescribed_reactions_n"])
    max_gauge_force = max(abs(recovered[i]) for i in lateral)
    if stats["reaction_balance"] > 1e-7 or max_gauge_force > 1e-6:
        raise RuntimeError("the support result left a spurious in-plane gauge reaction")
    if max(abs(value - station.reactions[i]) for i, value in recovered.items()) > 1e-6:
        raise RuntimeError("recovered reactions differ from the projected contact result")
    rigid_shift(field, nodes, station.motion)
    tangential = station.contact.tangential
    old_u = np.memmap(previous, dtype="<f8", mode="r")
    slip = (field[tangential] - old_u[tangential]).reshape(-1, 2)
    traction_2d = station.traction.reshape(-1, 2)
    pressure = np.array([max(recovered[i + 2], 0.) for i in tangential[::2]])
    radius = mu * pressure
    magnitude = np.linalg.norm(traction_2d, axis=1)
    cone_error = float(np.max(magnitude - radius, initial=0.))
    projected = traction_2d - 1e6 * slip
    projected *= np.minimum(1., radius / np.maximum(np.linalg.norm(projected, axis=1), 1e-30))[:, None]
    friction_error = float(np.max(np.abs(projected - traction_2d)))
    if (cone_error > 1e-6 or friction_error > FRICTION_FORCE_TOLERANCE_N
            or float(np.max(np.abs(field[dofs] - station.normal_displacement))) > 1e-9):
        raise RuntimeError("the recovered result failed its Coulomb cone or displacement check")
    loss = -float(traction_2d.ravel() @ slip.ravel()) / scale
    if loss < -1e-9:
        raise RuntimeError("the support increment generated friction work")
    target.mkdir(parents=True, exist_ok=True)
    conditions_path = target / "contact-conditions.json"
    displacement_path = target / "contact-result.u.bin"
    base = station.contact.base
    conditions = {"backend": "cpu", "material": material, "nodal": {
        "fixed_dofs": base.fixed.tolist(), "load_nodes": station.head_nodes,
        "load_vector": loads.tolist(), "prescribed_displacements_m": list(base.prescribed.items()),
    }}
    conditions_path.write_text(json.dumps(conditions))
    field.astype("<f8", copy=False).tofile(displacement_path)
    (target / "contact-result.summary.json").write_text(json.dumps(stats, allow_nan=False))
    sample = {**station.sample, "coefficient": mu, "previous": previous,
              "sliding_support_nodes": int(np.count_nonzero(np.linalg.norm(slip, axis=1) > 1e-9)),
              "friction_work_j": loss, "maximum_gauge_force_n": max_gauge_force, "cone_excess_n": cone_error,
              "friction_residual_n": friction_error, "converged_conditions": str(conditions_path),
              "converged_displacement": str(displacement_path), "recovery": stats["relative_free_residual"]}
    sample["minimum_gap_outside_candidate_bands_m"] = check_roller_exterior(sample, outside)
    sample["driver_seconds"] = station.sample["projection_seconds"] + stats["time_total_s"] + perf_counter() - start
    (target / "sample.json").write_text(json.dumps(sample, indent=2, allow_nan=False) + "\n")
    return sample


def run_path(mu, strokes, anchor, output, solver, nodes, dofs, on_head, gaps, lateral, material, scale, outside, *,
             reuse, recovery_batch_size=1):
    steps = [anchor]
    pending = []
    reused_stations = 0
    recovery_seconds = 0.
    start = perf_counter()

    def append(step):
        steps.append(step)
        print(f"mu {mu:g} {output.name} {len(steps)-1}/{len(strokes)}: {step['calibrated_force_n']:.4f} N, "
              f"{step['sliding_support_nodes']} sliding support nodes", flush=True)

    def flush():
        nonlocal recovery_seconds
        if not pending:
            return
        recovery_start = perf_counter()
        recovered = recover_friction_fields([(station.contact, station.traction) for station, _ in pending])
        for (station, target), field in zip(pending, recovered, strict=True):
            append(archive_station(station, field, steps[-1]["converged_displacement"], nodes, dofs, lateral,
                                   mu, target, material, scale, outside))
        pending.clear()
        recovery_seconds += perf_counter() - recovery_start

    for i, travel in enumerate(strokes, 1):
        folder = output / f"step-{i:02d}"
        saved = folder / "sample.json"
        if reuse and saved.is_file():
            flush()
            step = json.loads(saved.read_text())
            if step["head_travel_mm"] != travel or step["coefficient"] != mu or step["previous"] != steps[-1]["converged_displacement"]:
                raise ValueError("saved Coulomb step differs from this load history")
            reused_stations += 1
            append(step)
            continue
        if pending:
            prior = pending[-1][0]
            old_fixed = prior.contact.base.fixed
            old_motion = lambda observed: prior.support_motion(nodes, observed)
        else:
            previous = steps[-1]
            old_fixed = json.loads(Path(previous["converged_conditions"]).read_text())["nodal"]["fixed_dofs"]
            old_motion = np.memmap(previous["converged_displacement"], dtype="<f8", mode="r").__getitem__
        try:
            station = solve_station(solver, nodes, dofs, on_head, gaps, lateral, old_fixed, old_motion, travel, mu, scale)
        except RuntimeError as error:
            flush()
            raise RuntimeError(f"support contact failed at step {i}, travel {travel:.8g} mm") from error
        pending.append((station, folder))
        if len(pending) == recovery_batch_size:
            flush()
    flush()
    return {"coefficient": mu, "stations": steps[1:], "stiffness_n_per_mm": stiffness_in_window(steps, 50., 70.),
            "path_seconds": perf_counter() - start, "recovery_and_archive_seconds": recovery_seconds,
            "recovery_batch_size": recovery_batch_size, "reused_stations": reused_stations}


def native_check(sample, nodes, mesh, output):
    directory = output / "native-check"
    directory.mkdir(exist_ok=True)
    conditions = json.loads(Path(sample["converged_conditions"]).read_text())
    stats, field = measure_native("check", NATIVE_BIN, "cpu", mesh, directory, conditions, 1, timeout=450.)
    if field is None:
        raise RuntimeError(stats["error"])
    # The native solve retains the algebraic gauges. Restore the recovered rigid displacement.
    rigid_shift(field, nodes, np.asarray(sample["lateral_rigid_motion_m"]))
    archive = Path(sample["converged_displacement"])
    archived = np.fromfile(archive, dtype="<f8")
    relative = float(np.linalg.norm(field - archived) / np.linalg.norm(field))
    direct = dict(stats["prescribed_reactions_n"])
    old = json.loads(archive.with_name(archive.name.replace(".u.bin", ".summary.json")).read_text())
    reaction_error = max(abs(direct[i] - value) for i, value in old["prescribed_reactions_n"])
    if relative > 1e-8 or reaction_error > 1e-6 or stats["reaction_balance"] > 1e-7:
        raise RuntimeError("native Coulomb field check failed")
    return {"force_n": sample["calibrated_force_n"], "relative_displacement_error": relative,
            "maximum_reaction_difference_n": reaction_error, "seconds": stats["seconds"]["native"]}


def compare_recovery_paths(batched, serial):
    field_error = force_error = reaction_error = 0.
    for batch, single in zip(batched["stations"], serial["stations"], strict=True):
        batch_path = Path(batch["converged_displacement"])
        single_path = Path(single["converged_displacement"])
        batch_u = np.memmap(batch_path, dtype="<f8", mode="r")
        single_u = np.memmap(single_path, dtype="<f8", mode="r")
        batch_r, single_r = [
            dict(json.loads(path.with_name(path.name.replace(".u.bin", ".summary.json")).read_text())["prescribed_reactions_n"])
            for path in (batch_path, single_path)
        ]
        if batch_r.keys() != single_r.keys() or batch["sliding_support_nodes"] != single["sliding_support_nodes"]:
            raise RuntimeError("batched recovery changed a verified contact state")
        field_error = max(field_error, float(np.linalg.norm(batch_u - single_u) / np.linalg.norm(single_u)))
        force_error = max(force_error, abs(batch["calibrated_force_n"] - single["calibrated_force_n"]))
        reaction_error = max(reaction_error, max(abs(value - single_r[dof]) for dof, value in batch_r.items()))
    stiffness_error = abs(batched["stiffness_n_per_mm"] - serial["stiffness_n_per_mm"])
    if field_error > 1e-7 or max(force_error, reaction_error) > 1e-5 or stiffness_error > 1e-3:
        raise RuntimeError("batched and serial field recovery disagree")
    return {"serial_path_seconds": serial["path_seconds"], "batched_path_seconds": batched["path_seconds"],
            "serial_recovery_and_archive_seconds": serial["recovery_and_archive_seconds"],
            "batched_recovery_and_archive_seconds": batched["recovery_and_archive_seconds"],
            "maximum_relative_field_difference": field_error, "maximum_head_force_difference_n": force_error,
            "maximum_reaction_difference_n": reaction_error, "window_stiffness_difference_n_per_mm": stiffness_error}


def unloaded_anchor(output, nodes, dofs, on_head, gaps, lateral, material):
    touching = gaps <= GAP_TOLERANCE_M
    positions = nodes[dofs // 3, 0]
    if not (np.any(touching & on_head) and np.any(touching & ~on_head & (positions < 0.))
            and np.any(touching & ~on_head & (positions > 0.))):
        raise ValueError("the undeformed specimen must touch the head and both supports")
    path = output / "unloaded-conditions.json"
    field = output / "unloaded.u.bin"
    zero = np.zeros(3 * len(nodes), dtype="<f8")
    zero.tofile(field)
    path.write_text(json.dumps({"backend": "cpu", "material": material, "nodal": {
        "fixed_dofs": np.union1d(lateral, dofs[touching]).tolist(),
        "load_nodes": (dofs[touching & on_head] // 3).tolist(),
        "load_vector": zero.tolist(), "prescribed_displacements_m": [],
    }}))
    return {"head_travel_mm": 0., "calibrated_force_n": 0.,
            "converged_conditions": str(path), "converged_displacement": str(field)}


def split_early_strokes(landmarks, max_step_mm):
    return [float(travel) for lo, hi in zip(landmarks[:-1], landmarks[1:], strict=True)
            for travel in np.linspace(lo, hi, 1 + int(np.ceil((hi - lo) / max_step_mm)))[1:]]


def full_path_metrics(path, anchor, windows):
    stations = [anchor, *path["stations"]]
    return {
        "stiffness_n_per_mm": [stiffness_in_window(stations, lo, hi) for lo, hi in windows],
        "friction_work_j": sum(row["friction_work_j"] for row in path["stations"]),
    }


def compare_full_history(paths, anchor, reference, refined):
    fit_windows = refined["force_windows_n"]
    branches = {name: full_path_metrics(path, anchor, fit_windows) for name, path in paths.items()}
    full = {row["head_travel_mm"]: row["calibrated_force_n"] for row in paths["mu-0p4-full-fine"]["stations"]}
    late = reference["paths"]["mu-0p4-fine"]
    return {"force_windows_n": fit_windows, "measured_stiffness_n_per_mm": refined["measured_stiffness_n_per_mm"],
            "branches": branches, "late_anchor_force_n": reference["anchor_force_n"],
            "late_anchor_upper_stiffness_n_per_mm": late["stiffness_n_per_mm"],
            "maximum_force_difference_vs_late_anchor_n": max(
                abs(full[row["head_travel_mm"]] - row["calibrated_force_n"]) for row in late["stations"]),
            "maximum_force_difference_at_common_strokes_vs_early_refinement_n": max(
                abs(full[row["head_travel_mm"]] - row["calibrated_force_n"])
                for row in paths["mu-0p4-full"]["stations"] if row["head_travel_mm"] in full),
            }


def compare_full_friction(paths, anchor, reference, refined):
    baseline = reference["paths"]["mu-0p4-full"]
    windows = refined["force_windows_n"]
    measured = refined["measured_stiffness_n_per_mm"]
    comparisons = {}
    for name, path in {**paths, "mu-0p4-full": baseline}.items():
        metrics = full_path_metrics(path, anchor, windows)
        errors = [actual / test - 1. for actual, test in zip(metrics["stiffness_n_per_mm"], measured, strict=True)]
        force_difference = [point["calibrated_force_n"] - ref["calibrated_force_n"]
                            for point, ref in zip(path["stations"], baseline["stations"], strict=True)]
        comparisons[name] = {
            **metrics, "coefficient": path["coefficient"], "relative_stiffness_errors": errors,
            "maximum_absolute_relative_stiffness_error": max(abs(error) for error in errors),
            "force_differences_from_mu_0p4_n_at_common_travels": force_difference,
        }
    return {"force_windows_n": windows, "measured_stiffness_n_per_mm": measured, "branches": comparisons}


def main():
    """@entry Benchmark friction, load history and field recovery on the checked fixture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path, required=True)
    parser.add_argument("--projection-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--recovery-batch-size", type=int, default=1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-serial", action="store_true",
                       help="also run the half-step path with serial recovery on the same factor")
    modes.add_argument("--from-first-contact", type=Path, metavar="LATE_PATH_REPORT",
                       help="recompute the friction history from zero and compare with the archived late start")
    modes.add_argument("--compare-full-friction", type=Path, metavar="FULL_PATH_REPORT",
                       help="compare friction from zero load at 0, 0.20 and the verified 0.40 history")
    args = parser.parse_args()
    if not 1 <= args.recovery_batch_size <= 32:
        parser.error("--recovery-batch-size must be between 1 and 32")
    if args.compare_serial and args.recovery_batch_size == 1:
        parser.error("--compare-serial requires a recovery batch size greater than one")
    history = json.loads(args.reference.read_text())
    refined = json.loads(Path(history["reference"]).read_text())
    baseline = json.loads(Path(refined["reference"]).read_text())
    model = json.loads(Path(baseline["reference"]).read_text())
    deck = source_deck(args.outputs_root, refined["grid"])
    mesh = deck / "lattice-t10.msh"
    if sha256(mesh.read_bytes()).hexdigest() != history["mesh_sha256"]:
        raise ValueError("the Coulomb benchmark requires the same grid")
    nodes, _, _ = read_msh22(mesh)
    body = json.loads((deck / "t10-conditions.json").read_text())
    groups, _ = pad_nodes(nodes, body, PAD_HALF_WIDTH_MM)
    angle = history["head_tilt_deg_assumed"]
    dofs, on_head, gaps, _, _, _, outside = roller_layout(body, nodes, groups, model["radius_mm_assumed"], angle)
    anchor_field = Path(history["anchor_displacement"])
    condition_path = anchor_field.with_name(anchor_field.name.replace("-result.u.bin", "-conditions.json"))
    conditions = json.loads(condition_path.read_text())
    earlier = json.loads(Path(refined["refined_from"]).read_text())
    anchor = next(row for data in earlier["responses"] for row in data["stages"]
                  if Path(row["converged_displacement"]) == anchor_field)
    coarse = [row["head_travel_mm"] for row in history["coarse_samples"]]
    fine = [row["head_travel_mm"] for row in history["samples"]]
    pinned = body["nodal"]["fixed_dofs"]
    lateral = np.asarray([dof for dof in pinned if dof % 3 != 2])
    extra = (dofs[~on_head, None] - 2 + np.arange(2)).ravel()
    scale = model["calibration"]["material_compliance_scale"]
    if model["calibration"]["series_compliance_mm_per_n"] != 0.:
        raise ValueError("this comparison uses the checked zero series fixture")
    material = conditions["material"]
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    jobs = [("mu-0p2", .2, coarse), ("mu-0p4", .4, coarse), ("mu-0p4-fine", .4, fine)]
    check_name, check_force = "mu-0p4-fine", 60.
    late = None
    full = None
    if args.from_first_contact:
        late = json.loads(args.from_first_contact.read_text())
        if (late["mesh_sha256"] != history["mesh_sha256"] or late["head_tilt_deg_assumed"] != angle
                or Path(late["reference"]).resolve() != args.reference.resolve()
                or [row["head_travel_mm"] for row in late["paths"]["mu-0p4-fine"]["stations"]] != fine):
            raise ValueError("the late path must use this mesh, fixture and upper load history")
        start_travel = anchor["head_travel_mm"]
        branch = next(row for row in refined["responses"] if row["head_tilt_deg_assumed"] == angle)
        landmarks = [travel for travel in branch["fit"]["travel_mm"] if travel <= start_travel]
        jobs = [("mu-0p4-full", .4, split_early_strokes(landmarks, .012) + fine),
                ("mu-0p4-full-fine", .4, split_early_strokes(landmarks, .006) + fine)]
        check_name, check_force = "mu-0p4-full-fine", 24.
        anchor = unloaded_anchor(output, nodes, dofs, on_head, gaps, lateral, material)
    elif args.compare_full_friction:
        full = json.loads(args.compare_full_friction.read_text())
        reference = full["paths"]["mu-0p4-full"]
        if (full["mesh_sha256"] != history["mesh_sha256"] or full["head_tilt_deg_assumed"] != angle
                or Path(full["reference"]).resolve() != args.reference.resolve() or full["anchor_force_n"] != 0.
                or reference["coefficient"] != .4):
            raise ValueError("the comparison requires the checked zero-load history at 0.40 on this mesh and fixture")
        strokes = [row["head_travel_mm"] for row in reference["stations"]]
        jobs = [("mu-0-full", 0., strokes), ("mu-0p2-full", .2, strokes)]
        check_name = "mu-0p2-full"
        anchor = unloaded_anchor(output, nodes, dofs, on_head, gaps, lateral, material)
    start = perf_counter()
    paths = {}
    with assemble_native_csr(mesh, material) as stiffness:
        with prepare_contact_constraints(stiffness, pinned, dofs, args.accelerate_library,
                                         response_batch_width=32, projection_cache=args.projection_cache, extra_dofs=extra) as solver:
            prep = perf_counter() - start
            print(f"Shared factor and response cache: {prep:.2f} s", flush=True)
            for name, mu, strokes in jobs:
                paths[name] = run_path(mu, strokes, anchor, output / name, solver, nodes, dofs, on_head, gaps,
                                       lateral, material, scale, outside, reuse=args.reuse and not (
                                           args.compare_serial and name == "mu-0p4-fine"),
                                       recovery_batch_size=args.recovery_batch_size)
                (output / f"{name}.json").write_text(json.dumps(paths[name], indent=2, allow_nan=False) + "\n")
            comparison = None
            if args.compare_serial:
                serial = run_path(.4, fine, anchor, output / "mu-0p4-fine-serial", solver, nodes, dofs, on_head, gaps,
                                  lateral, material, scale, outside, reuse=False)
                (output / "mu-0p4-fine-serial.json").write_text(json.dumps(serial, indent=2, allow_nan=False) + "\n")
                comparison = compare_recovery_paths(paths["mu-0p4-fine"], serial)
                print("Batched versus serial:", json.dumps(comparison), flush=True)
            counts = {"loaded_columns": solver.loaded_columns, "computed_columns": solver.computed_columns}
    del stiffness, solver
    check = min(paths[check_name]["stations"], key=lambda point: abs(point["calibrated_force_n"] - check_force))
    validation = native_check(check, nodes, mesh, output)
    result = {"reference": str(args.reference), "mesh_sha256": history["mesh_sha256"],
              "anchor_force_n": anchor["calibrated_force_n"], "head_tilt_deg_assumed": angle, "force_window_n": [50., 70.],
              "measured_stiffness_n_per_mm": history["measured_median_stiffness_n_per_mm"],
              "frictionless_stiffness_n_per_mm": history["frictionless_stiffness_n_per_mm"],
              "ideal_stick_stiffness_n_per_mm": history["ideal_stick_refined_stiffness_n_per_mm"],
              "shared_preparation_seconds": prep, "paths": paths, "native_check": validation, **counts}
    if comparison is not None:
        result["recovery_comparison"] = comparison
    if late is not None:
        result["late_path_report"] = str(args.from_first_contact)
        result["loading_history_comparison"] = compare_full_history(paths, anchor, late, refined)
    if full is not None:
        result["full_path_report"] = str(args.compare_full_friction)
        result["full_friction_comparison"] = compare_full_friction(paths, anchor, full, refined)
    p = output / "benchmark.json"
    p.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(p)


if __name__ == "__main__":
    main()

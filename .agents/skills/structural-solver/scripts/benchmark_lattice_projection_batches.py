#!/usr/bin/env python3
"""Compare batching on one fine-grid stiffness factor and replay a real contact case."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, pad_nodes
from benchmark_lattice_unilateral_contact import GROUPS, source_deck
from contact_constraint_solver import prepare_contact_constraints
from mesh_tet import read_msh22
from native_solver import assemble_native_csr


def measure_projections(solver, requested, width, *, copy_rhs):
    """Measure a cold projection cache under an already prepared factor."""
    solver.response_batch_width = width
    solver.solve_response = solver.factor if copy_rhs else solver.factor.solve_in_place
    solver.projections.clear()
    solver.pin_reactions.clear()
    start = perf_counter()
    solver._project(requested, observe_pins=True)
    seconds = perf_counter() - start
    answers = np.column_stack([np.r_[solver.projections[i], solver.pin_reactions[i]] for i in requested])
    return seconds, answers


def replay_case(solver, case, sample, width):
    """Recover an accepted real contact state using the measured batch width."""
    solver.projections.clear()
    solver.pin_reactions.clear()
    solver.releases.clear()
    solver.response_batch_width = width
    solver.solve_response = solver.factor.solve_in_place
    nodal = case["nodal"]
    observed = np.r_[solver.candidates, solver.pinned]
    movement, reaction, seconds = solver.preview(nodal["fixed_dofs"], nodal["prescribed_displacements_m"], observed)
    stats, field = solver.solve(nodal)
    archived = Path(sample["converged_displacement"])
    exact = np.fromfile(archived, dtype="<f8")
    old_stats = json.loads(archived.with_name(archived.name.replace(".u.bin", ".summary.json")).read_text())
    old_reaction = dict(old_stats["prescribed_reactions_n"])
    actual = dict(stats["prescribed_reactions_n"])
    if actual.keys() != old_reaction.keys() or actual.keys() != reaction.keys():
        raise RuntimeError("the replay did not use the original contact set")
    field_error = float(np.linalg.norm(field - exact) / np.linalg.norm(exact))
    reaction_error = max(abs(actual[dof] - old_reaction[dof]) for dof in actual)
    preview_error = max(abs(actual[dof] - reaction[dof]) for dof in actual)
    if (field_error > 1e-8 or reaction_error > 1e-6 or preview_error > 1e-6
            or np.max(np.abs(movement - field[observed])) > 1e-9 or stats["reaction_balance"] > 1e-7):
        raise RuntimeError("the tuned projection disagrees with the checked contact solution")
    return {"archived_force_n": sample["calibrated_force_n"], "batch_width": width,
            "cold_projection_and_preview_seconds": seconds, "full_recovery_seconds": stats["time_total_s"],
            "cached_contact_columns": stats["cached_contact_columns"], "cached_release_columns": stats["cached_release_columns"],
            "relative_displacement_error": field_error, "maximum_reaction_error_n": reaction_error,
            "maximum_preview_reaction_error_n": preview_error}


def main():
    """@entry Measure equivalent response columns at different batch widths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    report = json.loads(args.reference.read_text())
    samples = report["stages"]
    mesh_path = source_deck(args.outputs_root, report["grid"]) / "lattice-t10.msh"
    if sha256(mesh_path.read_bytes()).hexdigest() != report["mesh_sha256"]:
        raise ValueError("the reference and benchmark must share the same mesh")
    nodes, _, order = read_msh22(mesh_path)
    owner = json.loads((mesh_path.parent / "t10-conditions.json").read_text())
    groups, _ = pad_nodes(nodes, owner, PAD_HALF_WIDTH_MM)
    candidates = 3 * np.concatenate([groups[name] for name in GROUPS]) + 2
    pinned = owner["nodal"]["fixed_dofs"]
    representative = min(samples, key=lambda s: abs(s["calibrated_force_n"] - 22.5))
    case = json.loads(Path(representative["converged_conditions"]).read_text())
    active = np.setdiff1d(case["nodal"]["fixed_dofs"], pinned)
    count = 32
    if order != 2 or len(active) < count:
        raise ValueError("use a T10 contact reference with at least 32 active free contact nodes")
    selected = active[np.linspace(0, len(active) - 1, count, dtype=int)]
    start = perf_counter()
    with assemble_native_csr(mesh_path, case["material"]) as stiffness:
        assembled = perf_counter()
        print(f"Operator: {stiffness.nnz} entries in {assembled - start:.2f} s", flush=True)
        with prepare_contact_constraints(stiffness, pinned, candidates, args.accelerate_library) as solver:
            ready = perf_counter()
            print(f"Contact factor ready in {ready - assembled:.2f} s", flush=True)
            requested = [solver.lookup[dof] for dof in selected]
            # Alternate ordering to reduce the effect of page residency on the comparison.
            choices = [(8, True), (8, False), (16, False), (32, False)]
            reference = None
            rounds = []
            for order in (choices, list(reversed(choices))):
                for width, copy_rhs in order:
                    seconds, values = measure_projections(solver, requested, width, copy_rhs=copy_rhs)
                    if reference is None:
                        reference = values
                    error = float(np.linalg.norm(values - reference) / np.linalg.norm(reference))
                    if error > 1e-8 or not np.isfinite(error) or np.linalg.norm(reference) <= 0.:
                        raise RuntimeError("the projected response columns differ across batch widths")
                    rounds.append({"width": width, "copied_rhs": copy_rhs, "seconds": seconds, "relative_projection_error": error})
                    print(f"{width:2d} RHS, {'copy' if copy_rhs else 'in-place'}: {seconds:.2f} s, error {error:.2e}", flush=True)
            timings = {"8-copy" if copy_rhs else f"{width}-in-place": median(
                r["seconds"] for r in rounds if r["width"] == width and r["copied_rhs"] == copy_rhs
            ) for width, copy_rhs in choices}
            fastest = min((8, 16, 32), key=lambda width: timings[f"{width}-in-place"])
            selected_case = samples[0]
            archived = json.loads(Path(selected_case["converged_conditions"]).read_text())
            if archived["material"] != case["material"]:
                raise ValueError("the replay and benchmark must share the same material")
            checked = replay_case(solver, archived, selected_case, fastest)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "benchmark.json"
    result = {"reference": str(args.reference), "mesh_sha256": report["mesh_sha256"], "columns": count,
              "sampled_force_n": representative["calibrated_force_n"], "sampled_dofs": selected.tolist(),
              "setup_seconds": {"operator": assembled - start, "factor": ready - assembled},
              "rounds": rounds, "median_projection_seconds": timings, "fastest_measured_batch_width": fastest,
              "recovered_contact_check": checked}
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prime and independently replay contact projections on a checked lattice path."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, pad_nodes
from benchmark_lattice_unilateral_contact import FORCE_TOLERANCE_N, GAP_TOLERANCE_M, roller_layout, source_deck
from contact_constraint_solver import prepare_contact_constraints
from mesh_tet import read_msh22
from native_solver import assemble_native_csr


def prepare_cases(stages, coordinate_count):
    material = None
    cases = []
    for stage in stages:
        conditions = json.loads(Path(stage["converged_conditions"]).read_text())
        nodal = conditions["nodal"]
        if len(nodal["load_vector"]) != coordinate_count or any(nodal["load_vector"]):
            raise ValueError("the preview check requires a purely displacement-driven reference")
        if material is not None and material != conditions["material"]:
            raise ValueError("all replay states must share the same elasticity")
        material = conditions["material"]
        cases.append((nodal["fixed_dofs"], nodal["prescribed_displacements_m"]))
    return material, cases


def prime_columns(solver, cases):
    added, released = set(), set()
    for fixed, prescribed in cases:
        held = set(fixed)
        added.update(solver.lookup[dof] for dof in held if dof in solver.lookup)
        released.update(index for dof, index in solver.pinned_lookup.items() if dof not in held)
        released.update(solver.pinned_lookup[dof] for dof, value in prescribed if value and dof in solver.pinned_lookup)
    start = perf_counter()
    indices = sorted(added)
    chunk = 4 * solver.response_batch_width
    for offset in range(0, len(indices), chunk):
        solver._project(indices[offset:offset + chunk], observe_pins=True)
        print(f"Contact responses: {min(offset + chunk, len(indices))}/{len(indices)}", flush=True)
    solver._project_releases(sorted(released))
    return {"contact_columns": len(added), "release_columns": len(released), "projection_seconds": perf_counter() - start}


def contact_observables(movement, reactions, observed, on_head, gaps, travel_mm, scale):
    normal = np.where(on_head, 1., -1.)
    clearance = normal * (normal * gaps - np.where(on_head, travel_mm / 1000., 0.) - movement)
    pressure = -normal * np.array([reactions.get(int(i), 0.) for i in observed])
    return float(pressure[on_head].sum() / scale), float(clearance.min()), float(pressure.min())


def check_changed_travel(solver, cases, stages, observed, on_head, gaps, scale):
    head = set(observed[on_head])
    order = sorted(range(len(stages)), key=lambda i: abs(stages[i]["calibrated_force_n"] - 22.5))
    for i in order:
        fixed, prescribed = cases[i]
        stage = stages[i]
        for increment_mm in (.001, .0005, .00025, .000125, .0000625):
            moved = [(dof, value - increment_mm / 1000. if dof in head else value) for dof, value in prescribed]
            movement, reactions, elapsed = solver.preview(fixed, moved, observed)
            force, gap, pressure = contact_observables(movement, reactions, observed, on_head, gaps,
                                                       stage["head_travel_mm"] + increment_mm, scale)
            if gap >= -GAP_TOLERANCE_M and pressure >= -FORCE_TOLERANCE_N and force > stage["calibrated_force_n"]:
                return {"previous_force_n": stage["calibrated_force_n"], "new_force_n": force,
                        "travel_increment_mm": increment_mm, "minimum_gap_m": gap,
                        "minimum_compression_n": pressure, "preview_seconds": elapsed}
    raise RuntimeError("could not verify any changed travel within its cached contact set")


def replay(solver, cases, stages, observed, on_head, gaps, scale):
    start = perf_counter()
    checks = []
    for (fixed, prescribed), stage in zip(cases, stages, strict=True):
        movement, reactions, spent = solver.preview(fixed, prescribed, observed)
        path = Path(stage["converged_displacement"])
        source_u = np.memmap(path, mode="r", dtype="<f8")
        old = json.loads(path.with_name(path.name.replace(".u.bin", ".summary.json")).read_text())
        reference = dict(old["prescribed_reactions_n"])
        if reactions.keys() != reference.keys():
            raise RuntimeError("replayed reactions do not use the reference contact set")
        u_error = float(np.max(np.abs(movement - source_u[observed])))
        reaction_error = max(abs(reactions[dof] - reference[dof]) for dof in reference)
        head_force, clearance, pressure = contact_observables(movement, reactions, observed, on_head, gaps,
                                                               stage["head_travel_mm"], scale)
        if (u_error > 1e-9 or reaction_error > 1e-6 or abs(head_force - stage["calibrated_force_n"]) > 1e-6
                or clearance < -GAP_TOLERANCE_M or pressure < -FORCE_TOLERANCE_N):
            raise RuntimeError("replayed contact disagrees with the verified reference")
        checks.append({"force_n": head_force, "preview_seconds": spent, "maximum_displacement_error_m": u_error,
                       "maximum_reaction_error_n": reaction_error})
    elapsed = perf_counter() - start
    changed = check_changed_travel(solver, cases, stages, observed, on_head, gaps, scale)
    representative = min(stages, key=lambda s: abs(s["calibrated_force_n"] - 22.5))
    conditions = json.loads(Path(representative["converged_conditions"]).read_text())
    stats, field = solver.solve(conditions["nodal"])
    exact = np.fromfile(representative["converged_displacement"], dtype="<f8")
    error = float(np.linalg.norm(field - exact) / np.linalg.norm(exact))
    if error > 1e-8 or stats["reaction_balance"] > 1e-7 or solver.computed_columns:
        raise RuntimeError("cache replay required fresh response columns or failed field recovery")
    return {"checked_states": checks, "preview_seconds": sum(row["preview_seconds"] for row in checks),
            "wall_seconds_with_archive_checks": elapsed, "full_field_recovery_seconds": stats["time_total_s"],
            "full_field_relative_error": error, "full_field_force_n": representative["calibrated_force_n"],
            "changed_travel_check": changed}


def main():
    """@entry Time cold storage and warm verification in separately launched runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path, required=True)
    parser.add_argument("--projection-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--phase", choices=("prime", "replay"), required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    model = json.loads(Path(reference["reference"]).read_text())
    deck = source_deck(args.outputs_root, reference["grid"])
    mesh = deck / "lattice-t10.msh"
    if sha256(mesh.read_bytes()).hexdigest() != reference["mesh_sha256"]:
        raise ValueError("cache benchmark must use the checked reference mesh")
    nodes, _, _ = read_msh22(mesh)
    owner = json.loads((deck / "t10-conditions.json").read_text())
    groups, _ = pad_nodes(nodes, owner, PAD_HALF_WIDTH_MM)
    dofs, on_head, gaps, *_ = roller_layout(owner, nodes, groups, model["radius_mm_assumed"], model["head_tilt_deg_assumed"])
    material, cases = prepare_cases(reference["stages"], 3 * len(nodes))
    start = perf_counter()
    with assemble_native_csr(mesh, material) as stiffness:
        assembled = perf_counter()
        with prepare_contact_constraints(stiffness, owner["nodal"]["fixed_dofs"], dofs, args.accelerate_library,
                                         response_batch_width=32, projection_cache=args.projection_cache) as solver:
            ready = perf_counter()
            print(f"Prepared elastic factor in {ready - start:.2f} s", flush=True)
            if args.phase == "prime":
                outcome = prime_columns(solver, cases)
            else:
                outcome = replay(solver, cases, reference["stages"], dofs, on_head, gaps,
                                 model["calibration"]["material_compliance_scale"])
            result = {"reference": str(args.reference), "phase": args.phase, "cache_namespace": str(solver.disk_cache.path),
                      "computed_columns": solver.computed_columns, "loaded_columns": solver.loaded_columns,
                      "assembly_seconds": assembled - start, "preparation_seconds": ready - assembled, **outcome}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{args.phase}.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Replay the full BCC support-friction path on a lighter verified mesh."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_lattice_bending_contact import PAD_HALF_WIDTH_MM, pad_nodes
from benchmark_lattice_coulomb_path import native_check, run_path, unloaded_anchor
from benchmark_lattice_support_stick_path import stiffness_in_window
from benchmark_lattice_unilateral_contact import roller_layout, source_deck
from contact_constraint_solver import prepare_contact_constraints
from mesh_tet import read_msh22
from native_solver import assemble_native_csr


def main():
    """@entry Replay the reference travels and compare all measured stiffness windows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="verified full friction history on the fine mesh")
    parser.add_argument("--grid-report", type=Path, required=True, help="verified roller benchmark for the comparison mesh")
    parser.add_argument("--accelerate-library", type=Path, required=True)
    parser.add_argument("--projection-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()

    reference = json.loads(args.reference.read_text())
    grid_report = json.loads(args.grid_report.read_text())
    stick = json.loads(Path(reference["reference"]).read_text())
    refinement = json.loads(Path(stick["reference"]).read_text())
    seating = json.loads(Path(refinement["reference"]).read_text())
    model = json.loads(Path(seating["reference"]).read_text())
    grid = grid_report["grid"]
    calibration = model["calibration"]
    if (grid >= refinement["grid"] or reference["mesh_sha256"] != refinement["mesh_sha256"]
            or grid_report["source_report_sha256"] != model["source_report_sha256"]
            or grid_report["radius_mm_assumed"] != model["radius_mm_assumed"]
            or grid_report["calibration"] != calibration
            or reference["anchor_force_n"] != 0. or calibration["series_compliance_mm_per_n"] != 0.):
        raise ValueError("the two grids must use the same source experiment, calibration and fixture")
    fine = reference["paths"]["mu-0p4-full"]
    history = reference["loading_history_comparison"]
    strokes = [row["head_travel_mm"] for row in fine["stations"]]
    first = json.loads(Path(fine["stations"][0]["converged_conditions"]).read_text())
    material = first["material"]
    angle = reference["head_tilt_deg_assumed"]
    deck = source_deck(args.outputs_root, grid)
    mesh = deck / "lattice-t10.msh"
    digest = sha256(mesh.read_bytes()).hexdigest()
    if digest != grid_report["mesh_sha256"]:
        raise ValueError("the deck must match the verified roller mesh")
    nodes, cells, order = read_msh22(mesh)
    element_count = len(cells)
    del cells
    if order != 2:
        raise ValueError("the mesh comparison uses quadratic tetrahedra")
    body = json.loads((deck / "t10-conditions.json").read_text())
    groups, _ = pad_nodes(nodes, body, PAD_HALF_WIDTH_MM)
    dofs, on_head, gaps, _, _, _, outside = roller_layout(body, nodes, groups, model["radius_mm_assumed"], angle)
    pinned = body["nodal"]["fixed_dofs"]
    lateral = np.asarray([dof for dof in pinned if dof % 3 != 2])
    extra = (dofs[~on_head, None] - 2 + np.arange(2)).ravel()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    anchor = unloaded_anchor(output, nodes, dofs, on_head, gaps, lateral, material)
    start = perf_counter()
    with assemble_native_csr(mesh, material) as stiffness:
        with prepare_contact_constraints(stiffness, pinned, dofs, args.accelerate_library,
                                         response_batch_width=32, projection_cache=args.projection_cache, extra_dofs=extra) as solver:
            prep = perf_counter() - start
            print(f"Round {grid} factor and cache preparation: {prep:.2f} s", flush=True)
            path = run_path(fine["coefficient"], strokes, anchor, output / f"round-{grid}", solver, nodes, dofs,
                            on_head, gaps, lateral, material, calibration["material_compliance_scale"], outside,
                            reuse=args.reuse, recovery_batch_size=fine["recovery_batch_size"])
            counts = {"loaded_columns": solver.loaded_columns, "computed_columns": solver.computed_columns}
    del solver, stiffness
    check = min(path["stations"], key=lambda sample: abs(sample["calibrated_force_n"] - 60.))
    checked = native_check(check, nodes, mesh, output)
    windows = history["force_windows_n"]
    stiffness_by_window = [stiffness_in_window([anchor, *path["stations"]], lo, hi) for lo, hi in windows]
    fines = history["branches"]["mu-0p4-full"]["stiffness_n_per_mm"]
    measured = history["measured_stiffness_n_per_mm"]
    force_difference = [a["calibrated_force_n"] - b["calibrated_force_n"]
                        for a, b in zip(path["stations"], fine["stations"], strict=True)]
    result = {
        "reference": str(args.reference), "grid_report": str(args.grid_report),
        "grid": grid, "reference_grid": refinement["grid"], "mesh_sha256": digest,
        "reference_mesh_sha256": reference["mesh_sha256"], "nodes": len(nodes), "elements": element_count,
        "calibration": calibration, "roller_radius_mm_assumed": model["radius_mm_assumed"],
        "head_tilt_deg_assumed": angle, "force_windows_n": windows, "measured_stiffness_n_per_mm": measured,
        "stiffness_n_per_mm": stiffness_by_window, "reference_stiffness_n_per_mm": fines,
        "relative_error_to_measured": [value / median - 1. for value, median in zip(stiffness_by_window, measured, strict=True)],
        "relative_difference_to_reference": [value / ref - 1. for value, ref in zip(stiffness_by_window, fines, strict=True)],
        "head_force_differences_n_at_common_travels": force_difference,
        "preparation_seconds": prep, "reference_original_path_seconds": fine.get("original_path_seconds", fine["path_seconds"]),
        "path": path, "native_check": checked, **counts,
    }
    report = output / "benchmark.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()

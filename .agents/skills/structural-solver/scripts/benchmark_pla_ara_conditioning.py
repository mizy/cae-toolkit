#!/usr/bin/env python3
"""Resolve numerical microedges in the ARA benchmark and check the first T10 refinements."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import trimesh

from benchmark_pla_flexure import LOAD_N, ThreePointBendGeometry
from benchmark_pla_lattice_nested import refine_nested, strain_energy_by_element
from benchmark_pla_lattice_transfer import mesh_lattice, run_mesh


DIAGNOSTIC_LIMIT = 1e-5


def collapse_certificate(points, source_faces, candidate_faces, collapses, limit):
    """Bound both surface distances by the largest displacement in a piecewise affine map."""
    representatives = np.arange(len(points))
    for action in collapses:
        if action["operator"] != "independent_short_edge_collapse":
            raise ValueError("the source-to-candidate map requires edge collapses")
        representatives[action["collapsed_point_id"]] = action["kept_point_id"]
    while np.any(representatives[representatives] != representatives):
        representatives = representatives[representatives]
    mapped = representatives[source_faces]
    sorted_faces = np.sort(mapped, axis=1)
    retained = np.all(np.diff(sorted_faces, axis=1) != 0, axis=1)
    if not np.array_equal(mapped[retained], candidate_faces):
        raise ValueError("the mapped source faces must cover the complete candidate")
    candidate_edges = {tuple(edge) for edge in np.sort(
        candidate_faces[:, ((0, 1), (1, 2), (2, 0))].reshape(-1, 2), axis=1,
    )}
    candidate_nodes = set(candidate_faces.ravel())
    for face in sorted_faces[~retained]:
        vertices = tuple(np.unique(face))
        if ((len(vertices) == 1 and vertices[0] not in candidate_nodes)
                or (len(vertices) == 2 and vertices not in candidate_edges)):
            raise ValueError("a collapsed source face must map to a surviving edge or vertex")
    bound = float(np.max(np.linalg.norm(points[representatives] - points, axis=1)))
    if bound > limit:
        raise ValueError("cumulative vertex motion exceeds the declared limit")
    return bound


def condition_surface(path, output, limit):
    from mesh_metrics import edge_topology
    from mesh_topology_repair import collapse_independent_short_edges
    from source_projected_validation import exact_self_intersection_report

    source = trimesh.load_mesh(path)
    if not source.is_volume or not exact_self_intersection_report(source.vertices, source.faces)["passed"]:
        raise ValueError("the benchmark requires a closed, intersection-free source surface")
    points = source.vertices
    pinned = (points[:, 2] == points[:, 2].min()) | (points[:, 2] == points[:, 2].max())
    faces = source.faces
    collapses = []
    while True:
        _, faces, _, actions, summary = collapse_independent_short_edges(
            points, faces, pinned_points=pinned, max_edge_length=limit, include_nondegenerate=True,
        )
        if summary["status"] != "completed":
            raise ValueError(f"short-edge operation did not complete: {summary['status']}")
        if not actions:
            break
        collapses.extend(actions)
    bound = collapse_certificate(points, source.faces, faces, collapses, limit)
    candidate = trimesh.Trimesh(vertices=points.copy(), faces=faces, process=False)
    candidate.remove_unreferenced_vertices()
    candidate.export(output)
    readback = trimesh.load_mesh(output, process=True)
    topology, _ = edge_topology(readback.faces)
    intersection = exact_self_intersection_report(readback.vertices, readback.faces)
    if (not readback.is_volume or len(readback.split()) != 1 or readback.euler_number != source.euler_number
            or any(topology[key] for key in ("boundary_edges", "non_manifold_edges", "non_manifold_vertices"))
            or not intersection["passed"] or not np.array_equal(candidate.triangles, readback.triangles)
            or not np.array_equal(source.bounds, readback.bounds)
            or np.any(readback.area_faces <= 0)):
        raise ValueError("conditioned surface did not pass topology, geometry, and readback checks")
    return {
        "source_sha256": sha256(path.read_bytes()).hexdigest(),
        "conditioned_sha256": sha256(output.read_bytes()).hexdigest(),
        "original_faces": len(source.faces), "conditioned_faces": len(readback.faces),
        "original_volume_mm3": float(source.volume), "conditioned_volume_mm3": float(readback.volume),
        "relative_volume_change": float(readback.volume / source.volume - 1.),
        "euler_characteristic": int(readback.euler_number), "edge_topology": topology,
        "exact_intersection_pairs": intersection["intersection_pairs"],
        "edge_limit_mm": limit, "bidirectional_surface_distance_bound_mm": bound,
        "collapse_actions": collapses,
    }


def main():
    """@entry Compare the conditioned ARA model with the measured flexure tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True, help="Cubic/BCC held-out calibration report")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--edge-limit-mm", type=float, default=.001)
    parser.add_argument("--refinement-rounds", type=int, default=1)
    args = parser.parse_args()
    if not np.isfinite(args.edge_limit_mm) or args.edge_limit_mm <= 0.:
        parser.error("edge limit must be finite and positive")
    if args.refinement_rounds < 1:
        parser.error("refinement rounds must be positive")
    repair = Path(__file__).resolve().parents[2] / "mesh-watertight-repair" / "scripts"
    sys.path.insert(0, str(repair))
    source = json.loads((args.benchmark_dir / "benchmark.json").read_text())
    calibration_data = json.loads(args.calibration.read_text())
    case = source["specimens"]["ARA"]
    geometry = ThreePointBendGeometry(**case["test_geometry_mm"])
    modulus = source["coupon_modulus_mpa"]
    if (calibration_data["dataset"] != source["dataset"] or calibration_data["coupon_modulus_mpa"] != modulus):
        raise ValueError("calibration and ARA benchmark must use the same source and elastic model")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    surface = condition_surface(args.benchmark_dir / "ARA" / "fixture.stl", output / "conditioned-fixture.stl",
                                args.edge_limit_mm)
    mesh, quality = mesh_lattice(output / "conditioned-fixture.stl", surface["conditioned_volume_mm3"])
    preparation = perf_counter() - start
    baseline = output / "seed"
    baseline.mkdir(exist_ok=True)
    initial = run_mesh(mesh, geometry, modulus, baseline, 2, 2)
    initial["mesh_quality"] = quality
    book = case["measured"]["samples"]
    fits = np.array([row["fits_by_fraction_of_peak"]["0.15–0.3"]["stiffness"] for row in book])
    report = {
        "dataset": source["dataset"], "scope": "Numerical conditioning of the ARA structural benchmark",
        "source_unconditioned_run": case["simulations"]["t10_initial"],
        "conditioning_and_meshing_seconds": preparation, "surface": surface,
        "coupon_modulus_mpa": modulus, "tests": {"published_n_per_mm": [r["published_stiffness_n_per_mm"] for r in book],
                                                "fit_15_to_30_percent_peak_n_per_mm": fits.tolist()},
        "conditioned_seed": initial, "nested_refinements": [], "cross_geometry_calibration": [],
        "diagnostic_force_and_energy_error_limit": DIAGNOSTIC_LIMIT,
    }
    if initial.get("passed_reaction_check"):
        checked_stage, checked = "seed", initial
        folder, parent = baseline, initial
        for number in range(1, args.refinement_rounds + 1):
            start = perf_counter()
            u = np.fromfile(folder / "t10-result.u.bin", dtype="<f8")
            energy = strain_energy_by_element(mesh, u, modulus)
            previous_stiffness = parent["stiffness_n_per_mm"]
            error = abs(2. * energy.sum() * 1000 * previous_stiffness / LOAD_N**2 - 1.)
            if error >= DIAGNOSTIC_LIMIT:
                report["refinement_stop"] = "The parent energy and applied load work disagree"
                break
            mesh, diagnostic = refine_nested(mesh, energy)
            overhead = perf_counter() - start
            stage = f"round-{number}"
            folder = output / stage
            folder.mkdir(exist_ok=True)
            nested = run_mesh(mesh, geometry, modulus, folder, 2, 2)
            nested.update(diagnostic, stage=stage, input_energy_work_relative_error=error,
                          refinement_seconds=overhead)
            report["nested_refinements"].append(nested)
            stiffness = nested.get("stiffness_n_per_mm")
            if stiffness is None or nested["reaction_balance"] > DIAGNOSTIC_LIMIT:
                report["refinement_stop"] = "The solve exceeded the diagnostic error limit"
                break
            relative_change = stiffness / previous_stiffness - 1.
            if relative_change > DIAGNOSTIC_LIMIT:
                report["refinement_stop"] = "Stiffness increased under nested refinement"
                break
            nested["relative_change_from_parent"] = relative_change
            if nested["passed_reaction_check"]:
                checked_stage, checked = stage, nested
            print(f"{stage}: {stiffness:.3f} N/mm, reaction error {nested['reaction_balance']:.2e}", flush=True)
            parent = nested
        for fit in calibration_data["cross_geometry_calibration"]["15–30% peak"]:
            if fit["calibration_geometry"] == "ARA":
                raise ValueError("ARA must stay outside the calibration")
            e = fit["effective_young_modulus_mpa"]
            estimate = checked["stiffness_n_per_mm"] * e / modulus
            report["cross_geometry_calibration"].append({
                "calibration_geometry": fit["calibration_geometry"], "effective_modulus_mpa": e,
                "last_reaction_checked_stage": checked_stage, "prediction_n_per_mm": estimate,
                "relative_error_to_ara_median": float(estimate / np.median(fits) - 1.),
                "mesh_sensitivity": "Consult the nested runs for discretization error.",
            })
    path = output / "benchmark.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Test two bounded contact joins for the non-manifold ARA compression surface."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from assembly import TET10_GAUSS_DN, tetrahedron_jacobian
from benchmark_lattice_fixture_compliance import score
from benchmark_pla_lattice_compression import solve_native_platen_mesh, solve_platen_mesh
from mesh_tet import elevate_tet_mesh


JOIN_RADII_MM = (.005, .02)
WELD_MM = 1e-12


def compact_surface(points, faces, *, merge_distance=0.):
    """Merge coincident vertices and discard their collapsed triangles."""
    unique, inverse = np.unique(points, axis=0, return_inverse=True)
    parent = np.arange(len(unique))
    if merge_distance:
        for i, j in cKDTree(unique).query_pairs(merge_distance, output_type="ndarray"):
            while parent[i] != i:
                i = parent[i]
            while parent[j] != j:
                j = parent[j]
            parent[max(i, j)] = min(i, j)
        while np.any(parent[parent] != parent):
            parent = parent[parent]
        if np.linalg.norm(unique - unique[parent], axis=1).max() > merge_distance:
            raise ValueError("a weld moved a point farther than the declared distance")
    faces = parent[inverse[faces]]
    xyz = unique[faces]
    area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1)
    indices, mapped = np.unique(faces[area > 0.], return_inverse=True)
    return trimesh.Trimesh(vertices=unique[indices], faces=mapped.reshape(-1, 3), process=False)


def check_tetrahedra(surface):
    from tetgen import TetGen

    start = perf_counter()
    controls = {"nomergefacet": False, "nobisect": False, "epsilon": 1e-12,
                "minratio": 2.8, "steinerleft": 20_000}
    tetrahedra = TetGen(surface.vertices, surface.faces.astype(np.int32))
    try:
        points, cells, _, _ = tetrahedra.tetrahedralize(**controls)
    except (RuntimeError, ValueError) as error:
        return {"controls": controls, "error": str(error), "meshing_seconds": perf_counter() - start}, None
    meshing = perf_counter() - start
    corners = points[cells]
    jacobian = np.linalg.det(corners[:, 1:] - corners[:, :1])
    longest_edges = np.linalg.norm(corners[:, :, None] - corners[:, None, :], axis=-1).max(axis=(1, 2))
    relative_volume = float(jacobian.sum() / (6. * surface.volume) - 1.)
    mesh = elevate_tet_mesh(points / 1000., cells, "mm", "ARA compression")
    minimum = float("inf")
    invalid = 0
    invalid_uncentered = 0
    for start in range(0, len(cells), 1024):
        xyz = mesh.nodes[mesh.elements[start:start + 1024]]
        raw = np.array([np.linalg.det(gradient.T @ xyz) for gradient in TET10_GAUSS_DN])
        invalid_uncentered += int(np.count_nonzero(np.any(~np.isfinite(raw) | (raw <= 0.), axis=0)))
        values = np.array([np.linalg.det(tetrahedron_jacobian(xyz, gradient, 2)) for gradient in TET10_GAUSS_DN])
        minimum = min(minimum, float(values.min()))
        invalid += int(np.count_nonzero(np.any(~np.isfinite(values) | (values <= 0.), axis=0)))
    return {
        "controls": controls, "elements": len(cells), "meshing_seconds": meshing,
        "relative_volume_difference": relative_volume,
        "minimum_t4_jacobian_mm3": float(jacobian.min()),
        "t4_elements_with_scaled_jacobian_below_1e_10": int(np.count_nonzero(jacobian / longest_edges**3 < 1e-10)),
        "minimum_t10_jacobian_m3": minimum, "invalid_t10_elements": invalid,
        "invalid_t10_elements_using_uncentered_map": invalid_uncentered,
        "passed_t10_preflight": bool(invalid == 0 and np.all(jacobian > 0.) and abs(relative_volume) <= 1e-6),
    }, mesh


def sampled_surface_distance(source, target):
    import igl

    barycentric = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [.5, .5, 0.],
                            [.5, 0., .5], [0., .5, .5], [1/3, 1/3, 1/3]])
    witnesses = (barycentric @ source.triangles).reshape(-1, 3)
    squared, _, _ = igl.point_mesh_squared_distance(witnesses, target.vertices, target.faces)
    return float(np.sqrt(np.maximum(squared, 0.)).max())


def cap_areas(surface):
    faces = surface.triangles[..., 2]
    return [float(surface.area_faces[np.all(faces == height, axis=1)].sum()) for height in surface.bounds[:, 2]]


def main():
    """@entry Produce checked surface candidates and report the T10 mesh preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--compression-benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--solver", choices=("prepared", "native"), default="prepared")
    args = parser.parse_args()
    repair = Path(__file__).resolve().parents[2] / "mesh-watertight-repair" / "scripts"
    sys.path.insert(0, str(repair))
    import pyvista as pv
    from material_cleanup import _contact_neighborhood, _union, geometry_gate_arrays
    from mesh_metrics import edge_topology
    from source_material_closure import _edge_directions
    from source_projected_validation import exact_self_intersection_report

    source = trimesh.load_mesh(args.source, process=True)
    baseline = json.loads(args.compression_benchmark.read_text())
    source_hash = sha256(args.source.read_bytes()).hexdigest()
    if (baseline["geometry"]["ARA"]["source_sha256"] != source_hash
            or baseline["geometry"]["ARA"]["axis"] != 2):
        raise ValueError("the source must match the ARA measurement benchmark and platen axis")
    incidence = _edge_directions(source.faces)
    if any(sum(sign for _, sign in terms) != 0 for terms in incidence.values()):
        raise ValueError("the source must be a closed oriented triangle chain before the Boolean")
    start = perf_counter()
    points, faces, _ = _union(source.vertices, source.faces, np.arange(len(source.faces)))
    union = compact_surface(points, faces)
    topology, edges = edge_topology(union.faces)
    intersections = exact_self_intersection_report(union.vertices, union.faces)
    if topology["boundary_edges"] or not intersections["passed"]:
        raise ValueError("the exact self-union left boundaries or self-intersections")
    contact_edges = [edge for edge, adjacent in edges.items() if len(adjacent) > 2]
    if not contact_edges:
        raise ValueError("no edge contacts remain to compare")
    contacts = union.vertices[contact_edges]
    clearance = np.min(np.r_[contacts[..., 2].ravel() - source.bounds[0, 2],
                             source.bounds[1, 2] - contacts[..., 2].ravel()])
    if clearance < max(JOIN_RADII_MM):
        raise ValueError("the contact joins must stay clear of the platen faces")
    report = {
        "source_sha256": source_hash,
        "solver_path": args.solver,
        "compression_benchmark_sha256": sha256(args.compression_benchmark.read_bytes()).hexdigest(),
        "source_signed_triangle_volume_mm3": float(source.volume),
        "source_topology": edge_topology(source.faces)[0],
        "source_exact_intersection_pairs": exact_self_intersection_report(source.vertices, source.faces)["intersection_pairs"],
        "self_union_exact_intersection_pairs": intersections["intersection_pairs"],
        "self_union_topology": topology, "remaining_contact_count": len(contacts),
        "remaining_contact_bounds_mm": [contacts.reshape(-1, 3).min(axis=0).tolist(),
                                         contacts.reshape(-1, 3).max(axis=0).tolist()],
        "self_union_wall_seconds": perf_counter() - start,
        "minimum_contact_to_platen_clearance_mm": float(clearance), "variants": [],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for radius in JOIN_RADII_MM:
        start = perf_counter()
        neighborhood = _contact_neighborhood(union.vertices, union.faces, radius)
        points, faces, _ = _union(union.vertices, union.faces, np.arange(len(union.faces)), neighborhood)
        candidate = compact_surface(points, faces, merge_distance=WELD_MM)
        output = args.output_dir / f"join-{radius:g}mm.vtp"
        vertices = candidate.vertices.copy()
        triangles = candidate.faces.copy()
        pv.PolyData(vertices, np.column_stack((np.full(len(triangles), 3), triangles)).ravel()).save(output)
        readback = pv.read(output)
        if (not np.array_equal(readback.points, vertices)
                or not np.array_equal(readback.faces.reshape(-1, 4)[:, 1:], triangles)):
            raise ValueError("the candidate did not survive full-precision VTP readback")
        gate = geometry_gate_arrays(vertices, triangles)
        caps = cap_areas(candidate)
        if (not gate["passed"] or len(candidate.split()) != 1 or not np.array_equal(candidate.bounds, source.bounds)
                or not np.allclose(caps, cap_areas(source), rtol=1e-10, atol=0.)):
            raise ValueError("the contact candidate must pass geometry checks and preserve platen faces")
        record = {
            "join_radius_mm": radius, "surface": str(output), "surface_sha256": sha256(output.read_bytes()).hexdigest(),
            "surface_wall_seconds": perf_counter() - start, "geometry": gate,
            "platen_areas_mm2": caps, "relative_signed_volume_change": float(candidate.volume / source.volume - 1.),
            "euler_characteristic": int(candidate.euler_number),
            "maximum_sampled_source_to_candidate_mm": sampled_surface_distance(source, candidate),
            "maximum_sampled_candidate_to_source_mm": sampled_surface_distance(candidate, source),
        }
        record["volume_mesh"], mesh = check_tetrahedra(candidate)
        if record["volume_mesh"].get("passed_t10_preflight"):
            try:
                solve = solve_native_platen_mesh if args.solver == "native" else solve_platen_mesh
                record["compression"] = solve(mesh, 2, baseline["coupon_modulus_mpa"])
            except (RuntimeError, ValueError) as error:
                record["compression"] = {"error": str(error)}
            else:
                stiffness = record["compression"]["conditions"]["sliding"]["stiffness_n_per_mm"]
                measured = [row["fits"]["400–600 N"]["stiffness"] for row in baseline["observations"]["ARA"]["samples"]]
                record["coupon_prediction_at_400_to_600_n"] = score({
                    "material_compliance_scale": 1., "common_series_compliance_mm_per_n": 0.,
                }, np.asarray(measured), stiffness)
                record["independent_fixture_predictions_at_400_to_600_n"] = {
                    row["calibration_geometry"]: score(row["fit"], np.asarray(measured), stiffness)
                    for row in baseline["fixed_fixture_cross_geometry"]
                }
        report["variants"].append(record)
        print(radius, record["volume_mesh"], record.get("compression"), flush=True)
    path = args.output_dir / "geometry-benchmark.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()

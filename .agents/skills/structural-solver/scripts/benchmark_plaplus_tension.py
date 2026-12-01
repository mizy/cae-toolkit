#!/usr/bin/env python3
"""Transfer an elastic PLA+ material from a dog-bone to perforated coupons."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import gmsh
import numpy as np
import pyvista as pv

from assembly import Material
from benchmark_print import measure_native, reference_solution
from boundary import build_load_vector, face_nodes
from mesh_tet import write_msh22
from postprocess import to_vtk_grid
from solve import NATIVE_BIN
from step_volume import mesh_step


SOURCE = "https://doi.org/10.3390/polym18020243"
# Boztepe and Haskul, Figures 1 and 6, Section 2.4, and Table 3.
THICKNESS_MM = 3.0
LENGTH_MM = 122.0
HALF_GRIP_WIDTH_MM = 17.0
GRIP_LENGTH_MM = 30.0
GAUGE_MM = 42.0
NET_AREA_MM2 = 30.0
LOAD_N = 150.0
MATERIAL = Material("PLA+", 3061.7e6, 0.35)
PUBLISHED_MPA = {"dog-bone": 3061.7, "circular-hole": 3168.6, "u-notch": 5296.0}
GROSS_AREA_MM2 = {"dog-bone": 30.0, "circular-hole": 60.0, "u-notch": 102.0}
MESH_SIZES_MM = (2.6, 2.0, 1.4)


def upper_profile(shape):
    """Return each upper segment as end point and optional arc midpoint."""
    end = LENGTH_MM / 2
    if shape == "u-notch":
        return [((-4, 17), None), ((-4, 9), None), ((4, 9), (0, 5)),
                ((4, 17), None), ((end, 17), None)]
    half_width, radius = (5, 10) if shape == "dog-bone" else (10, 5)
    shoulder = end - GRIP_LENGTH_MM
    neck = shoulder - radius
    arc_offset = radius / np.sqrt(2)
    return [((-shoulder, 17), None), ((-shoulder, 15), None),
            ((-neck, half_width), (-neck - arc_offset, 15 - arc_offset)),
            ((neck, half_width), None),
            ((shoulder, 15), (neck + arc_offset, 15 - arc_offset)),
            ((shoulder, 17), None), ((end, 17), None)]


def write_coupon_step(shape, path):
    """Reconstruct the dimensioned planar profile and extrude its thickness."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add(shape)
        occ = gmsh.model.occ
        start = (-LENGTH_MM / 2, HALF_GRIP_WIDTH_MM)
        top = [(start, None), *upper_profile(shape)]
        lower = [((x, -y), None if midpoint is None else (midpoint[0], -midpoint[1]))
                 for (x, y), midpoint in top]

        curves = []
        for side in (top, lower):
            tags = [occ.addPoint(x, y, 0) for (x, y), _ in side]
            edges = []
            for a, b, (_, midpoint) in zip(tags[:-1], tags[1:], side[1:], strict=True):
                if midpoint is None:
                    edges.append(occ.addLine(a, b))
                else:
                    middle = occ.addPoint(*midpoint, 0)
                    edges.append(occ.addCircleArc(a, middle, b, center=False))
            curves.append((tags[0], tags[-1], edges))
        left_top, right_top, top_edges = curves[0]
        left_bottom, right_bottom, bottom_edges = curves[1]
        right = occ.addLine(right_top, right_bottom)
        left = occ.addLine(left_bottom, left_top)
        wires = [occ.addCurveLoop([*top_edges, right, *(-edge for edge in reversed(bottom_edges)), left])]
        if shape == "circular-hole":
            wires.append(occ.addCurveLoop([occ.addCircle(0, 0, 0, 5)]))
        profile = occ.addPlaneSurface(wires)
        occ.extrude([(2, profile)], 0, 0, THICKNESS_MM)
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def grip_face(catalog, end_mm):
    matches = [face["id"] for face in catalog if face["type"] == "Plane"
               and np.isclose(face["center"][0], end_mm)
               and np.isclose(face["area"], 2 * HALF_GRIP_WIDTH_MM * THICKNESS_MM)]
    if len(matches) != 1:
        raise ValueError(f"expected one grip end at {end_mm:g} mm")
    return matches[0]


def gauge_extensions(mesh, displacement):
    """Sample the two video gauge points and vary their transverse placement."""
    transverse_mm = (0, -3, 3)
    points = np.array([(x, y, THICKNESS_MM - 1e-4)
                       for y in transverse_mm for x in (-GAUGE_MM / 2, GAUGE_MM / 2)]) / 1000
    grid = to_vtk_grid(mesh.nodes, mesh.elements, mesh.order)
    grid.point_data["u_x_m"] = displacement[::3]
    sampled = pv.PolyData(points).sample(grid)
    if not np.all(sampled["vtkValidPointMask"]):
        raise ValueError("a gauge point could not be sampled on the coupon")
    extension = 1000 * np.diff(sampled["u_x_m"].reshape(-1, 2), axis=1).ravel()
    if not np.isfinite(extension).all() or np.any(extension <= 0):
        raise ValueError("gauge extension must be finite and tensile")
    return extension


def run_grid(shape, step_path, directory, mesh_size, repetitions, check_reference):
    directory.mkdir(exist_ok=True, parents=True)
    start = perf_counter()
    mesh, cad_faces, step = mesh_step(step_path, "mm", mesh_size, 2)
    mesh_seconds = perf_counter() - start
    fixed_face = grip_face(step["faces"], -LENGTH_MM / 2)
    loaded_face = grip_face(step["faces"], LENGTH_MM / 2)
    fixed = (3 * face_nodes(mesh.nodes, fixed_face, cad_faces)[:, None] + np.arange(3)).ravel()
    loaded = face_nodes(mesh.nodes, loaded_face, cad_faces)
    rhs, loads = build_load_vector(mesh.nodes, 3 * len(mesh.nodes), [f"{loaded_face}: fx={LOAD_N:g}"],
                                   cad_faces=cad_faces)
    mesh_path = directory / "coupon.msh"
    write_msh22(mesh.nodes, mesh.elements, mesh.order, mesh_path)
    conditions = {"material": {"E": MATERIAL.E, "nu": MATERIAL.nu}, "nodal": {
        "fixed_dofs": fixed.tolist(), "load_vector": rhs.tolist(), "load_nodes": loaded.tolist(),
    }}
    native, displacement = measure_native("cpu", NATIVE_BIN, "cpu", mesh_path, directory, conditions, repetitions)
    if displacement is None:
        raise RuntimeError(native["error"])
    extension = gauge_extensions(mesh, displacement)
    result = {"mesh_size_mm": mesh_size, "nodes": len(mesh.nodes), "elements": len(mesh.elements),
              "mesh_seconds": mesh_seconds, "minimum_scaled_jacobian": step["min_scaled_jacobian"],
              "fixed_face": fixed_face, "loads": loads, "native": native,
              "gauge_extension_mm": float(extension[0]), "gauge_extension_at_y_minus_plus_3mm": extension[1:].tolist(),
              "gauge_stiffness_n_per_mm": float(LOAD_N / extension[0]),
              "apparent_modulus_net_area_mpa": float(LOAD_N * GAUGE_MM / (NET_AREA_MM2 * extension[0])),
              "apparent_modulus_gross_area_mpa": float(LOAD_N * GAUGE_MM / (GROSS_AREA_MM2[shape] * extension[0]))}
    if check_reference:
        start = perf_counter()
        reference = reference_solution(mesh, MATERIAL, rhs, fixed)
        reference_seconds = perf_counter() - start
        reference_delta = gauge_extensions(mesh, reference)[0]
        result["reference"] = {"solver": "scikit-fem P2, fifth-order quadrature", "seconds": reference_seconds,
                               "gauge_extension_mm": float(reference_delta),
                               "relative_gauge_difference": float(abs(extension[0] / reference_delta - 1))}
    return result


def main():
    """@entry Benchmark the three published PLA+ tension geometries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if not NATIVE_BIN.is_file():
        parser.error("build native/ in release mode first")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    comparisons = {}
    for shape, published in PUBLISHED_MPA.items():
        path = output / f"{shape}.step"
        write_coupon_step(shape, path)
        grids = [run_grid(shape, path, output / shape / f"{size:g}mm", size, args.repetitions,
                          check_reference=index == len(MESH_SIZES_MM) - 1)
                 for index, size in enumerate(MESH_SIZES_MM)]
        fine = grids[-1]
        net_error = fine["apparent_modulus_net_area_mpa"] / published - 1
        gross_error = fine["apparent_modulus_gross_area_mpa"] / published - 1
        published_delta = LOAD_N * GAUGE_MM / (NET_AREA_MM2 * published)
        mesh_change = abs(grids[-2]["gauge_extension_mm"] / fine["gauge_extension_mm"] - 1)
        checked = (mesh_change < 0.01 and fine["reference"]["relative_gauge_difference"] < 0.001
                   and max(grid["native"]["reaction_balance"] for grid in grids) < 1e-7)
        comparisons[shape] = {
            "role": "material input" if shape == "dog-bone" else "geometry holdout",
            "published_figure_6_modulus_mpa": published,
            "published_fit_implied_extension_mm_using_net_area": published_delta,
            "fine_relative_extension_difference_using_net_area": fine["gauge_extension_mm"] / published_delta - 1,
            "fine_relative_modulus_difference_using_net_area": net_error,
            "fine_relative_modulus_difference_using_gross_area": gross_error,
            "fine_mesh_gauge_change": mesh_change, "numerical_checks_passed": checked, "grids": grids,
        }
        print(f"{shape}: net-area modulus {fine['apparent_modulus_net_area_mpa']:.1f} MPa, "
              f"difference {net_error:+.1%}, mesh change {mesh_change:.3%}", flush=True)
    report = {
        "source": SOURCE, "source_values": "Figure 6 fitted slopes, not replicate-level raw measurements",
        "platform": platform.platform(), "gmsh_version": gmsh.__version__,
        "material": {"calibration": "dog-bone only", "young_modulus_mpa": MATERIAL.E / 1e6,
                     "poisson_ratio": MATERIAL.nu},
        "measurement_model": {"load_n": LOAD_N, "boundary": "fixed negative-X end, axial traction on positive-X end",
                              "gauge_mm": GAUGE_MM, "gauge_position": "centered on front face; assumed placement",
                              "net_area_mm2": NET_AREA_MM2, "gross_area_mm2": GROSS_AREA_MM2,
                              "area_convention": "net area assumed from the drawing; gross area reported as sensitivity",
                              "thickness_mm": THICKNESS_MM, "profile": "nominal symmetric reconstruction from Figure 1"},
        "numerical_tolerances": {"mesh_gauge_change": 0.01, "reference_gauge_difference": 0.001,
                                 "reaction_balance": 1e-7},
        "comparisons": comparisons,
    }
    report_path = output / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report_path)
    return int(not all(case["numerical_checks_passed"] for case in comparisons.values()))


if __name__ == "__main__":
    raise SystemExit(main())

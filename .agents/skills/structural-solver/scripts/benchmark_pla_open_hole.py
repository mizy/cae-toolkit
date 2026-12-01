#!/usr/bin/env python3
"""Replay the elastic part of the published 6 mm drilled-hole PLA tests."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from zipfile import ZipFile

import gmsh
import numpy as np

from assembly import assemble
from boundary import face_nodes
from native_solver import NATIVE_BIN, NATIVE_CHOLESKY, solve_native_csr
from orthotropic import OrthotropicMaterial
from step_volume import mesh_step


EXPERIMENT = "https://doi.org/10.3390/ma16062293"
REPLAY = "https://doi.org/10.3390/polym18182301"
SUPPLEMENT = "https://www.mdpi.com/article/10.3390/polym18182301/s1"
LENGTH_MM, WIDTH_MM, THICKNESS_MM, DIAMETER_MM = 100.0, 24.0, 2.0, 6.0
AREA_MM2 = WIDTH_MM * THICKNESS_MM
PRESCRIBED_MM = 0.1
SMALL_STRAIN_INTERVAL = (0.0025, 0.0055)
# Replay Section 2.6 and Table 7. The out-of-plane constants below decouple
# thickness contraction so the T10 solid can be checked against plane stress.
PROPERTIES = {"Schmeier": (2330.0, 2140.0, 1040.0, 0.375), "Li": (2669.0, 2583.0, 919.0, 0.43)}
PLANE_REFERENCE_MPA = {"Schmeier": {"free": 2247.24034093804, "restrained": 2267.23346406416},
                       "Li": {"free": 2570.506203463728, "restrained": 2598.9368684472365}}
MESH_SIZES_MM = (3.0, 2.0, 1.4)


def write_step(path):
    """Model the 100 mm section between grips from the published replay."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add("drilled_pla_coupon")
        occ = gmsh.model.occ
        plate = occ.addBox(-LENGTH_MM / 2, -WIDTH_MM / 2, 0, LENGTH_MM, WIDTH_MM, THICKNESS_MM)
        hole = occ.addCylinder(0, 0, -1, 0, 0, THICKNESS_MM + 2, DIAMETER_MM / 2)
        occ.cut([(3, plate)], [(3, hole)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def load_curves(supplement):
    """Read the two published digitizations and check their fitted slopes."""
    def records(name):
        return list(csv.DictReader(io.StringIO(archive.read(name).decode("utf-8-sig"))))

    with ZipFile(supplement) as archive:
        slopes = {row["replicate"]: float(row["slope_MPa"])
                  for row in records("schmeier_elastic_slopes.csv")}
        points = {name: [] for name in slopes}
        for row in records("schmeier_fig13b_digitized.csv"):
            points[row["replicate"]].append((float(row["strain"]), float(row["stress_MPa"])))
    result = {}
    for name, rows in points.items():
        strain, stress = np.asarray(rows).T
        slope, intercept = np.polyfit(strain, stress, 1)
        lo, hi = SMALL_STRAIN_INTERVAL
        if (not np.isclose(slope, slopes[name], rtol=1e-9) or not np.all(np.diff(strain) > 0)
                or not strain[0] <= lo < hi <= strain[-1]):
            raise ValueError(f"digitized curve {name} disagrees with the published fit or comparison range")
        extension, force = strain * LENGTH_MM, stress * AREA_MM2
        increment = np.diff(np.interp([lo, hi], strain, force))[0]
        result[name] = {"extension_mm": extension.tolist(), "force_n": force.tolist(),
                        "fitted_stiffness_n_per_mm": slope * AREA_MM2 / LENGTH_MM,
                        "fitted_intercept_n": intercept * AREA_MM2,
                        "measured_force_increment_n": increment}
    return result


def grip_nodes(mesh, faces, catalog, x_mm):
    selectors = [face["id"] for face in catalog if face["type"] == "Plane"
                 and np.isclose(face["center"][0], x_mm) and np.isclose(face["area"], AREA_MM2)]
    if len(selectors) != 1:
        raise ValueError(f"expected one grip face at x={x_mm:g} mm")
    return face_nodes(mesh.nodes, selectors[0], faces)


def elastic_material(properties):
    e1, e2, g12, nu12 = properties
    return OrthotropicMaterial.from_properties({"young_moduli_mpa": [e1, e2, 1000.0],
                                                "shear_moduli_mpa": {"12": g12, "13": 500.0, "23": 500.0},
                                                "poisson_ratios": {"12": nu12, "13": 0.0, "23": 0.0}})


def solve_grips(stiffness, left, right, z_anchors, grip, repetitions):
    """Apply the same axial displacement to all nodes on the moving grip."""
    constrained = np.zeros(stiffness.shape[0], dtype=bool)
    constrained[np.r_[3 * left, 3 * right, 3 * z_anchors + 2]] = True
    y_anchors = np.r_[left, right] if grip == "restrained" else z_anchors[:1]
    constrained[3 * y_anchors + 1] = True
    free = ~constrained
    prescribed = np.zeros_like(constrained, dtype=float)
    prescribed[3 * right] = PRESCRIBED_MM / 1000

    start = perf_counter()
    # Partition K u = f into free and prescribed DOFs. No load is applied to
    # the free DOFs. The right-end force is recovered from the original K.
    reduced_rhs = -(stiffness @ prescribed)[free]
    reduced = stiffness[free][:, free].tocsr()
    constraint_seconds = perf_counter() - start
    times = []
    for _ in range(repetitions):
        start = perf_counter()
        solved, algorithm = solve_native_csr(reduced, reduced_rhs)
        times.append(perf_counter() - start)
    displacement = prescribed.copy()
    displacement[free] = solved
    forces = stiffness @ displacement
    force = float(forces[3 * right].sum())
    if not np.isfinite(force) or force <= 0 or algorithm not in NATIVE_CHOLESKY:
        raise RuntimeError("displacement control requires a positive reaction and a Cholesky solution")
    return {"apparent_modulus_mpa": force / AREA_MM2 / (PRESCRIBED_MM / LENGTH_MM),
            "stiffness_n_per_mm": force / PRESCRIBED_MM, "reaction_n": force,
            "free_equation_relative_residual": float(np.linalg.norm(forces[free]) / force),
            "force_balance_relative_error": abs(float(forces[3 * left].sum()) / force + 1),
            "algorithm": algorithm, "constraint_seconds": constraint_seconds,
            "native_wall_samples_s": times, "native_wall_median_s": median(times)}


def run_grid(path, size, repetitions):
    start = perf_counter()
    mesh, faces, step = mesh_step(path, "mm", size, 2)
    mesh_seconds = perf_counter() - start
    left = grip_nodes(mesh, faces, step["faces"], -LENGTH_MM / 2)
    right = grip_nodes(mesh, faces, step["faces"], LENGTH_MM / 2)
    z_anchors = left[[np.argmin(mesh.nodes[left, 1]), np.argmax(mesh.nodes[left, 1])]]
    cases = {}
    for source, properties in PROPERTIES.items():
        material = elastic_material(properties)
        start = perf_counter()
        stiffness, _ = assemble(mesh.nodes, mesh.elements, material.stiffness_pa, mesh.order)
        assembly_seconds = perf_counter() - start
        cases[source] = {"assembly_seconds": assembly_seconds, **{
            grip: solve_grips(stiffness, left, right, z_anchors, grip, repetitions)
            for grip in ("free", "restrained")}}
    return {"mesh_size_mm": size, "mesh_seconds": mesh_seconds, "dofs": 3 * len(mesh.nodes),
            "elements": len(mesh.elements), "min_scaled_jacobian": step["min_scaled_jacobian"], "cases": cases}


def compare(grids, curves):
    fine_cases = grids[-1]["cases"]
    comparisons = {}
    for material, reference in PLANE_REFERENCE_MPA.items():
        comparisons[material] = {}
        for grip, expected in reference.items():
            fine = fine_cases[material][grip]
            stiffness = fine["stiffness_n_per_mm"]
            modulus = fine["apparent_modulus_mpa"]
            mesh_change = abs(grids[-2]["cases"][material][grip]["apparent_modulus_mpa"] / modulus - 1)
            relative_plane_difference = modulus / expected - 1
            model_increment = stiffness * LENGTH_MM * (SMALL_STRAIN_INTERVAL[1] - SMALL_STRAIN_INTERVAL[0])
            errors = {}
            for name, curve in curves.items():
                force = np.asarray(curve["force_n"])
                errors[name] = {
                    "relative_slope_difference": stiffness / curve["fitted_stiffness_n_per_mm"] - 1,
                    "pointwise_force_mape": float(np.mean(np.abs(stiffness * np.asarray(curve["extension_mm"]) / force - 1))),
                    "relative_force_increment_difference": model_increment / curve["measured_force_increment_n"] - 1,
                }
            comparisons[material][grip] = {"plane_reference_mpa": expected, "relative_plane_difference": relative_plane_difference,
                                           "fine_mesh_relative_change": mesh_change, "model_force_increment_n": model_increment,
                                           "experimental_errors": errors,
                                           "numerical_checks_passed": mesh_change < 0.005 and abs(relative_plane_difference) < 0.005
                                           and fine["free_equation_relative_residual"] < 1e-8
                                           and fine["force_balance_relative_error"] < 1e-8}
    return comparisons


def main():
    """@entry Compare displacement-controlled T10 response with the published hole tests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", type=Path, required=True, help="Baysal and Uslugil supplementary archive")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1 or not NATIVE_BIN.is_file():
        parser.error("build native/ in release mode and provide a positive repetition count")
    curves = load_curves(args.supplement)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    step_path = output / "drilled-pla-coupon.step"
    write_step(step_path)
    grids = [run_grid(step_path, size, args.repetitions) for size in MESH_SIZES_MM]
    comparisons = compare(grids, curves)
    record = {"experiment": EXPERIMENT, "published_replay": REPLAY, "supplement": SUPPLEMENT,
              "supplement_sha256": hashlib.sha256(args.supplement.read_bytes()).hexdigest(),
              "platform": platform.platform(), "gmsh_version": gmsh.__version__,
              "geometry_mm": {"grip_gap": LENGTH_MM, "width": WIDTH_MM, "thickness": THICKNESS_MM, "hole": DIAMETER_MM},
              "measurement": "Figure 13b digitizations interpreted as gross stress and average strain over the 100 mm grip gap",
              "prescribed_displacement_mm": PRESCRIBED_MM,
              "force_increment_extension_interval_mm": [strain * LENGTH_MM for strain in SMALL_STRAIN_INTERVAL],
              "material_basis": "Schmeier properties from unperforated coupons; Li properties from an independent print study",
              "in_plane_properties_mpa": PROPERTIES, "out_of_plane": "decoupled for the comparison to plane stress",
              "curves": curves, "grids": grids, "comparisons": comparisons}
    report = output / "benchmark.json"
    report.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(report)
    return int(not all(case["numerical_checks_passed"] for group in comparisons.values() for case in group.values()))


if __name__ == "__main__":
    raise SystemExit(main())

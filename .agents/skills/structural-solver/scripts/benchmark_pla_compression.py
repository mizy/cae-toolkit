#!/usr/bin/env python3
"""Check elastic compression predictions against published PLA+ crosshead data."""
from __future__ import annotations

import argparse
import hashlib
import json
from math import pi
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import gmsh
import numpy as np
import trimesh

from export_web_case import assemble_load_cases, resolve_material
from step_volume import mesh_step
from stl_volume import mesh_stl


DATASET = "https://doi.org/10.17632/v7p6y654ft.4"
ARTICLE = "https://doi.org/10.1016/j.dib.2026.113173"
FIT_BOUNDS_N = (1000, 2500)
LENGTH_MM = 80.0
OUTER_RADIUS_MM = 15.0
INNER_RADIUS_MM = 13.0
POISSON_RATIO = 0.35
DISPLACEMENT_MM = 0.2


def experiment_replicate(curve, force_bounds=FIT_BOUNDS_N):
    """Fit the loading branch after seating with a free crosshead offset."""
    travel = np.asarray(curve["crosshead_mm"])
    force = np.asarray(curve["force_n"])
    low, high = force_bounds
    crossed = np.flatnonzero(force > high)
    if not len(crossed):
        raise ValueError(f"curve {curve['id']} does not span the force window")
    right = crossed[0]
    selected = force[:right] >= low
    sampled_force, sampled_travel = force[:right][selected], travel[:right][selected]
    if len(sampled_force) < 4 or np.any(np.diff(sampled_force) <= 0):
        raise ValueError(f"curve {curve['id']} has insufficient rising samples in the force window")
    compliance, intercept = np.polyfit(sampled_force, sampled_travel, 1)
    estimated = compliance * sampled_force + intercept
    if compliance <= 0:
        raise ValueError(f"curve {curve['id']} has a nonpositive fitted compliance")
    return {"id": curve["id"], "samples": len(sampled_force), "stiffness_n_per_mm": float(1 / compliance),
            "compliance_mm_per_n": float(compliance), "crosshead_intercept_mm": float(intercept),
            "r_squared": float(1 - np.sum((estimated - sampled_travel)**2) / np.sum((sampled_travel - sampled_travel.mean())**2))}


def straight_tube(source, output):
    """Use the documented rigid fixture, keeping the tube wall as the deforming solid."""
    surface = trimesh.load_mesh(source, process=True)
    components = sorted(surface.split(only_watertight=False), key=lambda item: item.volume)
    nominal_volume = pi * (OUTER_RADIUS_MM**2 - INNER_RADIUS_MM**2) * LENGTH_MM
    if len(components) != 2 or not all(item.is_volume for item in components):
        raise ValueError("STWC STL must contain the separate base and solid tube")
    base, tube = components
    if (not np.allclose(base.extents, [50, 2, 50]) or not np.isclose(tube.extents[1], LENGTH_MM)
            or not np.allclose(tube.extents[[0, 2]], 30, atol=0.025)
            or abs(tube.volume / nominal_volume - 1) > 0.005):
        raise ValueError("STWC STL does not match the nominal STEP tube geometry")
    tube.export(output / "STWC-tube.stl")
    path = output / "STWC-tube.step"
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add("STWC_tube")
        occ = gmsh.model.occ
        outside = occ.addCylinder(25, 2, 25, 0, LENGTH_MM, 0, OUTER_RADIUS_MM)
        inside = occ.addCylinder(25, 2, 25, 0, LENGTH_MM, 0, INNER_RADIUS_MM)
        occ.cut([(3, outside)], [(3, inside)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path, {"stl_tube_volume_mm3": float(tube.volume), "nominal_tube_volume_mm3": nominal_volume,
                  "relative_volume_difference": float(tube.volume / nominal_volume - 1)}


def run_grid(path, size, axial_modulus, repetitions):
    start = perf_counter()
    if path.suffix.lower() == ".step":
        mesh, faces, info = mesh_step(path, "mm", size, 2)
        selectors = {round(face["center"][1]): face["id"] for face in info["faces"] if face["type"] == "Plane"}
        fixed, loaded = selectors[2], selectors[82]
    else:
        mesh = mesh_stl(path, "mm", size)
        faces, fixed, loaded = None, "y_min", "y_max"
    mesh_seconds = perf_counter() - start
    material = resolve_material({"young_modulus_mpa": axial_modulus, "poisson_ratio": POISSON_RATIO})
    amounts = (0.0, 0.1, DISPLACEMENT_MM)
    cases = [{"name": f"{amount:g} mm", "displacements": {loaded: {"y": -amount}}} for amount in amounts]
    walls = []
    for _ in range(repetitions):
        start = perf_counter()
        result = assemble_load_cases("step" if faces is not None else "stl", "mm", size, mesh.order,
                                     material, [fixed], [], cases, mesh=mesh, cad_faces=faces)
        walls.append(perf_counter() - start)
    forces = [-case["displacement_reactions"][0]["reaction_n"]["y"] for case in result["cases"]]
    if forces[0] != 0 or forces[-1] <= 0 or not np.isclose(2 * forces[1], forces[2], rtol=1e-9):
        raise RuntimeError("displacement sweep did not recover a linear compressive reaction")
    return {"mesh_size_mm": size, "nodes": len(mesh.nodes), "elements": len(mesh.elements),
            "mesh_seconds": mesh_seconds, "solve_wall_samples_s": walls, "solve_wall_median_s": median(walls),
            "solver": result["metadata"]["reference_solver"], "axis": "y",
            "stiffness_n_per_mm": forces[-1] / DISPLACEMENT_MM,
            "maximum_residual": max(case["relativeResidual"] for case in result["cases"]),
            "maximum_force_balance_error": max(case["integrated_loads"]["reference_force_balance"] for case in result["cases"])}


def compare(experiments, grids, material):
    reference, holdout = "STWC", "N-SCMC"
    elastic = {shape: group[-1]["stiffness_n_per_mm"] for shape, group in grids.items()}
    travel_compliance = {shape: median(row["compliance_mm_per_n"] for row in replicates)
                         for shape, replicates in experiments.items()}
    apparent_stiffness = {shape: 1 / value for shape, value in travel_compliance.items()}
    scale = apparent_stiffness[reference] / elastic[reference]
    extra_fixture_compliance = travel_compliance[reference] - 1 / elastic[reference]
    transferred = elastic[holdout] * scale
    return {"experimental_median_stiffness_n_per_mm": apparent_stiffness,
            "unfitted_model_relative_errors": {shape: elastic[shape] / value - 1 for shape, value in apparent_stiffness.items()},
            "compression_effective_modulus_from_straight_tube_mpa": material * scale,
            "holdout_stiffness_after_straight_tube_calibration_n_per_mm": transferred,
            "holdout_relative_error_after_straight_tube_calibration": transferred / apparent_stiffness[holdout] - 1,
            "series_compliance_needed_at_straight_tube_mm_per_n": extra_fixture_compliance,
            "positive_extra_compliance_can_match_straight_tube": extra_fixture_compliance >= 0,
            "mesh_relative_stiffness_change": {shape: abs(group[-2]["stiffness_n_per_mm"] / elastic[shape] - 1)
                                               for shape, group in grids.items()}}


def main():
    """@entry Run the raw-data straight-tube and corrugated-tube benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True, help="output of prepare_pla_compression_data.py")
    parser.add_argument("--source-dir", type=Path, required=True, help="directory containing the two published STL files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")
    source = json.loads(args.experiment.read_text())
    if source["source"] != DATASET:
        raise ValueError("expected the version 4 Saber et al. dataset")
    experiments = {shape: [experiment_replicate(row) for row in group]
                   for shape, group in source["compression"].items()}
    axial_modulus = float(np.mean([row["young_modulus_mpa"] for name, row in source["material"]["replicates"].items()
                                 if name.startswith("V-")]))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    straight_source = args.source_dir / "STWC.STL"
    multi_source = args.source_dir / "N-SCMC.STL"
    straight, geometry_audit = straight_tube(straight_source, output)
    grids = {}
    for shape, path, sizes in (("STWC", straight, (4.0, 2.0)), ("N-SCMC", multi_source, (9.0, 3.0))):
        grids[shape] = []
        for size in sizes:
            entry = run_grid(path, size, axial_modulus, args.repetitions)
            grids[shape].append(entry)
            print(f"{shape} {size:g} mm: {entry['stiffness_n_per_mm']:.1f} N/mm, "
                  f"solve {entry['solve_wall_median_s']:.2f} s", flush=True)
    source_stl = run_grid(output / "STWC-tube.stl", 4.0, axial_modulus, args.repetitions)
    summary = compare(experiments, grids, axial_modulus)
    geometry_audit["facet_preserving_straight_tube"] = source_stl
    geometry_audit["nominal_uniaxial_ea_over_l_n_per_mm"] = axial_modulus * geometry_audit["nominal_tube_volume_mm3"] / LENGTH_MM**2
    record = {"dataset": DATASET, "article": ARTICLE, "platform": platform.platform(), "gmsh_version": gmsh.__version__,
              "source_stl_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (straight_source, multi_source)},
              "measurement": "Raw crosshead displacement, fitted with an intercept on the first rising force branch",
              "force_window_n": FIT_BOUNDS_N, "material": {"young_modulus_mpa": axial_modulus, "poisson_ratio_assumed": POISSON_RATIO,
                                                              "basis": "Mean apparent tensile modulus of vertical specimens"},
              "model": "Axial end displacement and fixed base, nominal STEP STWC with a rigid fixture, original STL N-SCMC",
              "replicates": experiments, "grids": grids, "geometry_audit": geometry_audit, "comparison": summary}
    (output / "benchmark.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return int(any(value > 0.01 for value in summary["mesh_relative_stiffness_change"].values())
               or any(grid["maximum_force_balance_error"] > 1e-8 for group in grids.values() for grid in group))


if __name__ == "__main__":
    raise SystemExit(main())

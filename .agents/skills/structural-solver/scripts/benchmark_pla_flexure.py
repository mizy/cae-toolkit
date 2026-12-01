#!/usr/bin/env python3
"""Compare native T10 stiffness with published FDM PLA three-point bend tests."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import platform
from pathlib import Path
from time import perf_counter

import gmsh
import numpy as np

from benchmark_print import measure_native
from mesh_tet import read_msh22
from solve import NATIVE_BIN


SOURCE = "https://doi.org/10.3390/ma13010015"
# Pastor-Artigues et al., Figure 3 and Section 2.2.3, nominal millimeters.
LENGTH_MM = 127.0
WIDTH_MM = 12.7
THICKNESS_MM = 3.2
SPAN_MM = 52.0
# Tables 1, 3 and 7. Use the Table 3 mean E and mean of the measured nu values.
FILAMENT_E_MPA = 3120.0
TENSILE_E_MPA = 2388.8
POISSON_RATIO = 0.37
FLEXURAL_E_MPA = np.array([2603.0, 2657.4, 2572.1, 2900.2, 2859.0, 2265.4])
LOAD_N = 10.0


@dataclass(frozen=True)
class ThreePointBendGeometry:
    """Nominal coupon dimensions and distance between support lines in mm."""

    length: float = LENGTH_MM
    width: float = WIDTH_MM
    thickness: float = THICKNESS_MM
    support_span: float = SPAN_MM

    def __post_init__(self):
        dimensions = (self.length, self.width, self.thickness, self.support_span)
        if not np.isfinite(dimensions).all() or min(dimensions) <= 0 or self.support_span >= self.length:
            raise ValueError("coupon dimensions must be positive with support lines inside its ends")


def make_mesh(path, size_mm, geometry=ThreePointBendGeometry()):
    """Partition the rectangular volume so supports and load are mesh edges."""
    length, span = geometry.length, geometry.support_span
    sides = np.array([-length, -span, 0.0, span, length]) / 2000
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("pla_three_point_bend")
        occ = gmsh.model.occ
        volumes = [(3, occ.addBox(start, 0, 0, end - start, geometry.width / 1000, geometry.thickness / 1000))
                   for start, end in zip(sides[:-1], sides[1:])]
        occ.fragment(volumes[:1], volumes[1:])
        occ.synchronize()
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0), size_mm / 1000)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)
        gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    nodes, tets, order = read_msh22(path)
    if order != 2 or len(np.unique(tets)) != len(nodes):
        raise ValueError("expected a T10 coupon mesh with no orphan nodes")
    return nodes, tets


def nodal_conditions(nodes, geometry=ThreePointBendGeometry(), *, line_tolerance_mm=1e-7):
    """Ideal rollers and consistent quadratic line loading across the width."""
    def line(x_mm, z_mm):
        x, y, z = (1000 * nodes).T
        ids = np.flatnonzero(np.isclose(x, x_mm, atol=line_tolerance_mm, rtol=0)
                             & np.isclose(z, z_mm, atol=line_tolerance_mm, rtol=0))
        return ids[np.argsort(y[ids])]

    left = line(-geometry.support_span / 2, 0)
    right = line(geometry.support_span / 2, 0)
    loaded = line(0, geometry.thickness)
    for ids in (left, right, loaded):
        if len(ids) < 3 or not np.allclose(
            1000 * nodes[ids[[0, -1]], 1], [0, geometry.width], atol=line_tolerance_mm, rtol=0,
        ):
            raise ValueError("support or load line must cover the full width")
    # Roller normals plus three in-plane rigid-body anchors.
    fixed = np.r_[3 * np.r_[left, right] + 2, 3 * left[0], 3 * left[0] + 1, 3 * right[0] + 1]
    y = nodes[loaded, 1]
    if len(y) % 2 != 1 or not np.allclose(y[1::2], (y[:-2:2] + y[2::2]) / 2):
        raise ValueError("load line must have straight T10 edge midpoints")
    edge_dofs = 3 * np.column_stack((loaded[:-2:2], loaded[2::2], loaded[1::2])) + 2
    edge_fraction = np.diff(y[::2]) / np.ptp(y)
    weights = edge_fraction[:, None] * np.array([1, 1, 4]) / 6
    rhs = np.zeros(3 * len(nodes))
    np.add.at(rhs, edge_dofs.ravel(), -LOAD_N * weights.ravel())
    nodal_forces = rhs.reshape(-1, 3)
    expected_moment = [-LOAD_N * y[[0, -1]].mean(), 0, 0]
    if (not np.allclose(nodal_forces.sum(axis=0), [0, 0, -LOAD_N])
            or not np.allclose(np.cross(nodes, nodal_forces).sum(axis=0), expected_moment,
                               atol=LOAD_N * line_tolerance_mm / 1000)
            or np.any(rhs[fixed])):
        raise ValueError("line load resultant, moment or constraints are inconsistent")
    return {"fixed_dofs": fixed.tolist(), "load_vector": rhs.tolist(), "load_nodes": loaded.tolist()}, rhs


def simulate(output, size_mm, repetitions):
    directory = output / f"mesh-{size_mm:g}mm"
    directory.mkdir(exist_ok=True)
    mesh_path = directory / "coupon.msh"
    start = perf_counter()
    nodes, tets = make_mesh(mesh_path, size_mm)
    mesh_seconds = perf_counter() - start
    nodal, rhs = nodal_conditions(nodes)
    conditions = {"material": {"E": TENSILE_E_MPA * 1e6, "nu": POISSON_RATIO}, "nodal": nodal}
    sample, displacement = measure_native("cpu", NATIVE_BIN, "cpu", mesh_path, directory,
                                          conditions, repetitions)
    if displacement is None:
        raise RuntimeError(sample["error"])
    delta_mm = float(rhs @ displacement) * 1000 / LOAD_N
    if not np.isfinite(delta_mm) or delta_mm <= 0 or sample["reaction_balance"] > 1e-7:
        raise RuntimeError(f"invalid displacement or reaction balance at mesh size {size_mm:g} mm")
    # Table 7 uses the apparent flexural modulus from the measured P/delta slope.
    # Compare it on the same basis using the nominal geometry.
    stiffness_to_modulus = SPAN_MM**3 / (4 * WIDTH_MM * THICKNESS_MM**3)
    stiffness = LOAD_N / delta_mm
    return {"mesh_size_mm": size_mm, "nodes": len(nodes), "dofs": 3 * len(nodes), "tets": len(tets),
            "mesh_seconds": mesh_seconds, "algorithm": sample["algorithm"], "seconds": sample["seconds"],
            "wall_samples_s": sample["wall_samples_s"], "reaction_balance": sample["reaction_balance"],
            "displacement_mm_at_10n": delta_mm, "slope_n_per_mm": stiffness,
            "apparent_flexural_modulus_mpa": stiffness * stiffness_to_modulus}


def compare_material_inputs(simulated_modulus):
    """Use three coupon results for calibration and evaluate the other three."""
    calibration, holdout = np.split(FLEXURAL_E_MPA, 2)
    # For fixed nu, K scales linearly with E in the isotropic model. Transfer
    # that scaling from the simulated tensile-input result to the other inputs.
    calibrated_e = float(calibration.mean()) * TENSILE_E_MPA / simulated_modulus
    comparisons = {}
    for label, e in (("filament_datasheet", FILAMENT_E_MPA), ("printed_tensile", TENSILE_E_MPA),
                     ("printed_flexure_calibration", calibrated_e)):
        predicted = simulated_modulus * e / TENSILE_E_MPA
        errors = predicted / holdout - 1
        comparisons[label] = {
            "input_e_mpa": e, "predicted_apparent_flexural_mpa": predicted,
            "holdout_mean_bias": float(predicted / holdout.mean() - 1),
            "holdout_individual_relative_errors": errors.tolist(),
            "holdout_mean_absolute_relative_error": float(np.abs(errors).mean()),
        }
    return comparisons


def cross_validate(simulated_modulus):
    """For each specimen, estimate stiffness from the other five specimens."""
    measurements = FLEXURAL_E_MPA
    predicted = (measurements.sum() - measurements) / (len(measurements) - 1)
    return {
        "calibrated_modulus_predictions_mpa": predicted.tolist(),
        "calibrated_mean_absolute_relative_error": float(np.abs(predicted / measurements - 1).mean()),
        "tensile_mean_absolute_relative_error": float(np.abs(simulated_modulus / measurements - 1).mean()),
    }


def main():
    """@entry Run the literature-backed PLA bending comparison."""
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
    meshes = [simulate(output, size, args.repetitions) for size in (2.4, 1.6, 1.2)]
    fine = meshes[-1]["apparent_flexural_modulus_mpa"]
    change = abs(meshes[-2]["apparent_flexural_modulus_mpa"] / fine - 1)
    numerical_passed = change < 0.01 and abs(fine / TENSILE_E_MPA - 1) < 0.02
    result = {
        "source": SOURCE, "platform": platform.platform(), "gmsh": gmsh.__version__,
        "geometry_mm": {"length": LENGTH_MM, "width": WIDTH_MM, "thickness": THICKNESS_MM, "span": SPAN_MM},
        "material": {"printing_infill_percent": 90, "tensile_e_mpa": TENSILE_E_MPA,
                     "poisson_ratio": POISSON_RATIO, "testing_force_n": LOAD_N},
        "model": "Nominal rectangle, isotropic elasticity, ideal roller supports and uniform top line load",
        "table_7_flexural_e_mpa": FLEXURAL_E_MPA.tolist(),
        "calibration_specimens": [1, 2, 3], "holdout_specimens": [4, 5, 6],
        "meshes": meshes,
        "numerical_checks": {"fine_mesh_relative_change": change, "fine_mesh_tolerance": 0.01,
                             "euler_bernoulli_relative_error": abs(fine / TENSILE_E_MPA - 1),
                             "euler_bernoulli_tolerance": 0.02, "passed": numerical_passed},
        "comparisons": compare_material_inputs(fine),
        "leave_one_out": cross_validate(fine),
    }
    report_path = output / "pla-flexure.json"
    report_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report_path)
    return 0 if numerical_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

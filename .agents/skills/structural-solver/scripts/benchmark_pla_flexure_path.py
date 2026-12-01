#!/usr/bin/env python3
"""Compare a nonlinear PLA bending path with the six published flexure curves."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve

from assembly import elasticity_D
from benchmark_pla_flexure import (
    FLEXURAL_E_MPA, POISSON_RATIO, SOURCE, SPAN_MM, TENSILE_E_MPA, THICKNESS_MM, WIDTH_MM, make_mesh, nodal_conditions,
    ThreePointBendGeometry,
)
from mesh_tet import TetMesh
from native_solver import factor_accelerate
from nonlinear_solid import PathConvergenceError, TotalLagrangianSolid, solve_displacement_path


STRESS_TO_FORCE = 2 * WIDTH_MM * THICKNESS_MM**2 / (3 * SPAN_MM)
STRAIN_TO_TRAVEL = SPAN_MM**2 / (6 * THICKNESS_MM)
TABLE_PEAKS_MPA = [60.92, 63.19, 58.34, 67.26, 65.87, 55.22]
TRAVEL_MM = np.unique(np.r_[.005 * STRAIN_TO_TRAVEL, np.arange(1., 7.01, .5)])


def digitize_stress_envelope(dark, axes, limits, stations, radius_px):
    """Align nearby dashed strokes to each sampled abscissa and recover their envelope."""
    left, right, top, bottom = axes
    strain_max, stress_max = limits
    row, column = np.where(dark)
    pixel_strain = strain_max / (right - left)
    strain = (column - left) * pixel_strain
    stress = (bottom - row) * stress_max / (bottom - top)
    neighborhoods = [np.abs(strain - station) <= radius_px * pixel_strain for station in stations]
    if any(not mask.any() for mask in neighborhoods):
        raise ValueError("the raster has no curve samples at one or more requested stations")
    rough = np.array([[stress[mask].min(), stress[mask].max()] for mask in neighborhoods])
    slopes = np.gradient(rough.mean(axis=1), stations)

    def sample(radius):
        result = []
        for station, slope, mask in zip(stations, slopes, neighborhoods, strict=True):
            offset = strain - station
            selected = np.abs(offset) <= radius * pixel_strain
            if not selected.any():
                selected = mask
            result.append(np.quantile(stress[selected] - slope * offset[selected], [.015, .985]))
        return np.asarray(result)

    envelope = sample(radius_px)
    return envelope, float(np.max(np.abs(envelope - sample(.75 * radius_px))))


def extract_envelope(figure):
    """Read the outer envelope of the six dashed curves in the native Figure 18 raster."""
    with Image.open(figure) as image:
        pixels = np.asarray(image.convert("L"))
    if pixels.shape != (2128, 2910):
        raise ValueError("expected the native publisher Figure 18 image")
    left, right, top, bottom = 268.5, 2804.5, 182.5, 1829.5
    dark = pixels < 100
    dark[:183] = dark[1830:] = False
    dark[:, :269] = dark[:, 2805:] = False
    # Remove the specimen sketch, photo, and legend below the plotted traces.
    dark[1020:, 1180:] = False
    dark[735:, 1985:] = False
    stations = np.linspace(.005, .055, 101)
    envelope, variation = digitize_stress_envelope(dark, (left, right, top, bottom), (.06, 70.), stations, 24)
    table_extremes = [min(TABLE_PEAKS_MPA), max(TABLE_PEAKS_MPA)]
    if not np.allclose(envelope.max(axis=0), table_extremes, atol=.5, rtol=0.):
        raise ValueError("Figure 18 envelope did not reproduce the Table 7 extreme peak stresses")
    return {
        "figure_sha256": sha256(figure.read_bytes()).hexdigest(), "figure": 18, "table": 7,
        "axes_px_left_right_top_bottom": [left, right, top, bottom],
        "nominal_strain": stations.tolist(), "travel_mm": (stations * STRAIN_TO_TRAVEL).tolist(),
        "lower_force_n": (envelope[:, 0] * STRESS_TO_FORCE).tolist(),
        "upper_force_n": (envelope[:, 1] * STRESS_TO_FORCE).tolist(),
        "figure_envelope_peak_mpa": envelope.max(axis=0).tolist(), "table_peak_extremes_mpa": table_extremes,
        "max_force_difference_18_vs_24_px_n": variation * STRESS_TO_FORCE,
    }


def roller_force(travel_mm, radius_mm, modulus_mpa=TENSILE_E_MPA):
    """Inextensible half-beam with a fixed circular frictionless support.

    The support normal inclines with the free contact tangent. Its radius is
    an input assumption, and the center of the sample is symmetric.
    """
    inertia_mm4 = WIDTH_MM * THICKNESS_MM**3 / 12
    offset = radius_mm + THICKNESS_MM / 2

    def geometry(angle):
        def tangent(t):
            gap = angle * t**2
            direction = angle - gap
            weight = 2 * np.sqrt(angle / np.sinc(gap / np.pi))
            return weight * np.array([1., np.cos(direction), np.sin(direction)])

        integrals, _ = quad_vec(tangent, 0., 1., epsabs=1e-11)
        horizontal = SPAN_MM / 2 - offset * np.sin(angle)
        vertical = travel_mm - offset * (1 - np.cos(angle))
        return integrals, horizontal, vertical

    def residual(angle):
        (_, x, y), horizontal, vertical = geometry(angle)
        return y * horizontal - x * vertical

    angle = brentq(residual, 1e-9, np.pi / 2 - 1e-9)
    (arc, x, _), horizontal, _ = geometry(angle)
    resultant = .5 * modulus_mpa * inertia_mm4 * (x / horizontal)**2
    return {"load_n": float(2 * resultant * np.cos(angle)), "support_rotation_deg": float(np.rad2deg(angle)),
            "contact_shift_mm": float(SPAN_MM / 2 - horizontal), "half_arc_mm": float(arc * horizontal / x)}


def same_mesh_linear_stiffness(solid, constrained, drivers, library):
    free = np.setdiff1d(np.arange(solid.dof_count), constrained)
    u = np.zeros(solid.dof_count)
    u[drivers] = -.001
    tangent = solid.evaluate(u * 0, tangent=True).tangent_n_per_m
    k = tangent[free][:, free]
    k = (k + k.T) * .5
    rhs = -(tangent[free] @ u)
    if library is None:
        u[free] = spsolve(k, rhs)
    else:
        with factor_accelerate(k, library) as solve:
            u[free] = solve(rhs)
    return float(-(tangent @ u)[drivers].sum())


def run_mesh(
    size_mm, output, library, *, geometry=ThreePointBendGeometry(),
    travels_mm=TRAVEL_MM, modulus_mpa=TENSILE_E_MPA, reuse_across_steps=False,
):
    start = perf_counter()
    filename = output / f"coupon-{size_mm:g}mm.msh"
    nodes, tets = make_mesh(filename, size_mm, geometry)
    fixture, _ = nodal_conditions(nodes, geometry)
    drivers = 3 * np.asarray(fixture["load_nodes"]) + 2
    supports = np.asarray(fixture["fixed_dofs"])
    constrained = np.r_[supports, drivers]
    motion = np.r_[np.zeros(len(supports)), -.001 * np.ones(len(drivers))]
    mesh = TetMesh(nodes, tets, 2, "m", "pla-three-point-flexure")
    solid = TotalLagrangianSolid(mesh, elasticity_D(modulus_mpa * 1e6, POISSON_RATIO))
    prep_seconds = perf_counter() - start
    start = perf_counter()
    linear = same_mesh_linear_stiffness(solid, constrained, drivers, library)
    linear_seconds = perf_counter() - start
    start = perf_counter()
    failure = None
    try:
        steps = solve_displacement_path(solid, constrained, motion, travels_mm, accelerate_library=library,
                                        reuse_across_steps=reuse_across_steps,
                                        reuse_factorization_structure=library is not None)
    except PathConvergenceError as error:
        failure = {"attempt_mm": error.failed_scale, "reason": str(error.__cause__)}
        steps = error.steps
    seconds = perf_counter() - start
    path = []
    for step in steps[1:]:
        r = step.state.force_n
        net = np.bincount(constrained % 3, weights=r[constrained], minlength=3)
        load = float(-r[drivers].sum())
        path.append({"travel_mm": step.scale, "requested": bool(step.scale in travels_mm), "load_n": load,
                     "same_mesh_linear_load_n": step.scale * linear, "force_balance_n": float(np.linalg.norm(net)),
                     "free_relative_residual": step.free_relative_residual, "minimum_deformation_jacobian": step.state.min_det_f,
                     "max_green_strain_norm": step.state.max_strain_norm, "symbolic_refactors": step.symbolic_refactors,
                     "tangent_builds": step.tangent_builds, "newton_solves": step.newton_solves})
    return {"mesh_size_mm": size_mm, "mesh_elements": len(tets), "dofs": solid.dof_count,
            "mesh_sha256": sha256(filename.read_bytes()).hexdigest(),
            "requested_travel_mm": np.asarray(travels_mm).tolist(),
            "line_load_nodes": len(drivers), "same_mesh_linear_stiffness_n_per_mm": linear,
            "preparation_seconds": prep_seconds, "linear_solve_seconds": linear_seconds,
            "solve_seconds": seconds, "path": path, "failure": failure}


def compare(curve, grid):
    radius_cases = (0., 2.5, 5.)
    rows = []
    calibrated_e = float(np.mean(FLEXURAL_E_MPA))
    for step in grid["path"]:
        if not step["requested"]:
            continue
        travel = step["travel_mm"]
        lower = np.interp(travel, curve["travel_mm"], curve["lower_force_n"])
        upper = np.interp(travel, curve["travel_mm"], curve["upper_force_n"])
        rows.append({
            "travel_mm": travel, "experimental_lower_n": float(lower), "experimental_upper_n": float(upper),
            "t10_load_n": step["load_n"], "linear_load_n": step["same_mesh_linear_load_n"],
            "t10_with_study_flexural_modulus_n": step["load_n"] * calibrated_e / TENSILE_E_MPA,
            "roller_geometry": {str(radius): roller_force(travel, radius) for radius in radius_cases},
        })
    return rows


def compare_meshes(first, second):
    a = {row["travel_mm"]: row["t10_load_n"] for row in first["comparisons"]}
    b = {row["travel_mm"]: row["t10_load_n"] for row in second["comparisons"]}
    shared = a.keys() & b.keys()
    return {"mesh_sizes_mm": [first["mesh_size_mm"], second["mesh_size_mm"]],
            "matched_points": len(shared),
            "maximum_relative_load_change": max((abs(b[x] / a[x] - 1) for x in shared), default=None)}


def plot(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (curves, ratio) = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained")
    final = report["mesh_results"][-1]["comparisons"]
    x = np.array([r["travel_mm"] for r in final])
    lower, upper = (np.array([r[key] for r in final]) for key in ("experimental_lower_n", "experimental_upper_n"))
    curves.fill_between(x, lower, upper, color="#A3C7BA", alpha=.55, label="Six printed specimens")
    for key, label, color, style in (
        ("linear_load_n", "T10 linear geometry", "#88909C", "--"),
        ("t10_load_n", "T10 large displacement", "#236E83", "-"),
        ("t10_with_study_flexural_modulus_n", "T10 with bending modulus", "#A85B36", ":"),
    ):
        curves.plot(x, [r[key] for r in final], style, color=color, label=label)
    fixture = [np.array([r["roller_geometry"][key]["load_n"] for r in final]) for key in final[0]["roller_geometry"]]
    ratio.fill_between(x, lower / upper, 1., color="#A3C7BA", alpha=.55, label="Measured envelope")
    ratio.fill_between(x, np.min(fixture, axis=0) / upper, np.max(fixture, axis=0) / upper,
                       color="#E4A56C", alpha=.45, label="Roller radius 0–5 mm")
    ratio.plot(x, np.array([r["t10_load_n"] for r in final]) / upper, color="#236E83", label="T10 large displacement")
    curves.set(title="PLA three-point bending", xlabel="Midspan travel (mm)", ylabel="Load (N)")
    ratio.set(title="Geometry sensitivity", xlabel="Midspan travel (mm)", ylabel="Load / upper measured envelope")
    for axis in (curves, ratio):
        axis.legend(frameon=False, fontsize=8)
        axis.grid(axis="y", alpha=.22)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    """@entry Compare a mesh-refined elastic path and documented experimental envelopes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path)
    parser.add_argument("--mesh-sizes", type=float, nargs="+", default=[2.4, 1.6])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    envelope = extract_envelope(args.figure)
    report = {"source": SOURCE, "coupon_modulus_mpa": TENSILE_E_MPA, "poisson_ratio": POISSON_RATIO,
              "study_flexural_modulus_mpa": float(np.mean(FLEXURAL_E_MPA)),
              "span_mm": SPAN_MM, "thickness_mm": THICKNESS_MM, "width_mm": WIDTH_MM,
              "measured_envelope": envelope, "mesh_results": [], "mesh_comparisons": []}
    for size in args.mesh_sizes:
        grid = run_mesh(size, args.output_dir, args.accelerate_library)
        grid["comparisons"] = compare(envelope, grid)
        if report["mesh_results"]:
            report["mesh_comparisons"].append(compare_meshes(report["mesh_results"][-1], grid))
        report["mesh_results"].append(grid)
        path = args.output_dir / "benchmark.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"T10 {size:g} mm, {len(grid['comparisons'])} requested points, {grid['solve_seconds']:.2f} s", flush=True)
    if report["mesh_results"][-1]["comparisons"]:
        plot(report, args.output_dir / "comparison.png")


if __name__ == "__main__":
    main()

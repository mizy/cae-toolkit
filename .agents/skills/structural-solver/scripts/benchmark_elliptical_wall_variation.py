#!/usr/bin/env python3
"""Separate plausible end-wall variability from unmeasured midspan thinning."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import brentq

from benchmark_elliptical_tube_strain import gauge_boxes
from benchmark_elliptical_tube_transfer import LENGTH_MM, MODULI_MPA, POISSON, SOURCE, ellipse_profiles, section_area, sweep_tube
from export_web_case import assemble_load_cases, resolve_material


ENDS = np.array([[0.], [1.]])
QUADRANTS = np.arange(4) * (np.pi / 2)
GAUGE_ANGLES = {"A": np.pi/2, "B": np.pi, "C": 3*np.pi/2, "D": 0.}
END_PROFILES = {
    "major_eccentric": lambda z, angle: np.cos(angle),
    "minor_eccentric": lambda z, angle: np.sin(angle),
    "major_thicker": lambda z, angle: np.cos(2*angle),
    "minor_thicker": lambda z, angle: -np.cos(2*angle),
    "top_thicker": lambda z, angle: 2*z - 1,
    "bottom_thicker": lambda z, angle: 1 - 2*z,
}


def calibrated_end_profile(profile, mean_mm, cov):
    """Match the reported end mean and sample standard deviation at eight assumed sites."""
    sample = np.broadcast_to(profile(ENDS, QUADRANTS), (2, 4))
    center, spread = np.mean(sample), np.std(sample, ddof=1)

    def wall(z, angle):
        return mean_mm * (1 + cov * (profile(z, angle)-center)/spread)

    return wall


def measure_mesh(dimensions, modulus, wall, gauge, *, fine=False):
    start = perf_counter()
    sectors, layers = (144, 26) if fine else (96, 16)
    mesh, area = sweep_tube(dimensions, sectors, layers, wall_profile=wall)
    mesh_seconds = perf_counter() - start
    probe_bounds = {}
    if gauge:
        local = {name: float(wall(.5, angle)) for name, angle in GAUGE_ANGLES.items()} if wall else None
        probe_bounds = gauge_boxes(dimensions, local)
    conditions = [{"name": "compression", "displacements": {"z_max": {"z": -.2}}}]
    material = resolve_material({"young_modulus_mpa": modulus, "poisson_ratio": POISSON})
    start = perf_counter()
    result = assemble_load_cases("elliptical-tube", "mm", LENGTH_MM/layers, 2, material, ["z_min"], [], conditions,
                                 mesh=mesh, probe_bounds=list(probe_bounds.values()))
    solve_seconds = perf_counter() - start
    case, = result["cases"]
    force = -case["displacement_reactions"][0]["reaction_n"]["z"]
    if force <= 0 or case["relativeResidual"] > 1e-8 or case["integrated_loads"]["reference_force_balance"] > 1e-8:
        raise RuntimeError("variable-wall stiffness or equilibrium check failed")
    slopes = {}
    for name, probe in zip(probe_bounds, case.get("stress_probes", ()), strict=True):
        xx, yy, zz, *_ = probe["mean_stress_tensor"]
        # Strain per unit end force keeps the section-area convention shared.
        slopes[name] = float((POISSON*(xx+yy) - zz) * 1e6 / (modulus * force))
    return {"stiffness_n_per_mm": force/.2, "mean_area_mm2": area, "microstrain_per_n": slopes,
            "relative_residual": case["relativeResidual"], "seconds": mesh_seconds+solve_seconds,
            "elements": len(mesh.elements)}


def required_midspan_loss(dimensions, stiffness_ratio):
    """Invert a one-dimensional compliance model for a stated smooth thinning profile."""
    if not 0 < stiffness_ratio < 1:
        raise ValueError("a thinning diagnostic needs measured stiffness below the reference")
    outer, _ = ellipse_profiles(dimensions, 8192)
    perimeter = np.linalg.norm(np.roll(outer, -1, axis=0)-outer, axis=1).sum()
    nominal = dimensions[2]
    z = np.linspace(0, 1, 2049)
    envelope = np.sin(np.pi*z)**2

    def area(t):
        # Area difference between a convex curve and its inner parallel curve.
        return perimeter*t - np.pi*t*t

    reference_area = area(nominal)
    if abs(reference_area / section_area(dimensions) - 1) > 1e-5:
        raise RuntimeError("the parallel-section area failed the geometric cross-check")

    def ratio(loss):
        return 1 / np.trapezoid(reference_area/area(nominal*(1-loss*envelope)), z)

    loss = brentq(lambda value: ratio(value)-stiffness_ratio, 0., .98, xtol=1e-13)
    return float(loss)


def diagnostic(case, previous, strain):
    dimensions = case["measured_mm"]
    modulus = MODULI_MPA[case["batch"]]
    cov = case["wall_thickness_cov_percent"] / 100
    uniform = previous["measured_geometry"]["stiffness_n_per_mm"]
    observed = previous["experiment"]["stiffness_n_per_mm"]
    uniform_gauge = measure_mesh(dimensions, modulus, None, True) if strain else None
    if uniform_gauge and abs(uniform_gauge["stiffness_n_per_mm"] / uniform - 1) > 1e-8:
        raise RuntimeError("the uniform wall did not reproduce the archived reference")
    alternatives = {}
    for name, profile in END_PROFILES.items():
        wall = calibrated_end_profile(profile, dimensions[2], cov)
        end_sample = np.broadcast_to(wall(ENDS, QUADRANTS), (2, 4))
        if not (np.isclose(end_sample.mean(), dimensions[2]) and np.isclose(end_sample.std(ddof=1) / end_sample.mean(), cov)):
            raise RuntimeError("a sensitivity case did not preserve the specified end-wall statistics")
        solve = measure_mesh(dimensions, modulus, wall, bool(strain))
        solve["relative_stiffness_change"] = solve["stiffness_n_per_mm"] / uniform - 1
        solve["relative_error_vs_experiment"] = solve["stiffness_n_per_mm"] / observed - 1
        solve["assumed_measured_end_sites_mm"] = end_sample.tolist()
        if strain:
            solve["relative_gauge_slope_changes"] = {site: value / uniform_gauge["microstrain_per_n"][site] - 1
                                                     for site, value in solve["microstrain_per_n"].items()}
            solve["gauge_errors"] = {site: value * case["table_area_mm2"] / strain[site]["microstrain_per_mpa"] - 1
                                     for site, value in solve["microstrain_per_n"].items()}
        alternatives[name] = solve
    return {"uniform_n_per_mm": uniform, "measured_n_per_mm": observed, "reported_cov": cov,
            "reported_mean_thickness_mm": dimensions[2], "end_cov_scenarios": alternatives,
            "required_smooth_midspan_loss": required_midspan_loss(dimensions, observed/uniform)}


def main():
    """@entry Check all published PLA tubes without fitting individual end-wall patterns."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.reference_dir / "experiment.json").read_text())
    previous = json.loads((args.reference_dir / "benchmark.json").read_text())
    gauges = json.loads((args.reference_dir / "midspan-strain.json").read_text())["cases"]
    if data["source"] != SOURCE or previous["source"] != SOURCE:
        raise ValueError("expected the McCann et al. tubes and their reference results")
    result = {}
    for name, case in data["cases"].items():
        result[name] = diagnostic(case, previous["specimens"][name], gauges.get(name))
        print(f"{name}: largest end-COV stiffness change "
              f"{max(abs(x['relative_stiffness_change']) for x in result[name]['end_cov_scenarios'].values()):.2%}, "
              f"conditional midspan loss {result[name]['required_smooth_midspan_loss']:.1%}", flush=True)

    # Spot-check the one-dimensional inversion on the gauged tubes and on two
    # independently named outliers from the published variance and reference errors.
    for name in ("EHS10", "EHS01", "EHS16", "EHS08", "EHS15"):
        case, row = data["cases"][name], result[name]
        dimensions = case["measured_mm"]
        loss = row["required_smooth_midspan_loss"]

        def profile(z, angle):
            return dimensions[2] * (1-loss*np.sin(np.pi*z)**2)

        fe = measure_mesh(dimensions, MODULI_MPA[case["batch"]], profile, False, fine=True)
        fe["relative_difference_from_measured"] = fe["stiffness_n_per_mm"] / row["measured_n_per_mm"] - 1
        row["midspan_profile_fe_check"] = fe
        print(f"{name}: inverse-profile FE difference {fe['relative_difference_from_measured']:+.2%}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"source": SOURCE, "specimens": result,
               "wall_assumption": "Eight assumed cardinal measurement sites at the two ends; spatial patterns are hypotheses",
               "midspan_inverse_assumption": "Axisymmetric normal thickness scale 1-loss*sin²(pi*z/L), fitting stiffness with measured ends held fixed",
               "median_variation_mesh_and_solve_s": median(row["seconds"] for case in result.values()
                                                             for row in case["end_cov_scenarios"].values())}
    (args.output_dir / "benchmark.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

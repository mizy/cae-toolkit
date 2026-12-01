#!/usr/bin/env python3
"""Compare displacement-controlled T10 flexure with held-out printed PLA curves."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import brentq

from benchmark_pla_flexure import POISSON_RATIO, ThreePointBendGeometry
from benchmark_pla_flexure_holdout import LINEAR_FIT_MM, metrics
from benchmark_pla_flexure_path import run_mesh


REFERENCE_E_MPA = 3000.
DENSE_TRAVEL_MM = np.r_[.25, np.arange(.5, 7.51, .5)]
SPARSE_TRAVEL_MM = np.array([.25, .75, 1.5, 3.5, 5.5, 7.5])


def reaction_curve(mesh):
    if mesh["failure"] is not None:
        raise RuntimeError(f"T10 displacement path failed: {mesh['failure']}")
    travel = np.r_[0., [row["travel_mm"] for row in mesh["path"]]]
    force = np.r_[0., [row["load_n"] for row in mesh["path"]]]
    if (not np.all(np.isin(mesh["requested_travel_mm"], travel))
            or np.any(np.diff(force) <= 0.) or not np.isfinite(force).all()):
        raise ValueError("expected a complete rising T10 reaction curve")
    return travel, force


def fit_seated_path(travel, force, seating_n, slope_n_per_mm, score_mm):
    """Match the training slope using the exact force scaling of this elastic solid."""
    fit = LINEAR_FIT_MM
    available_travel = travel[-1] - max(score_mm[-1], fit[-1])
    low = np.interp(.5 * seating_n, force, travel)
    high = min(np.interp(2. * seating_n, force, travel), available_travel)
    if low >= high:
        raise ValueError("T10 path does not cover the calibration and scoring interval")

    def slope_residual(origin):
        at_seat = np.interp(origin, travel, force)
        increment = np.interp(origin + fit, travel, force) - at_seat
        return seating_n / at_seat * float(fit @ increment / (fit @ fit)) - slope_n_per_mm

    origin = brentq(slope_residual, low, high, xtol=1e-13)
    scale = seating_n / np.interp(origin, travel, force)
    predicted = scale * np.interp(origin + score_mm, travel, force)
    return predicted, float(origin), float(scale)


def compare_to_measurements(mesh, experiment):
    travel, force = reaction_curve(mesh)
    score = np.asarray(experiment["metric_travel_mm"])
    seating_n = experiment["seating_load_n"]
    calibrated, results = {}, []
    for row in experiment["comparisons"]:
        train_rate = row["calibration_rate_mm_min"]
        if train_rate not in calibrated:
            slope = row["linear_stiffness_n_per_mm"]
            start = perf_counter()
            model, origin, scale = fit_seated_path(travel, force, seating_n, slope, score)
            calibrated[train_rate] = {
                "t10_load_n": model.tolist(), "t10_seating_travel_mm": origin,
                "t10_fitted_young_modulus_mpa": REFERENCE_E_MPA * scale,
                "linear_fitted_young_modulus_mpa": REFERENCE_E_MPA * slope / mesh["same_mesh_linear_stiffness_n_per_mm"],
                "t10_calibration_seconds": perf_counter() - start,
            }
        calibration = calibrated[train_rate]
        load = np.asarray(calibration["t10_load_n"])
        measured = np.array([sample["measured_load_n"] for sample in row["holdout"]])
        results.append({
            "calibration_rate_mm_min": train_rate, "holdout_rate_mm_min": row["holdout_rate_mm_min"],
            **calibration, "t10": metrics(load, measured),
            "linear": row["linear"], "curve_fit": row["nonlinear"],
            "holdout": [{"sample": sample["sample"], **metrics(load, target)}
                        for sample, target in zip(row["holdout"], measured, strict=True)],
            "max_delta_from_linear_n": float(np.max(np.abs(load - np.asarray(row["linear_load_n"])))),
        })
    return results


def compare_runs(first, second):
    first_x, first_f = reaction_curve(first)
    second_x, second_f = reaction_curve(second)
    reference_travel_mm = np.asarray(first["requested_travel_mm"])
    if first_x[-1] != second_x[-1]:
        raise ValueError("comparison requires the same final travel")
    first_load = np.interp(reference_travel_mm, first_x, first_f)
    second_load = np.interp(reference_travel_mm, second_x, second_f)
    calibrated_delta = max(
        np.max(np.abs(np.asarray(a["t10_load_n"]) - np.asarray(b["t10_load_n"])))
        for a, b in zip(first["comparisons"], second["comparisons"], strict=True)
    )
    return {
        "max_relative_load_change": float(np.max(np.abs(second_load / first_load - 1.))),
        "max_absolute_load_change_n": float(np.max(np.abs(second_load - first_load))),
        "max_calibrated_load_change_n": float(calibrated_delta),
        "second_to_first_solve_time_ratio": second["solve_seconds"] / first["solve_seconds"],
        "tangent_builds": [sum(row["tangent_builds"] for row in mesh["path"]) for mesh in (first, second)],
        "newton_solves": [sum(row["newton_solves"] for row in mesh["path"]) for mesh in (first, second)],
    }


def plot_comparison(experiment, mesh, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    travel = experiment["metric_travel_mm"]
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(10, 6.6), layout="constrained")
    for ax, data, result in zip(axes.flat, experiment["comparisons"], mesh["comparisons"], strict=True):
        for i, curve in enumerate(data["holdout"]):
            ax.plot(travel, curve["measured_load_n"], color="#869098", lw=1.2, alpha=.8,
                    label="Held-out measurements" if i == 0 else None)
        ax.plot(travel, data["nonlinear_load_n"], color="#197b68", lw=1.4, label="Calibrated curve")
        ax.plot(travel, result["t10_load_n"], color="#294d85", lw=1.8, label="Large-displacement T10")
        ax.plot(travel, data["linear_load_n"], "--", color="#c5662a", lw=1.25, label="Linear T10")
        ax.set_title(f"{data['calibration_rate_mm_min']:g} to {data['holdout_rate_mm_min']:g} mm/min")
        ax.grid(alpha=.18)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Printed PLA three-point bending with held-out specimens")
    fig.supxlabel(f"Travel after reaching {experiment['seating_load_n']:g} N (mm)")
    fig.supylabel("Load (N)")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    """@entry Compare two T10 meshes, tangent reuse and sparse travel sampling."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path)
    parser.add_argument("--mesh-sizes", nargs=2, type=float, default=(4., 2.8),
                        metavar=("COARSE_MM", "FINE_MM"))
    args = parser.parse_args()
    coarse, fine = args.mesh_sizes
    if not np.isfinite([coarse, fine]).all() or not coarse > fine > 0.:
        parser.error("mesh sizes must be finite, positive and decreasing")
    raw = args.holdout_benchmark.read_bytes()
    experiment = json.loads(raw)
    geometry = ThreePointBendGeometry(**experiment["test_geometry_mm"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": experiment["dataset"], "holdout_sha256": sha256(raw).hexdigest(),
        "geometry_mm": experiment["test_geometry_mm"], "poisson_ratio_assumed": POISSON_RATIO,
        "reference_modulus_mpa": REFERENCE_E_MPA,
        "backend": "Accelerate sparse Cholesky" if args.accelerate_library else "SciPy SuperLU",
        "training_samples": experiment["training_samples_per_rate"],
        "held_out_samples": experiment["held_out_samples_per_rate"],
        "seating_n": experiment["seating_load_n"], "metric_travel_mm": experiment["metric_travel_mm"],
        "model": "Homogeneous St. Venant–Kirchhoff solid. Fixed support and driver lines. No material damage.",
        "mesh_results": {},
    }
    output = args.output_dir / "benchmark.json"
    cases = (
        ("coarse-dense", coarse, DENSE_TRAVEL_MM, False),
        ("coarse-cross-step", coarse, DENSE_TRAVEL_MM, True),
        ("coarse-sparse", coarse, SPARSE_TRAVEL_MM, False),
        ("fine-sparse", fine, SPARSE_TRAVEL_MM, False),
        ("fine-dense", fine, DENSE_TRAVEL_MM, False),
    )
    for name, size, stations, reuse in cases:
        folder = args.output_dir / name
        folder.mkdir(exist_ok=True)
        mesh = run_mesh(size, folder, args.accelerate_library, geometry=geometry,
                        travels_mm=stations, modulus_mpa=REFERENCE_E_MPA, reuse_across_steps=reuse)
        mesh["reuse_across_steps"] = reuse
        mesh["comparisons"] = compare_to_measurements(mesh, experiment)
        report["mesh_results"][name] = mesh
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"{name}: {mesh['dofs']} DOFs, {mesh['solve_seconds']:.2f} s", flush=True)
    meshes = report["mesh_results"]
    for names in (("coarse-dense", "coarse-cross-step", "coarse-sparse"), ("fine-dense", "fine-sparse")):
        if len({meshes[name]["mesh_sha256"] for name in names}) != 1:
            raise RuntimeError("same-resolution timings require identical meshes")
    if meshes["fine-dense"]["dofs"] <= meshes["coarse-dense"]["dofs"]:
        raise RuntimeError("mesh refinement did not increase the number of DOFs")
    report["same_mesh_tangent_reuse"] = compare_runs(meshes["coarse-dense"], meshes["coarse-cross-step"])
    report["mesh_refinement"] = compare_runs(meshes["coarse-dense"], meshes["fine-dense"])
    report["sparse_vs_dense"] = {
        label: compare_runs(meshes[f"{label}-dense"], meshes[f"{label}-sparse"])
        for label in ("coarse", "fine")
    }
    report["max_free_relative_residual"] = max(
        row["free_relative_residual"] for mesh in meshes.values() for row in mesh["path"]
    )
    report["max_force_balance_n"] = max(
        row["force_balance_n"] for mesh in meshes.values() for row in mesh["path"]
    )
    plot_comparison(experiment, meshes["fine-dense"], args.output_dir / "comparison.png")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()

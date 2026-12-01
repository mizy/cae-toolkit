#!/usr/bin/env python3
"""Test a common series compliance on held-out ARA using matched measurement windows."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from benchmark_pla_lattice_transfer import read_experiment


FORCE_WINDOWS_N = ((15., 30.), (30., 50.), (50., 70.))
TRAIN = ("Cubic", "BCC")
HOLDOUT = "ARA"


def fit_compliance(training, model_stiffness, modulus, *, include_fixture):
    """Fit the relative compliance residual with equal weight per training observation."""
    ideal = np.array([1. / model_stiffness[name] for name, _ in training])
    measured = np.array([1. / stiffness for _, stiffness in training])
    columns = np.column_stack((ideal, np.ones(len(training)))) if include_fixture else ideal[:, None]
    parameters, _ = nnls(columns / measured[:, None], np.ones(len(training)))
    scale = float(parameters[0])
    fixture = float(parameters[1]) if include_fixture else 0.
    predicted = columns @ parameters
    return {
        "material_compliance_scale": scale,
        "effective_modulus_mpa": modulus / scale if scale > 0. else None,
        "common_series_compliance_mm_per_n": fixture,
        "training_relative_compliance_rmse": float(np.sqrt(np.mean((predicted / measured - 1.)**2))),
    }


def score(model, measured, ideal_stiffness):
    compliance = model["material_compliance_scale"] / ideal_stiffness + model["common_series_compliance_mm_per_n"]
    if compliance <= 0.:
        raise ValueError("the fitted parameters must predict positive compliance")
    predicted = 1. / compliance
    relative_errors = predicted / measured - 1.
    return {
        "predicted_n_per_mm": predicted, "measured_median_n_per_mm": float(np.median(measured)),
        "relative_error_to_median": float(predicted / np.median(measured) - 1.),
        "mean_absolute_relative_error": float(np.mean(np.abs(relative_errors))),
        "replicate_relative_errors": relative_errors.tolist(),
        "additional_series_compliance_to_match_median_mm_per_n": 1. / float(np.median(measured)) - compliance,
    }


def run_conditions(bands, stiffness, modulus):
    results = {}
    for key, windows in bands.items():
        medians = {name: float(np.median(values)) for name, values in windows.items()}
        training = [(name, medians[name]) for name in TRAIN]
        cases = {"observed_median_n_per_mm": medians}
        for tag, extra in (("material_only", False), ("material_and_fixture", True)):
            fit = fit_compliance(training, stiffness, modulus, include_fixture=extra)
            cases[tag] = {"fit": fit, "ara_holdout": score(fit, windows[HOLDOUT], stiffness[HOLDOUT])}
        results[key] = cases

    # Fit fixed constants across all common-force bands, leaving each geometry out in turn.
    common = [key for key in bands if key != "15–30% peak"]
    held_out_cases = {}
    for held_out in (*TRAIN, HOLDOUT):
        training = [(name, float(np.median(bands[key][name])))
                    for key in common for name in stiffness if name != held_out]
        fitted = {}
        for tag, extra in (("material_only", False), ("material_and_fixture", True)):
            fit = fit_compliance(training, stiffness, modulus, include_fixture=extra)
            fitted[tag] = {"fit": fit, "holdout_by_band": {
                key: score(fit, bands[key][held_out], stiffness[held_out]) for key in common
            }}
        held_out_cases[held_out] = fitted
    return results, held_out_cases


def plot_audit(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = list(report["fits_by_window"])
    centers = np.arange(len(bands))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.), layout="constrained")
    colors = {"Cubic": "#a25b43", "BCC": "#4d658c", "ARA": "#1c7866"}
    for name, color in colors.items():
        values = [report["fits_by_window"][key]["observed_median_n_per_mm"][name] for key in bands]
        left.plot(centers, values, ".-", color=color, label=name)
    left.set(yscale="log", ylabel="Measured median stiffness (N/mm, log scale)", title="Observed stiffness")
    left.legend(loc="center right", frameon=False, fontsize=8)
    for tag, label, color in (("material_only", "Shared modulus", "#a25b43"),
                              ("material_and_fixture", "Shared modulus and compliance", "#1c7866")):
        values = [100. * report["fits_by_window"][key][tag]["ara_holdout"]["relative_error_to_median"]
                  for key in bands]
        right.plot(centers, values, ".-", color=color, label=label)
    right.axhline(0., color="#707070", lw=.8)
    right.set(ylabel="ARA held-out error (%)", title="Fits on Cubic and BCC")
    right.legend(frameon=False, fontsize=8)
    for axis in (left, right):
        axis.set_xticks(centers, [f"{x} N" if "peak" not in x else x for x in bands])
        axis.grid(axis="y", alpha=.2)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    """@entry Compare constant and force-window fixture explanations against the held-out ARA."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--cubic-bcc", type=Path, required=True, help="continued-nested.json")
    parser.add_argument("--ara", type=Path, required=True, help="ARA stress-recovery comparison.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.cubic_bcc.read_text())
    ara = json.loads(args.ara.read_text())
    modulus = source["coupon_modulus_mpa"]
    if source["dataset"] != ara["dataset"] or modulus != ara["coupon_modulus_mpa"]:
        raise ValueError("the simulation reports must use the same dataset and coupon material")
    references = {name: source["specimens"][name]["rounds"][-1] for name in TRAIN}
    references[HOLDOUT] = ara["paths"]["stress_recovery"]["rounds"][-1]
    if not all(row.get("passed_reaction_check") for row in references.values()):
        raise ValueError("the simulation references must pass force balance")
    models = {name: row["stiffness_n_per_mm"] for name, row in references.items()}
    measured = {name: read_experiment(args.source_dir / f"EF {name} PLA.xlsx", force_windows_n=FORCE_WINDOWS_N)
                for name in (*TRAIN, HOLDOUT)}
    bands = {}
    for low, high in FORCE_WINDOWS_N:
        key = f"{low:g}–{high:g}"
        bands[key] = {name: np.array([r["fits_by_force_n"][key]["stiffness"] for r in document["samples"]])
                      for name, document in measured.items()}
    bands["15–30% peak"] = {
        name: np.array([r["fits_by_fraction_of_peak"]["0.15–0.3"]["stiffness"] for r in document["samples"]])
        for name, document in measured.items()
    }
    fits, held_out_cases = run_conditions(bands, models, modulus)
    report = {
        "dataset": source["dataset"], "coupon_modulus_mpa": modulus,
        "measurement_channel": "Deformation (mm)",
        "model": "Measured compliance = material scale × ideal fixture compliance + common series compliance",
        "training_geometries": TRAIN, "held_out_geometry": HOLDOUT,
        "simulation_report_sha256": {str(p): sha256(p.read_bytes()).hexdigest() for p in (args.cubic_bcc, args.ara)},
        "checked_reference_meshes": {name: {
            "elements": row["elements"], "stiffness_n_per_mm": models[name], "reaction_balance": row["reaction_balance"],
        } for name, row in references.items()},
        "measured": measured, "fits_by_window": fits,
        "leave_one_geometry_out_across_absolute_force_windows": held_out_cases,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "benchmark.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_audit(report, args.output_dir / "comparison.png")
    print(path)


if __name__ == "__main__":
    main()

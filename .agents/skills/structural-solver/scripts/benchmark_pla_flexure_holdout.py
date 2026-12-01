#!/usr/bin/env python3
"""Predict held-out Baker et al. PLA three-point bend curves and peak loads."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from prepare_pla_compression_data import finite_number


DATASET = "https://doi.org/10.17632/gfpmzx49mx.1"
PAPER = "https://doi.org/10.1016/j.dib.2023.109114"
# Columns are load in N, crosshead travel in mm, and time in s.
WORKBOOKS = {
    3.4: ("100%Grid_PLA_3PB_3.4mm-min.xlsx", (2, 5, 4)),
    10.: ("100%Grid_PLA_3PB_10mm-min.xlsx", (1, 2, 3)),
}
SAMPLE_IDS = (1, 2, 3, 4, 5)
HOLDOUT = (4, 5)
STATIONS = np.linspace(0., 6.4, 129)
FRACTIONS = np.linspace(0., 1., 101)
LINEAR_FIT_MM = np.linspace(.5, 1.5, 21)


@dataclass
class PrepeakCurve:
    travel_mm: np.ndarray
    load_n: np.ndarray
    seating_travel_mm: float
    recorded_speed_mm_min: float
    raw_sample_count: int


def align_prepeak(load, travel, time, seating_n):
    """Measure travel from the first crossing of a common seating load."""
    peak = int(np.argmax(load))
    crossings = np.flatnonzero(load[:peak] >= seating_n)
    if not len(crossings) or crossings[0] == 0:
        raise ValueError("seating load must be crossed between recording start and peak")
    seat = int(crossings[0])
    if np.any(np.diff(travel[:peak + 1]) < 0) or np.any(np.diff(time[:peak + 1]) <= 0):
        raise ValueError("crosshead travel and time must increase up to the first peak")
    origin = np.interp(seating_n, load[seat - 1:seat + 1], travel[seat - 1:seat + 1])
    travel_mm, first = np.unique(travel[seat:peak + 1] - origin, return_index=True)
    load_n = load[seat:peak + 1][first]
    # Keep the actual peak load at its first recorded crosshead coordinate.
    load_n[-1] = load[peak]
    if travel_mm[-1] <= 0:
        raise ValueError("peak must follow the seating travel")
    after_seating = travel_mm > 0
    return PrepeakCurve(
        np.r_[0., travel_mm[after_seating]], np.r_[seating_n, load_n[after_seating]],
        float(origin), float(60 * (travel[peak] - travel[seat]) / (time[peak] - time[seat])),
        len(load),
    )


def read_workbook(path, columns):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheets = {sheet.title.replace(" ", ""): sheet for sheet in workbook}
        result = {}
        for i in SAMPLE_IDS:
            rows = sheets[f"Sample{i}"].iter_rows(max_col=max(columns) + 1, values_only=True)
            heading = next(rows)
            labels = tuple(heading[j].replace(" ", "") for j in columns)
            if (labels[0] != "Load(N)" or labels[1] not in {"Travel(mm)", "TravelCorrected(mm)"}
                    or labels[2] not in {"Time", "Time(s)"}):
                raise ValueError(f"unexpected columns in {path.name}, Sample {i}")
            values = [tuple(row[j] for j in columns) for row in rows if finite_number(row[0])]
            valid = [all(finite_number(value) for value in row) for row in values]
            # Two published sheets end with time/load readings after travel stops recording.
            end = max((j + 1 for j, complete in enumerate(valid) if complete), default=0)
            if not end or not all(valid[:end]):
                raise ValueError(f"incomplete trace in {path.name}, Sample {i}")
            result[i] = np.asarray(values[:end]).T
        return result
    finally:
        workbook.close()


def fit_curves(curves, seating_n):
    """Fit a monotone load–travel curve using training shape and peak medians."""
    if any(curve.travel_mm[-1] < LINEAR_FIT_MM[-1] for curve in curves):
        raise ValueError("training curve does not cover the linear fit interval")
    initial_load = np.median(
        [np.interp(LINEAR_FIT_MM, curve.travel_mm, curve.load_n) for curve in curves], axis=0,
    )
    slope = float(LINEAR_FIT_MM @ (initial_load - seating_n) / (LINEAR_FIT_MM @ LINEAR_FIT_MM))
    peak_travel = median(float(curve.travel_mm[-1]) for curve in curves)
    peak_load = median(float(curve.load_n[-1]) for curve in curves)
    shapes = [
        (np.interp(FRACTIONS * curve.travel_mm[-1], curve.travel_mm, curve.load_n) - seating_n)
        / (curve.load_n[-1] - seating_n)
        for curve in curves
    ]
    shape = np.maximum.accumulate(np.clip(np.median(shapes, axis=0), 0., 1.))
    return slope, FRACTIONS * peak_travel, seating_n + (peak_load - seating_n) * shape


def predict(travel_mm, travel_knots, load_knots):
    return np.interp(travel_mm, travel_knots, load_knots, left=np.nan, right=np.nan)


def metrics(predicted, measured):
    errors = predicted - measured
    return {
        "mae_n": float(np.mean(np.abs(errors))),
        "rmse_n": float(np.sqrt(np.mean(errors**2))),
        "mae_percent_of_mean_measured_load": float(100 * np.mean(np.abs(errors)) / measured.mean()),
        "bias_n": float(np.mean(errors)),
        "max_abs_error_n": float(np.max(np.abs(errors))),
    }


def evaluate(raw, seating_n, *, holdout_ids=HOLDOUT, timing=False):
    curves = {rate: {i: align_prepeak(*trace, seating_n) for i, trace in tests.items()}
              for rate, tests in raw.items()}
    results, models = [], {}
    if any(STATIONS[-1] > curves[rate][i].travel_mm[-1] for rate in curves for i in holdout_ids):
        raise ValueError("fixed comparison grid exceeds a held-out first-peak travel")
    for train_rate, specimens in curves.items():
        training = [specimens[i] for i in SAMPLE_IDS if i not in holdout_ids]
        slope, travel, load = fit_curves(training, seating_n)
        models[train_rate] = {"travel_mm": travel.tolist(), "load_n": load.tolist()}
        nonlinear = predict(STATIONS, travel, load)
        if not np.isfinite(nonlinear).all():
            raise ValueError("fixed comparison grid exceeds the predicted peak travel")
        linear = seating_n + slope * STATIONS
        timings = {}
        if timing:
            fit_seconds, predict_seconds = [], []
            for _ in range(11):
                start = perf_counter()
                fit_curves(training, seating_n)
                fit_seconds.append(perf_counter() - start)
                start = perf_counter()
                for _ in range(500):
                    predict(STATIONS, travel, load)
                predict_seconds.append((perf_counter() - start) / 500)
            timings = {"median_fit_seconds": median(fit_seconds),
                       "median_prediction_seconds": median(predict_seconds)}
        for holdout_rate, held_out in curves.items():
            measurements = []
            for i in holdout_ids:
                curve = held_out[i]
                force = np.interp(STATIONS, curve.travel_mm, curve.load_n)
                measured_peak_load = float(curve.load_n[-1])
                measured_peak_travel = float(curve.travel_mm[-1])
                measurements.append({
                    "sample": i, "measured_load_n": force.tolist(),
                    "measured_peak_load_n": measured_peak_load, "measured_peak_travel_mm": measured_peak_travel,
                    "peak_load_error_percent": 100 * (float(load[-1]) / measured_peak_load - 1.),
                    "first_peak_travel_error_percent": 100 * (float(travel[-1]) / measured_peak_travel - 1.),
                    "linear": metrics(linear, force), "nonlinear": metrics(nonlinear, force),
                })
            measured = np.array([row["measured_load_n"] for row in measurements])
            results.append({
                "calibration_rate_mm_min": train_rate, "holdout_rate_mm_min": holdout_rate,
                "linear_stiffness_n_per_mm": slope,
                "linear_load_n": linear.tolist(), "nonlinear_load_n": nonlinear.tolist(),
                "predicted_peak_load_n": float(load[-1]), "predicted_peak_travel_mm": float(travel[-1]),
                "linear": metrics(linear, measured), "nonlinear": metrics(nonlinear, measured),
                "holdout": measurements, **timings,
            })
    return results, curves, models


def split_sensitivity(raw):
    """Repeat the same calibration for every choice of two held-out sample IDs."""
    results = {}
    for holdout_ids in combinations(SAMPLE_IDS, len(HOLDOUT)):
        comparisons, _, _ = evaluate(raw, 20., holdout_ids=holdout_ids)
        for row in comparisons:
            rates = (row["calibration_rate_mm_min"], row["holdout_rate_mm_min"])
            results.setdefault(rates, []).append({
                "held_out_sample_ids": holdout_ids,
                "linear_mae_n": row["linear"]["mae_n"],
                "nonlinear_mae_n": row["nonlinear"]["mae_n"],
                "max_abs_peak_load_error_percent": max(abs(item["peak_load_error_percent"]) for item in row["holdout"]),
                "max_abs_first_peak_travel_error_percent": max(
                    abs(item["first_peak_travel_error_percent"]) for item in row["holdout"]
                ),
            })
    return [
        {"calibration_rate_mm_min": train_rate, "holdout_rate_mm_min": holdout_rate, "splits": splits}
        for (train_rate, holdout_rate), splits in results.items()
    ]


def plot(path, results, curves, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout="constrained")
    for ax, result in zip(axes.flat, results, strict=True):
        train_rate, held_rate = result["calibration_rate_mm_min"], result["holdout_rate_mm_min"]
        ax.axvspan(0., STATIONS[-1], color="#dbeafe", alpha=.55, label="Scored travel")
        for i in HOLDOUT:
            curve = curves[held_rate][i]
            ax.plot(curve.travel_mm, curve.load_n, color="#526378", alpha=.75, lw=1.,
                    label="Held-out measurements" if i == HOLDOUT[0] else None)
            ax.scatter(curve.travel_mm[-1], curve.load_n[-1], color="#526378", s=13)
        ax.plot(STATIONS, result["linear_load_n"], "--", lw=1.3, color="#ab5300", label="Linear fit")
        model = models[train_rate]
        ax.plot(model["travel_mm"], model["load_n"], lw=1.8, color="#0072a3", label="Calibrated curve")
        ax.scatter(result["predicted_peak_travel_mm"], result["predicted_peak_load_n"], marker="x",
                   s=40, color="#0072a3", label="Predicted peak")
        ax.set_title(f"{train_rate:g} to {held_rate:g} mm/min")
        ax.grid(alpha=.16)
    axes[0, 0].legend(loc="lower right", fontsize=8)
    figure.suptitle("Three-point bending of 100% grid infill PLA")
    figure.supylabel("Load (N)")
    figure.supxlabel("Crosshead travel after reaching 20 N (mm)")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    """@entry Calibrate on Samples 1–3 and compare with the complete held-out Samples 4–5."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    raw, sources = {}, {}
    start = perf_counter()
    for rate, (name, columns) in WORKBOOKS.items():
        path = args.source_dir / name
        raw[rate] = read_workbook(path, columns)
        sources[rate] = {"filename": name, "sha256": sha256(path.read_bytes()).hexdigest()}
    load_seconds = perf_counter() - start
    results, curves, models = evaluate(raw, 20., timing=True)
    for rate, specimens in curves.items():
        sources[rate]["samples"] = {
            i: {"raw_sample_count": curve.raw_sample_count, "seating_travel_mm": curve.seating_travel_mm,
                "speed_mm_min": curve.recorded_speed_mm_min,
                "first_peak_travel_mm": float(curve.travel_mm[-1]), "peak_load_n": float(curve.load_n[-1])}
            for i, curve in specimens.items()
        }
    sensitivity = {}
    for seating_n in (15., 25.):
        comparisons, _, _ = evaluate(raw, seating_n)
        sensitivity[seating_n] = [
            {key: row[key] for key in ("calibration_rate_mm_min", "holdout_rate_mm_min", "linear", "nonlinear")}
            for row in comparisons
        ]
    report = {
        "dataset": DATASET, "paper": PAPER, "source_workbooks": sources,
        "test_geometry_mm": {"length": 154., "width": 12.7, "thickness": 8., "support_span": 128.},
        "scope": "Same nominal geometry and 100% grid infill. Crosshead travel includes machine and fixture compliance.",
        "training_samples_per_rate": [i for i in SAMPLE_IDS if i not in HOLDOUT],
        "held_out_samples_per_rate": HOLDOUT,
        "seating_load_n": 20., "linear_fit_travel_interval_mm": LINEAR_FIT_MM[[0, -1]].tolist(),
        "metric_travel_mm": STATIONS.tolist(), "workbook_load_seconds": load_seconds,
        "calibrated_curves_by_rate_mm_min": models,
        "comparisons": results, "seating_load_sensitivity": sensitivity,
        "overlapping_split_sensitivity": split_sensitivity(raw),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(args.output_dir / "holdout.png", results, curves, models)
    output = args.output_dir / "benchmark.json"
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()

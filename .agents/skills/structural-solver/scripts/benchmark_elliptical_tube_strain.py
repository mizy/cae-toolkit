#!/usr/bin/env python3
"""Compare mid-height strain-gauge slopes on three PLA elliptical tubes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmark_elliptical_tube_transfer import LENGTH_MM, MODULI_MPA, POISSON, SOURCE, WINDOW, sweep_tube
from export_web_case import assemble_load_cases, resolve_material


def gauge_boxes(dimensions, local_thickness=None):
    # A/C are on the minor-axis ends. B/D are on the major-axis ends.
    sites = {"A": (1, 1), "B": (0, -1), "C": (1, -1), "D": (0, 1)}
    bounds = {}
    for label, (axis, side) in sites.items():
        thickness = dimensions[2] if local_thickness is None else local_thickness[label]
        center = np.array([0., 0., LENGTH_MM/2])
        center[axis] = side * (dimensions[axis]/2 - .3 * thickness)
        half = np.array([.20 * thickness, .20 * thickness, 2.])
        half[axis] = .1 * thickness
        bounds[label] = np.stack((center - half, center + half))
    return bounds


def measured_slopes(case, traces):
    area = case["table_area_mm2"]
    levels = np.linspace(*WINDOW, 31) * case["published_peak_n"] / area
    result = {}
    for name, row in traces.items():
        stress = np.asarray(row["stress_mpa"])
        strain = np.asarray(row["strain"])
        maximum = np.argmax(stress) + 1
        rising, first = np.unique(np.maximum.accumulate(stress[:maximum]), return_index=True)
        if not rising[0] <= levels[0] < levels[-1] <= rising[-1]:
            raise ValueError(f"strain gauge {name} does not span the specified force interval")
        positions = np.interp(levels, rising, strain[first])
        slope, _ = np.polyfit(levels, positions, 1)
        peak_difference = (stress.max() * area / case["published_peak_n"]) - 1
        if abs(peak_difference) > .015 or slope <= 0:
            raise ValueError(f"strain gauge {name} did not match the published load or sign")
        result[name] = {"microstrain_per_mpa": float(1e6*slope), "relative_axis_peak_difference": float(peak_difference)}
    return result


def run_case(case, gauges):
    modulus = MODULI_MPA[case["batch"]]
    dimensions = case["measured_mm"]
    mesh, _ = sweep_tube(dimensions, 144, 26)
    boxes = gauge_boxes(dimensions)
    material = resolve_material({"young_modulus_mpa": modulus, "poisson_ratio": POISSON})
    result = assemble_load_cases("elliptical-tube", "mm", LENGTH_MM/26, 2, material, ["z_min"], [],
                                 [{"name": "axial", "displacements": {"z_max": {"z": -.2}}}], mesh=mesh,
                                 probe_bounds=list(boxes.values()))
    solved, = result["cases"]
    drive, = solved["displacement_reactions"]
    average_mpa = -drive["reaction_n"]["z"] / case["table_area_mm2"]
    comparisons = {}
    for (name, measured), probe in zip(gauges.items(), solved["stress_probes"], strict=True):
        xx, yy, zz, *_ = probe["mean_stress_tensor"]
        response = (POISSON*(xx+yy) - zz) * 1e6 / (modulus * average_mpa)
        comparisons[name] = {**measured, "predicted_microstrain_per_mpa": response,
                             "relative_error": response / measured["microstrain_per_mpa"] - 1,
                             "bounds_mm": probe["bounds"], "samples": probe["sample_count"]}
    return comparisons


def main():
    """@entry Use the Figure 16 traces and the published compression coupons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.experiment.read_text())
    if data["source"] != SOURCE:
        raise ValueError("expected the McCann et al. elliptical tube dataset")
    report = {}
    for name, traces in data["strain_curves"].items():
        case = data["cases"][name]
        expected = measured_slopes(case, dict(sorted(traces.items())))
        measurements = run_case(case, expected)
        report[name] = measurements
        errors = [abs(item["relative_error"]) for item in measurements.values()]
        print(f"{name}: mean gauge error {np.mean(errors):.2%}, maximum {max(errors):.2%}", flush=True)
    errors = [abs(item["relative_error"]) for group in report.values() for item in group.values()]
    args.output.write_text(json.dumps({"source": SOURCE, "figure": 16, "window": WINDOW,
                                      "measurement": "Vector strain gauge slopes vs the published nominal stress",
                                      "mean_absolute_relative_error": float(np.mean(errors)), "cases": report},
                                     indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

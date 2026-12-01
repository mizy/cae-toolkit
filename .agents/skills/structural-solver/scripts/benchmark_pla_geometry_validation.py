#!/usr/bin/env python3
"""Evaluate compression stiffness on held-out printed PLA+ tube geometries."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import nnls
from scipy.stats import spearmanr
import trimesh

from benchmark_pla_compression import DATASET, FIT_BOUNDS_N, experiment_replicate, run_grid


MESH_SIZE_MM = 9.0
REFINED_SIZE_MM = 3.0
BASE_VOLUME_MM3 = 50 * 50 * 2
AXIAL_DENSITY_G_PER_CM3 = 1.19


def measure_case(path, size, modulus, audit_path):
    """Keep a geometry and solver checkpoint so long benchmark runs can resume."""
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    config = {"stl_sha256": sha, "mesh_size_mm": size, "young_modulus_mpa": modulus}
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text())
        if audit["configuration"] == config:
            return audit
    start = perf_counter()
    surface = trimesh.load_mesh(path, process=True)
    if (not surface.is_volume or not np.allclose(surface.extents, [50, 82, 50], atol=1e-3)
            or surface.volume <= BASE_VOLUME_MM3):
        raise ValueError("expected one oriented nominal tube and base within the documented extents")
    refinement_reason = None
    try:
        stiffness = run_grid(path, size, modulus, 1)
    except RuntimeError as error:
        if size != MESH_SIZE_MM or "non-positive or non-finite Jacobian" not in str(error):
            raise
        refinement_reason = str(error)
        stiffness = run_grid(path, REFINED_SIZE_MM, modulus, 1)
    if stiffness["maximum_residual"] > 1e-8 or stiffness["maximum_force_balance_error"] > 1e-8:
        raise RuntimeError("the structural solve failed the numerical checks")
    audit = {"configuration": config, "stiffness": stiffness, "source_triangles": len(surface.faces),
             "tube_volume_mm3": float(surface.volume - BASE_VOLUME_MM3), "wall_seconds": perf_counter() - start}
    if refinement_reason is not None:
        audit["refinement_reason"] = refinement_reason
    pending = audit_path.with_suffix(".tmp")
    pending.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n")
    pending.replace(audit_path)
    return audit


def fit_predictions(cases, straight_scale, initial_modulus):
    calibration = [case for case in cases.values() if case["split"] == "calibration"]
    target = [case["experiment"]["stiffness_n_per_mm"] for case in calibration]
    elastic = [case["model"]["stiffness"]["stiffness_n_per_mm"] for case in calibration]
    material_scale = float(np.median(np.array(target) / elastic))
    mass_scale = float(np.median(np.array(target) / (np.array(elastic) * [case["mass_ratio"] for case in calibration])))
    measured_compliance = 1 / np.asarray(target)
    compliance_unit = median(measured_compliance)
    features = np.column_stack((1 / np.asarray(elastic), np.full(len(elastic), compliance_unit)))
    inverse_e_scale, fixture_factor = nnls(features / measured_compliance[:, None], np.ones(len(elastic)))[0]
    fixture_compliance = fixture_factor * compliance_unit
    constant = median(target)
    for case in cases.values():
        fe = case["model"]["stiffness"]["stiffness_n_per_mm"]
        case["predictions_n_per_mm"] = {"tensile_modulus": fe, "straight_tube_fit": fe * straight_scale,
                                        "calibration_median_without_geometry": constant,
                                        "corrugated_family_fit": fe * material_scale,
                                        "corrugated_family_and_mass_fit": fe * case["mass_ratio"] * mass_scale,
                                        "corrugated_family_and_series_fit": 1 / (inverse_e_scale / fe + fixture_compliance)}
    return {"straight_scale": straight_scale, "corrugated_family_scale": material_scale,
            "corrugated_family_effective_e_mpa": initial_modulus * material_scale,
            "corrugated_family_and_mass_scale": mass_scale,
            "corrugated_family_and_mass_effective_e_mpa": initial_modulus * mass_scale,
            "series_fit_inverse_modulus_scale": inverse_e_scale,
            "series_fit_effective_e_mpa": initial_modulus / inverse_e_scale if inverse_e_scale else None,
            "series_fit_extra_compliance_mm_per_n": fixture_compliance,
            "calibration_median_n_per_mm": constant}


def score_holdout(cases):
    holdout = [case for case in cases.values() if case["split"] == "holdout"]
    observed = np.array([case["experiment"]["stiffness_n_per_mm"] for case in holdout])
    results = {}
    for model in holdout[0]["predictions_n_per_mm"]:
        predicted = np.array([case["predictions_n_per_mm"][model] for case in holdout])
        relative = predicted / observed - 1
        ranking = spearmanr(observed, predicted).statistic if np.ptp(predicted) else None
        results[model] = {"mean_absolute_relative_error": float(np.abs(relative).mean()),
                          "median_signed_relative_error": float(np.median(relative)),
                          "maximum_absolute_relative_error": float(np.abs(relative).max()),
                          "spearman": ranking}
    return results


def main():
    """@entry Run every numbered geometry and score the fixed holdout split."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True, help="straight-tube and nominal compression benchmark")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepared = json.loads(args.experiment.read_text())
    baseline = json.loads(args.baseline.read_text())
    if prepared["source"] != DATASET or baseline["dataset"] != DATASET:
        raise ValueError("expected the version 4 compression dataset and its straight-tube benchmark")
    modulus = baseline["material"]["young_modulus_mpa"]
    output = args.output_dir.resolve()
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    records, failures = {}, {}
    for name, case in prepared["cases"].items():
        try:
            experiment = experiment_replicate(case["curve"])
            model = measure_case(args.source_dir / f"{name}.STL", MESH_SIZE_MM, modulus, checkpoints / f"{name}.json")
            mass_ratio = case["printed_mass_g"] / (model["tube_volume_mm3"] / 1000 * AXIAL_DENSITY_G_PER_CM3)
        except (OSError, ValueError, RuntimeError) as error:
            failures[name] = str(error)
            print(f"{name}: {error}", flush=True)
            continue
        records[name] = {"split": case["split"], "dimensions": case["dimensions"], "printed_mass_g": case["printed_mass_g"],
                         "mass_ratio": mass_ratio, "experiment": experiment, "model": model}
        print(f"{name}: {model['stiffness']['stiffness_n_per_mm']:.0f} N/mm, {model['wall_seconds']:.1f} s", flush=True)
    if failures:
        (output / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
        raise RuntimeError("repair the failed input or numerical cases before scoring the split")
    old_e = baseline["comparison"]["compression_effective_modulus_from_straight_tube_mpa"]
    straight_scale = old_e / modulus
    fit = fit_predictions(records, straight_scale, modulus)
    sensitivity = []
    for window in ((750, 2500), (1000, 2750)):
        alternative = {name: {**record, "experiment": experiment_replicate(prepared["cases"][name]["curve"], window)}
                       for name, record in records.items()}
        alternate_fit = fit_predictions(alternative, straight_scale, modulus)
        sensitivity.append({"force_window_n": window, "fit": alternate_fit, "holdout": score_holdout(alternative)})
    refinement = {}
    for name in prepared["calibration_sequence"][:4]:
        finer = measure_case(args.source_dir / f"{name}.STL", REFINED_SIZE_MM, modulus,
                             checkpoints / f"{name}-refined.json")["stiffness"]
        original = records[name]["model"]["stiffness"]
        relative_change = finer["stiffness_n_per_mm"] / original["stiffness_n_per_mm"] - 1
        refinement[name] = {"mesh_size_mm": REFINED_SIZE_MM, "nodes": finer["nodes"],
                            "relative_stiffness_change": relative_change}
        print(f"{name}: 3 mm stiffness change {relative_change:+.3%}", flush=True)
    nominal_fe = baseline["grids"]["N-SCMC"][-1]["stiffness_n_per_mm"]
    nominal_measured = baseline["comparison"]["experimental_median_stiffness_n_per_mm"]["N-SCMC"]
    nominal_prediction = nominal_fe * fit["corrugated_family_scale"]
    nominal_check = {"experiment_n_per_mm": nominal_measured,
                     "family_prediction_n_per_mm": nominal_prediction,
                     "family_relative_error": nominal_prediction / nominal_measured - 1}
    result = {"dataset": DATASET, "force_window_n": FIT_BOUNDS_N, "split_rule": prepared["split_rule"],
              "calibration_sequence": prepared["calibration_sequence"],
              "held_out_count": sum(case["split"] == "holdout" for case in records.values()),
              "printed_mass_basis": "measured net mass divided by nominal STL tube mass, excluding the 5000 mm³ base",
              "fit": fit, "holdout": score_holdout(records), "force_window_sensitivity": sensitivity,
              "refinement": refinement, "nominal_n_scmc_check": nominal_check, "cases": records}
    path = output / "benchmark.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "failures.json").unlink(missing_ok=True)
    print(path)


if __name__ == "__main__":
    main()

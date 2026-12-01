#!/usr/bin/env python3
"""Compare fast axial resistance estimates with 24 published printed tubes."""
from __future__ import annotations

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from benchmark_elliptical_tube_transfer import MODULI_MPA, POISSON, SOURCE, section_area
from elliptical_resistance import equivalent_diameter_critical_stress_mpa, section_resistance_n


DESIGN_SOURCE = "https://doi.org/10.1016/j.engstruct.2015.12.020"
# Along the tube axis, Tables 5 and 6. Effective strengths come from Table 9.
AXIAL_MODULI_MPA = {**MODULI_MPA, "ABS": 1506.}
AXIAL_POISSON = {"PLA1": POISSON, "PLA2": POISSON, "ABS": .332}
CIRCUMFERENTIAL_MODULI_MPA = {"PLA1": 2607., "PLA2": 2651., "ABS": 1239.}
EFFECTIVE_STRENGTH_MPA = {"PLA1": 67.7, "PLA2": 69.6, "ABS": 37.8}
WALL_IMPERFECTION = .05


def predict(dimensions, area, modulus, nu, strength):
    """Evaluate the measured-section models without using the recorded peaks."""
    critical = equivalent_diameter_critical_stress_mpa(*dimensions, modulus, nu)
    aspect = dimensions[0] / dimensions[1]
    elastic = area * critical
    crushing = area * strength
    design = section_resistance_n(area, aspect, critical, strength, WALL_IMPERFECTION)
    return critical, {"elastic": elastic, "material": crushing, "elastic_material_cap": min(elastic, crushing),
                      "design_2016": design}


def evaluate(case):
    batch = case["batch"]
    dimensions = case["measured_mm"]
    area = case["midline_perimeter_mm"] * dimensions[2]
    aspect = dimensions[0] / dimensions[1]
    modulus, nu = AXIAL_MODULI_MPA[batch], AXIAL_POISSON[batch]
    strength = EFFECTIVE_STRENGTH_MPA[batch]
    critical, predictions = predict(dimensions, area, modulus, nu, strength)
    table_area = case["table_area_mm2"]
    solid_area = section_area(dimensions)
    reference_area = case["published_peak_n"] / case["published_ultimate_stress_mpa"]
    table_critical = case["published_critical_stress_mpa"]
    reference_design = case["published_design_load_n"]
    return {
        **case, "aspect_ratio": aspect, "axial_coupon_modulus_mpa": modulus, "poisson_ratio": nu,
        "effective_compression_strength_mpa": strength, "midline_area_mm2": area,
        "uniform_offset_area_mm2": solid_area, "area_implied_by_published_peak_and_stress_mm2": reference_area,
        "critical_stress_mpa": critical,
        "table_implied_modulus_mpa_at_axial_poisson_ratio": modulus * table_critical / critical,
        "predictions_n": {
            **predictions, "published_design": reference_design,
            "geometry_only_elastic_material_cap": predictions["elastic_material_cap"] * solid_area / area,
            "geometry_only_design_2016": predictions["design_2016"] * solid_area / area,
        },
        "sensitivity_n": {
            "design_with_table_area": predictions["design_2016"] * table_area / area,
            "design_with_uniform_offset_area": predictions["design_2016"] * solid_area / area,
            "design_with_table_critical_stress": section_resistance_n(area, aspect, table_critical, strength,
                                                                    WALL_IMPERFECTION),
            "design_with_circumferential_modulus": predict(dimensions, area, CIRCUMFERENTIAL_MODULI_MPA[batch],
                                                          nu, strength)[1]["design_2016"],
            "design_by_relative_imperfection": {
                str(amp): section_resistance_n(area, aspect, critical, strength, amp)
                for amp in (0., .05, .10, .20)
            },
        },
    }


def assess_predictions(rows, key):
    errors = [row["predictions_n"][key] / row["published_peak_n"] - 1 for row in rows]
    return {"count": len(errors), "mean_relative_error": mean(errors),
            "mean_absolute_relative_error": mean(map(abs, errors)),
            "median_absolute_relative_error": median(map(abs, errors)),
            "overpredicted_cases": sum(error > 0 for error in errors),
            "min_relative_error": min(errors), "max_relative_error": max(errors)}


def audit_published_tables(rows):
    area_keys = ("table_area_mm2", "midline_area_mm2", "uniform_offset_area_mm2")
    areas = {}
    for key in area_keys:
        errors = {name: row[key] / row["area_implied_by_published_peak_and_stress_mm2"] - 1
                  for name, row in rows.items()}
        worst = max(errors, key=lambda name: abs(errors[name]))
        areas[key] = {"worst_specimen": worst, "relative_area_difference": errors[worst]}
    replay_errors = [row["sensitivity_n"]["design_with_table_critical_stress"] / row["published_design_load_n"] - 1
                     for row in rows.values()]
    below_formula_limit = {}
    for name, row in rows.items():
        strength = row["effective_compression_strength_mpa"]
        slenderness = sqrt(strength / row["published_critical_stress_mpa"])
        # Eq. 14 cannot exceed sqrt(0.62 / 0.4). Above that value Eq. 19
        # applies for every alpha, and its algebraic lower limit is at alpha=0.
        if slenderness < sqrt(.62 / .4):
            continue
        ratio = row["aspect_ratio"]
        lower_rho = (1 - ratio**-.5) / slenderness + (.09 / ratio - .09) / slenderness**2
        lower_load = row["midline_area_mm2"] * strength * lower_rho
        if row["published_design_load_n"] < lower_load:
            below_formula_limit[name] = {"formula_lower_limit_n": lower_load,
                                         "published_design_n": row["published_design_load_n"],
                                         "measured_ultimate_n": row["published_peak_n"]}
    return {"areas_compared_with_peak_divided_by_reported_stress": areas,
            "replayed_design_relative_differences": [min(replay_errors), max(replay_errors)],
            "reported_design_below_algebraic_limit": below_formula_limit}


def holdout_calibration(rows, group):
    """Fit one resistance factor on the PLA specimens outside each held-out group."""
    key = "geometry_only_elastic_material_cap"
    groups = {}
    for name, row in rows.items():
        groups.setdefault(group(row), []).append(name)
    estimates = []
    folds = {}
    for label, testing in groups.items():
        training = [name for name in rows if name not in testing]
        factor = median(rows[name]["published_peak_n"] / rows[name]["predictions_n"][key] for name in training)
        fold = []
        for name in testing:
            row = rows[name]
            fold.append({"published_peak_n": row["published_peak_n"],
                         "predictions_n": {"calibrated": factor * row["predictions_n"][key]}})
        folds[label] = {"training": training, "held_out": testing, "resistance_factor": factor,
                        "scores": assess_predictions(fold, "calibrated"),
                        "estimated_n": {name: row["predictions_n"]["calibrated"]
                                        for name, row in zip(testing, fold, strict=True)}}
        estimates.extend(fold)
    return {"folds": folds, "scores": assess_predictions(estimates, "calibrated")}


def add_finite_element_comparison(rows, directory, reference):
    baseline = json.loads((directory / "benchmark.json").read_text())
    if baseline["source_pdf_sha256"] != reference["pdf_sha256"] or baseline["source"] != SOURCE:
        raise ValueError("buckling and compression benchmarks must refer to the same experiment")
    refinement = {}
    refined_path = directory / "refinement.json"
    if refined_path.is_file():
        audit = json.loads(refined_path.read_text())
        if audit["source"] != SOURCE or not audit["cases"].keys() <= baseline["tubes"].keys():
            raise ValueError("buckling refinement has inconsistent experiment identifiers")
        refinement = audit["cases"]

    selected = []
    for name, tube in baseline["tubes"].items():
        row = rows[name]
        if tube["measured_dimensions_mm"] != row["measured_mm"] or tube["published_peak_n"] != row["published_peak_n"]:
            raise ValueError(f"geometry or measured peak differs for {name}")
        solution = refinement.get(name, tube["axial_only_upper_platen"]["fine"])
        load = solution["critical_loads_n"][0]
        area = row["midline_area_mm2"]
        corrected = section_resistance_n(area, row["aspect_ratio"], load / area,
                                         row["effective_compression_strength_mpa"], WALL_IMPERFECTION)
        row["predictions_n"].update({"t10_first_elastic_mode": load, "design_2016_with_t10": corrected})
        row["t10_buckling"] = {"elements": solution["elements"],
                              "solve_seconds": solution["solve_seconds"]}
        selected.append(row)
    return {name: assess_predictions(selected, name) for name in
            ("t10_first_elastic_mode", "design_2016_with_t10", "design_2016", "published_design",
             "elastic", "elastic_material_cap")}


def time_predictions(rows):
    inputs = [
        (row["measured_mm"], row["axial_coupon_modulus_mpa"], row["poisson_ratio"],
         row["effective_compression_strength_mpa"])
        for row in rows
    ]
    sweeps = 1000
    times = []
    for _ in range(5):
        start = perf_counter()
        for _ in range(sweeps):
            for dimensions, modulus, poisson, strength in inputs:
                predict(dimensions, section_area(dimensions), modulus, poisson, strength)
        times.append((perf_counter() - start) / sweeps)
    return {"sample_count": len(inputs), "repetitions_per_trial": sweeps, "trial_count": len(times),
            "includes_area_from_ellipse_dimensions": True, "median_seconds_per_set": median(times),
            "median_seconds_per_specimen": median(times) / len(inputs)}


def plot_predictions(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (loads, errors) = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained",
                                       gridspec_kw={"width_ratios": [1, 1.25]})
    batches = {"PLA1": ("#26778B", "o"), "PLA2": ("#695993", "^"), "ABS": ("#C27640", "s")}
    for batch, (color, marker) in batches.items():
        group = [row for row in rows.values() if row["batch"] == batch]
        exp = [row["published_peak_n"] / 1000 for row in group]
        pred = [row["predictions_n"]["design_2016"] / 1000 for row in group]
        loads.scatter(exp, pred, c=color, marker=marker, s=38, label=batch, zorder=3)
    loads.plot([.5, 55], [.5, 55], color="#777777", ls="--", lw=1)
    worst = rows["EHS21"]
    loads.annotate("EHS21", (worst["published_peak_n"] / 1000, worst["predictions_n"]["design_2016"] / 1000),
                   xytext=(7, 5), textcoords="offset points", fontsize=9)
    loads.set(xlabel="Measured ultimate load (kN)", ylabel="Estimated design resistance (kN)",
              xscale="log", yscale="log", xlim=(.5, 55), ylim=(.5, 55))
    loads.legend(loc="lower right", frameon=False)
    loads.set_title("Effective-area estimate", loc="left")

    residuals = [100 * (row["predictions_n"]["design_2016"] / row["published_peak_n"] - 1)
                 for row in rows.values()]
    bars = errors.bar(list(rows), residuals, color=[batches[row["batch"]][0] for row in rows.values()])
    errors.axhline(0, color="#777777", lw=1)
    errors.set(ylabel="Estimated vs measured load (%)")
    errors.tick_params(axis="x", rotation=90, labelsize=7)
    errors.set_title("Relative differences by specimen", loc="left")
    labels = [f"{error:+.0f}%" if name == "EHS21" else "" for name, error in zip(rows, residuals, strict=True)]
    errors.bar_label(bars, labels=labels, padding=3, fontsize=8)
    errors.margins(y=.12)
    for axis in (loads, errors):
        axis.grid(axis="y", alpha=.23)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    """@entry Benchmark mesh-free resistance and compare available T10 calculations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--buckling-dir", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    if reference["source"] != SOURCE or reference["cases"].keys() != {f"EHS{i:02d}" for i in range(1, 25)}:
        raise ValueError("expected the 24 McCann et al. Table 7 and 8 specimen records")
    rows = {name: evaluate(case) for name, case in sorted(reference["cases"].items())}
    groups = {"all": list(rows.values()),
              "PLA": [row for row in rows.values() if row["batch"].startswith("PLA")],
              **{batch: [row for row in rows.values() if row["batch"] == batch]
                 for batch in AXIAL_MODULI_MPA}}
    methods = next(iter(rows.values()))["predictions_n"].keys()
    scores = {group: {method: assess_predictions(cases, method) for method in methods}
              for group, cases in groups.items()}
    pla = {name: row for name, row in rows.items() if row["batch"].startswith("PLA")}
    holdout = {
        "base_model": "geometry_only_elastic_material_cap",
        "leave_print_batch_out": holdout_calibration(pla, lambda row: row["batch"]),
        "leave_nominal_aspect_ratio_out": holdout_calibration(
            pla, lambda row: f"{row['nominal_mm'][0] / row['nominal_mm'][1]:g}"
        ),
    }
    result = {"source": SOURCE, "source_pdf_sha256": reference["pdf_sha256"],
              "design_method_source": DESIGN_SOURCE, "relative_imperfection_assumption": WALL_IMPERFECTION,
              "prediction_timing": time_predictions(list(rows.values())), "scores": scores,
              "published_table_audit": audit_published_tables(rows), "pla_holdout_calibration": holdout,
              "specimens": rows}
    if args.buckling_dir is not None:
        result["matched_t10_scores"] = add_finite_element_comparison(rows, args.buckling_dir, reference)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = args.output_dir / "benchmark.json"
    report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_predictions(rows, args.output_dir / "comparison.png")
    print(report)


if __name__ == "__main__":
    main()

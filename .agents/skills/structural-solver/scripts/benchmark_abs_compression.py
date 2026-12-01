#!/usr/bin/env python3
"""Compare ABS platen stiffness, elastic buckling, and measured softening."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmark_elliptical_buckling import compress, outer_mode
from benchmark_elliptical_platen_contact import GAPS_MM, linear_solid, seating_sweep
from benchmark_elliptical_resistance import AXIAL_MODULI_MPA, AXIAL_POISSON, CIRCUMFERENTIAL_MODULI_MPA
from benchmark_elliptical_tube_transfer import SOURCE, loading_stiffness, sweep_tube
from benchmark_elliptical_wall_variation import END_PROFILES, calibrated_end_profile, required_midspan_loss


CASES = tuple(f"EHS{i}" for i in range(18, 25))
GRID = {"coarse": (48, 20), "mid": (72, 28), "fine": (112, 40), "audit": (160, 56)}
WINDOWS = {"early": (.20, .40), "middle": (.35, .55), "late": (.65, .85)}
FINE_GRID_CASES = ("EHS21", "EHS22", "EHS23")
E_MPA = AXIAL_MODULI_MPA["ABS"]
POISSON = AXIAL_POISSON["ABS"]
OUTLIER_GAPS_MM = GAPS_MM + (1., 2., 4.)


def trace_stiffness(trace, window, mm_per_pixel):
    fit = loading_stiffness(trace, window)
    force = np.asarray(trace["force_n"])
    travel = np.asarray(trace["platen_displacement_mm"])
    peak = np.argmax(force) + 1
    rising, first = np.unique(np.maximum.accumulate(force[:peak]), return_index=True)
    wanted = np.asarray(window) * trace["published_peak_n"]
    low = max(0, np.searchsorted(rising, wanted[0], side="right") - 1)
    high = np.searchsorted(rising, wanted[1])
    used = travel[first[low]:first[high] + 1]
    gap = float(np.max(np.diff(used)) / mm_per_pixel)
    # A larger missing stretch can be an overlap with another printed stroke.
    # Keep the value for inspection and leave it out of cross-specimen fits.
    return {**fit, "max_pixel_gap": gap, "covered": gap <= 4 + 1e-8,
            "force_interval_n": wanted.tolist(), "travel_mm": np.interp(wanted, rising, travel[first]).tolist()}


def measured_windows(name, experiment):
    variants = experiment["trace_variants"]
    result = {}
    for label, window in WINDOWS.items():
        fits = {key: trace_stiffness(traces[name], window, experiment["mm_per_pixel"])
                for key, traces in variants.items()}
        values = [row["stiffness_n_per_mm"] for row in fits.values() if row["covered"]]
        result[label] = {**fits["nominal"], "mask_variant_stiffness_range_n_per_mm": [min(values), max(values)]
                         if values else None, "mask_variants": fits}
    return result


def elastic_case(cases, name, level, library, *, profile=None, axial_fractions=None):
    dims = cases[name]["measured_mm"]
    sectors, layers = GRID[level]
    start = perf_counter()
    mesh, area = sweep_tube(dims, sectors, layers, wall_profile=profile, axial_fractions=axial_fractions)
    mesh_s = perf_counter() - start
    solution, modes = compress(mesh, E_MPA, POISSON, False, accelerate_library=library)
    location, _ = outer_mode(mesh, modes[0], dims, sectors, layers)
    return {**solution, "grid": [sectors, layers], "mesh_seconds": mesh_s, "section_area_mm2": area,
            "axial_fractions": np.asarray(axial_fractions).tolist() if axial_fractions is not None else None,
            "stiffness_n_per_mm": solution["preload_n"] / solution["preload_mm"],
            "first_mode_peak": location}


def measure_all(cases, experiment, library):
    result = {}
    for name, case in cases.items():
        levels = ("coarse", "mid", "fine") if name in FINE_GRID_CASES else ("coarse", "mid")
        if name == "EHS21":
            levels += ("audit",)
        fe = {level: elastic_case(cases, name, level, library) for level in levels}
        observed = measured_windows(name, experiment)
        best = fe[levels[-1]]
        stiffness = best["stiffness_n_per_mm"]
        critical = best["critical_loads_n"][0]
        result[name] = {
            "geometry": case, "windows": observed, "elastic_mesh_levels": fe, "comparison_level": levels[-1],
            "critical_load_to_peak_ratio": critical / case["published_peak_n"],
            "late_to_early_measured_stiffness_ratio": (
                observed["late"]["stiffness_n_per_mm"] / observed["early"]["stiffness_n_per_mm"]
                if observed["early"]["covered"] and observed["late"]["covered"] else None
            ),
            "softened_stiffness_scaling": {
                key: {"effective_axial_mpa": row["stiffness_n_per_mm"] / stiffness * E_MPA,
                      "scaled_first_elastic_load_n": row["stiffness_n_per_mm"] / stiffness * critical}
                for key, row in observed.items() if row["covered"]
            },
            "lower_coupon_modulus_load_n": critical * CIRCUMFERENTIAL_MODULI_MPA["ABS"] / E_MPA,
        }
        print(f"{name}: {levels[-1]} stiffness {stiffness:.0f} N/mm, first elastic load {critical:.0f} N",
              flush=True)
    return result


def common_fixture(rows):
    """Fit common extra compliance on the other traces and hold EHS21 out."""
    key = "early"
    target = "EHS21"
    flat = {name: row["elastic_mesh_levels"][row["comparison_level"]]["stiffness_n_per_mm"]
            for name, row in rows.items()}
    training = {name: 1 / row["windows"][key]["stiffness_n_per_mm"] - 1 / flat[name]
                for name, row in rows.items() if name != target and row["windows"][key]["covered"]}
    compliance = max(0., median(training.values()))
    measured = rows[target]["windows"][key]["stiffness_n_per_mm"]
    predicted = 1 / (1 / flat[target] + compliance)
    return {"window": key, "training_compliance_mm_per_n": training, "fitted_compliance_mm_per_n": compliance,
            "held_out_specimen": target, "held_out_measured_stiffness_n_per_mm": measured,
            "held_out_predicted_stiffness_n_per_mm": predicted,
            "compliance_required_by_held_out_case_mm_per_n": 1 / measured - 1 / flat[target]}


def contact_cases(cases, results):
    """Test two ramp directions across the low- and higher-load windows."""
    comparison = {}
    for name in ("EHS21", "EHS22"):
        case = cases[name]
        mesh, _ = sweep_tube(case["measured_mm"], *GRID["mid"])
        kernel, _, top, _, setup_seconds = linear_solid(mesh, E_MPA, POISSON)
        rigid = results[name]["elastic_mesh_levels"]["mid"]["stiffness_n_per_mm"]
        span = (WINDOWS["early"][0], WINDOWS["late"][1])
        flat = seating_sweep(kernel, np.zeros(len(top)), case, rigid, window=span)
        if abs(flat["window_stiffness_n_per_mm"] / rigid - 1) > 1e-7:
            raise RuntimeError("flat platen response failed its T10 stiffness check")
        response = {}
        gaps = OUTLIER_GAPS_MM if name == "EHS21" else GAPS_MM
        for axis, positions in zip(("major", "minor"), mesh.nodes[top, :2].T, strict=True):
            ramp = (positions - positions.min()) / np.ptp(positions)
            response[axis] = {}
            for gap in gaps:
                curve = seating_sweep(kernel, gap * ramp, case, rigid, window=span)
                curve["stiffness_by_force_window_n_per_mm"] = {
                    label: loading_stiffness(curve, window)["stiffness_n_per_mm"]
                    for label, window in WINDOWS.items()
                }
                response[axis][f"{gap:g}"] = curve
        comparison[name] = {"prep_seconds": setup_seconds, "tested_gap_ranges_mm": gaps,
                            "flat": flat, "tilt": response}
        print(f"{name}: completed unilateral seating sweeps", flush=True)
    return comparison


def wall_sensitivity(cases, results, library):
    """Check end-wall COV scenarios and a conditional smooth midspan loss for EHS21."""
    name = "EHS21"
    case = cases[name]
    mean = case["measured_mm"][2]
    cov = case["wall_thickness_cov_percent"] / 100
    measured = results[name]["windows"]["early"]["stiffness_n_per_mm"]
    uniform = results[name]["elastic_mesh_levels"]["mid"]["stiffness_n_per_mm"]
    scenarios = {}
    for label, function in END_PROFILES.items():
        wall = calibrated_end_profile(function, mean, cov)
        scenarios[label] = elastic_case(cases, name, "mid", library, profile=wall)
        print(f"{name}: ran wall scenario {label}", flush=True)
    depth = required_midspan_loss(case["measured_mm"], measured / uniform)

    def thinning(z, angle):
        return mean * (1 - depth * np.sin(np.pi * z)**2)

    inverse = elastic_case(cases, name, "mid", library, profile=thinning)
    return {"reference_level": "mid", "end_profile_cases": scenarios,
            "inverse_midspan": {"center_thickness_mm": mean * (1 - depth), "relative_loss": depth,
                                "fit_window": "early", **inverse}}


def refine_wall_cases(cases, sensitivity, library):
    """Resolve the thin midspan and verify the most adverse end-wall scenario."""
    name = "EHS21"
    data = cases[name]
    mean = data["measured_mm"][2]
    depth = sensitivity["inverse_midspan"]["relative_loss"]

    def thinning(z, angle):
        return mean * (1 - depth * np.sin(np.pi * z)**2)

    result = {}
    for level in ("fine", "audit"):
        layers = GRID[level][1]
        fractions = np.interp(np.linspace(0, 1, layers + 1), [0., .2, .8, 1.], [0., .38, .62, 1.])
        result[level] = elastic_case(cases, name, level, library, profile=thinning, axial_fractions=fractions)
        print(f"{name}: refined the inverse wall on a midspan-focused {level} grid", flush=True)

    scenarios = sensitivity["end_profile_cases"]
    weakest = min(scenarios, key=lambda label: scenarios[label]["critical_loads_n"][0])
    cov = data["wall_thickness_cov_percent"] / 100
    wall = calibrated_end_profile(END_PROFILES[weakest], mean, cov)
    end_case = elastic_case(cases, name, "fine", library, profile=wall)
    return {"inverse_midspan": result, "weakest_end_case": {"name": weakest, **end_case}}


def plot_comparison(experiment, cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (stiffness, detail) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    x = np.arange(len(cases))
    for label, shift, color in (("early", -.13, "#236980"), ("late", .13, "#A5532A")):
        ratios = []
        for row in cases.values():
            fit = row["windows"][label]
            k = row["elastic_mesh_levels"][row["comparison_level"]]["stiffness_n_per_mm"]
            ratios.append(fit["stiffness_n_per_mm"] / k if fit["covered"] else np.nan)
        low, high = WINDOWS[label]
        stiffness.bar(x + shift, ratios, width=.23, color=color, label=f"{low:.0%}–{high:.0%} of peak")
    stiffness.axhline(1, color="#616161", lw=1, ls="--")
    stiffness.set(ylabel="Measured / uniform T10 stiffness", xticks=x, xticklabels=list(cases), ylim=(0, 1.16))
    stiffness.tick_params(axis="x", rotation=40)
    stiffness.set_title("Pre-peak stiffness across specimens", loc="left")
    stiffness.legend(loc="upper left", frameon=False, fontsize=8, ncol=2)

    row = cases["EHS21"]
    trace = experiment["trace_variants"]["nominal"]["EHS21"]
    detail.plot(trace["platen_displacement_mm"], np.array(trace["force_n"]) / 1000, color="#3E775D",
                lw=1.8, label="Measured")
    k = row["elastic_mesh_levels"][row["comparison_level"]]["stiffness_n_per_mm"]
    xmax = trace["platen_displacement_mm"][np.argmax(trace["force_n"])]
    detail.plot([0, xmax], [0, xmax * k / 1000], ls="--", lw=1.2, color="#565C67", label="Uniform T10 stiffness")
    for label, color in (("early", "#236980"), ("late", "#A5532A")):
        fit = row["windows"][label]
        detail.axvspan(*fit["travel_mm"], color=color, alpha=.12)
    detail.set(xlabel="Platen shortening (mm)", ylabel="Axial force (kN)", xlim=(0, xmax), ylim=(0, .75))
    detail.set_title("EHS21 before the first peak", loc="left")
    detail.legend(loc="upper right", frameon=False, fontsize=8)
    for axis in (stiffness, detail):
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    """@entry Test a curve-derived ABS outlier against controlled elastic simulations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    experiment = json.loads(args.experiment.read_text())
    if (reference["source"] != SOURCE or experiment["source"] != SOURCE
            or reference["pdf_sha256"] != experiment["source_pdf_sha256"]):
        raise ValueError("ABS curves and geometry must come from the same experiment")
    cases = {name: reference["cases"][name] for name in CASES}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    observed = measure_all(cases, experiment, args.accelerate_library)
    result = {"source": SOURCE, "source_pdf_sha256": reference["pdf_sha256"], "force_windows": WINDOWS,
              "geometry_fixture_model": "Uniform wall, fixed bottom and axial displacement at upper platen",
              "compression_coupon_modulus_mpa": E_MPA, "poisson_ratio": POISSON,
              "cases": observed, "common_fixture": common_fixture(observed)}
    result["platen_seating"] = contact_cases(cases, observed)
    result["wall_sensitivity"] = wall_sensitivity(cases, observed, args.accelerate_library)
    result["wall_sensitivity"]["refinement"] = refine_wall_cases(cases, result["wall_sensitivity"],
                                                                  args.accelerate_library)
    path = args.output_dir / "benchmark.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_comparison(experiment, observed, args.output_dir / "comparison.png")
    print(path)


if __name__ == "__main__":
    main()

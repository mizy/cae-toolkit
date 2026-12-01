#!/usr/bin/env python3
"""Fit common compression compliance below 600 N and hold out a lattice geometry."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog, nnls

from benchmark_pla_lattice_compression import FORCE_WINDOWS, SHAPES, SHORTENING_MM, read_compression, solve_native_platen_mesh
from benchmark_pla_lattice_transfer import DATASET


FORCE_N = np.arange(250., 801., 25.)
TRAIN_LIMIT_N = 600.
SEATING_FORCE_SCALES_N = np.geomspace(15., 1500., 101)


def fit_series(force_increment, residual_curves, *, seating):
    """Fit nonnegative linear travel and a saturating travel term to training residuals."""
    target = np.asarray(residual_curves).mean(axis=0)
    if target.shape != force_increment.shape or not np.isfinite(target).all():
        raise ValueError("the training curves and force increments must align")
    start = perf_counter()
    baseline, objective = nnls(force_increment[:, None], target)
    result = {"linear_mm_per_n": float(baseline[0]), "seating_amplitude_mm": 0., "seating_force_n": None}
    if seating:
        for scale in SEATING_FORCE_SCALES_N:
            basis = np.column_stack((force_increment, -np.expm1(-force_increment / scale)))
            coefficients, error = nnls(basis, target)
            if error < objective:
                objective = error
                result = {"linear_mm_per_n": float(coefficients[0]), "seating_amplitude_mm": float(coefficients[1]),
                          "seating_force_n": float(scale)}
    result["fit_seconds"] = perf_counter() - start
    return result


def predicted_travel(force_increment, stiffness, model):
    travel = force_increment * (1. / stiffness + model["linear_mm_per_n"])
    if model["seating_force_n"] is not None:
        travel -= model["seating_amplitude_mm"] * np.expm1(-force_increment / model["seating_force_n"])
    return travel


def evaluate_curve(forces, measured, prediction):
    mask = forces > TRAIN_LIMIT_N
    delta = prediction[None, mask] - measured[:, mask]
    boundary = int(np.flatnonzero(forces == TRAIN_LIMIT_N)[0])
    interval = forces[-1] - forces[boundary]
    measured_increment = measured[:, -1] - measured[:, boundary]
    predicted_increment = float(prediction[-1] - prediction[boundary])
    if np.any(measured_increment <= 0.) or predicted_increment <= 0.:
        raise ValueError("the held-out curve must rise through the stiffness interval")
    observed_stiffness = interval / measured_increment
    predicted_stiffness = interval / predicted_increment
    return {
        "high_force_rmse_mm": float(np.sqrt(np.mean(delta**2))),
        "high_force_max_abs_error_mm": float(np.max(np.abs(delta))),
        "predicted_800_n_travel_mm": float(prediction[-1]),
        "measured_median_800_n_travel_mm": float(np.median(measured[:, -1])),
        "relative_800_n_error_to_median": float(prediction[-1] / np.median(measured[:, -1]) - 1.),
        "predicted_600_to_800_n_stiffness": predicted_stiffness,
        "measured_median_600_to_800_n_stiffness": float(np.median(observed_stiffness)),
        "relative_stiffness_error_to_median": float(predicted_stiffness / np.median(observed_stiffness) - 1.),
    }


def compare_curves(forces, displacement, stiffness):
    increment = forces - forces[0]
    learning = forces <= TRAIN_LIMIT_N
    out = {}
    for held_out in SHAPES:
        train_names = [name for name in SHAPES if name != held_out]
        residuals = np.concatenate([
            displacement[name][:, learning] - increment[learning] / stiffness[name] for name in train_names
        ])
        methods = {
            "coupon_only": {"linear_mm_per_n": 0., "seating_amplitude_mm": 0.,
                            "seating_force_n": None, "fit_seconds": 0.},
            "constant_series": fit_series(increment[learning], residuals, seating=False),
            "load_dependent_series": fit_series(increment[learning], residuals, seating=True),
        }
        results = {}
        for name, model in methods.items():
            estimate = predicted_travel(increment, stiffness[held_out], model)
            results[name] = {
                "fit": model, "predicted_travel_mm": estimate.tolist(),
                "held_out": evaluate_curve(forces, displacement[held_out], estimate),
                "high_force_only_holdouts": {
                    n: evaluate_curve(forces, displacement[n], predicted_travel(increment, stiffness[n], model))
                    for n in train_names
                },
            }
        out[held_out] = {"training_geometries": train_names, "models": results}
    return out


def compliance_intervals(forces, displacement, stiffness):
    """Check whether a shared compliance can meet every measured specimen interval."""
    ideal = 1000. / np.array([stiffness[name] for name in SHAPES])
    result = {}
    for low_n, high_n in FORCE_WINDOWS:
        a = int(np.flatnonzero(forces == low_n)[0])
        b = int(np.flatnonzero(forces == high_n)[0])
        measured = np.array([
            (displacement[name][:, b] - displacement[name][:, a]) * 1000. / (high_n - low_n)
            for name in SHAPES
        ])
        low, high = measured.min(axis=1), measured.max(axis=1)
        minimum = max(0., float((low - ideal).max()))
        maximum = float((high - ideal).min())

        # Use micrometers per newton in the LP to keep the constraint coefficients well scaled.
        # Allow a shared modulus scale, a nonnegative common series term and a relative interval expansion.
        ones = np.ones(len(ideal))
        upper_rows = np.column_stack((ideal, ones, -high))
        lower_rows = np.column_stack((-ideal, -ones, -low))
        feasibility = linprog([0., 0., 1.], A_ub=np.vstack((upper_rows, lower_rows)),
                              b_ub=np.r_[high, -low], bounds=(0., None), method="highs")
        if not feasibility.success:
            raise RuntimeError("the compression interval feasibility problem could not be solved")
        scale, series, slack = feasibility.x
        peer_low = max(0., float((low[:2] - ideal[:2]).max()))
        peer_high = float((high[:2] - ideal[:2]).min())
        target = None
        if peer_low <= peer_high < low[2]:
            target = [float(1000. / (high[2] - peer_low)), float(1000. / (low[2] - peer_high))]
        result[f"{low_n:g}–{high_n:g} N"] = {
            "apparent_series_compliance_um_per_n": {
                name: [float(low[i] - ideal[i]), float(high[i] - ideal[i])] for i, name in enumerate(SHAPES)
            },
            "coupon_based_common_series_intersection_um_per_n": [minimum, maximum] if minimum <= maximum else None,
            "minimum_relative_interval_expansion_with_shared_modulus": float(slack),
            "material_scale_at_minimum_expansion": float(scale),
            "series_um_per_n_at_minimum_expansion": float(series),
            "ara_stiffness_range_compatible_with_cubic_bcc_coupon_series_n_per_mm": target,
        }
    return result


def refine_ara_reference(variant, axis, modulus, *, mesh_output=None):
    """Check one nested compression mesh at the same prescribed platen travel."""
    import pyvista as pv
    import trimesh

    from benchmark_ara_compression_geometry import check_tetrahedra
    from benchmark_pla_ara_refinement import recovered_stress_indicator
    from benchmark_pla_lattice_nested import refine_nested, strain_energy_by_element

    surface_path = Path(variant["surface"])
    if sha256(surface_path.read_bytes()).hexdigest() != variant["surface_sha256"]:
        raise ValueError("the reconstructed ARA surface changed since the reference calculation")
    stored = pv.read(surface_path)
    shell = trimesh.Trimesh(vertices=stored.points, faces=stored.faces.reshape(-1, 4)[:, 1:], process=False)
    quality, mesh = check_tetrahedra(shell)
    if not quality["passed_t10_preflight"]:
        raise ValueError("the ARA parent mesh failed T10 preflight")
    displacement = {}
    parent = solve_native_platen_mesh(mesh, axis, modulus, displacement_output=displacement)
    parent_slide = parent["conditions"]["sliding"]
    parent_stiffness = parent_slide["stiffness_n_per_mm"]
    archived = variant["compression"]["conditions"]["sliding"]["stiffness_n_per_mm"]
    if not np.isclose(parent_stiffness, archived, rtol=1e-6, atol=0.):
        raise ValueError("the ARA parent stiffness differs from its archived reference")
    start = perf_counter()
    energy = strain_energy_by_element(mesh, displacement["sliding"], modulus)
    work = parent_slide["upper_reaction_n"] * SHORTENING_MM / 1000.
    work_error = abs(float(2. * energy.sum() / work - 1.))
    if work_error > 1e-6:
        raise ValueError("the ARA parent strain energy differs from the platen work")
    scores = recovered_stress_indicator(mesh, displacement["sliding"], modulus)
    refined, audit = refine_nested(mesh, energy, marking_scores=scores)
    refinement_seconds = perf_counter() - start
    refined_displacement = {} if mesh_output is not None else None
    checked = solve_native_platen_mesh(refined, axis, modulus, displacement_output=refined_displacement)
    new_stiffness = checked["conditions"]["sliding"]["stiffness_n_per_mm"]
    change = new_stiffness / parent_stiffness - 1.
    if change > 1e-6:
        raise ValueError("ARA stiffness increased under nested compression refinement")
    if mesh_output is not None:
        mesh_output.update(mesh=refined, sliding_displacement_m=refined_displacement["sliding"])
    return {
        "parent": {**parent, "elements": len(mesh.elements)},
        "refined": {**checked, "elements": len(refined.elements)},
        "refinement_seconds": refinement_seconds, "mesh_audit": audit,
        "parent_relative_work_error": work_error, "relative_sliding_stiffness_change": change,
    }


def plot_transfer(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12., 3.85), sharey=True, layout="constrained")
    forces = report["force_stations_n"]
    colors = {"coupon_only": ("Coupon FEM", "#839198", "--"),
              "constant_series": ("Fixed series", "#365f8b", "-."),
              "load_dependent_series": ("Load-dependent series", "#ac5a37", "-")}
    predictions = report.get("ara_compression_refinement", {}).get("updated_held_out_geometries",
                                                                  report["held_out_geometries"])
    for ax, shape in zip(axes, SHAPES, strict=True):
        measured = np.asarray(report["relative_travel_mm"][shape])
        for trace in measured:
            ax.plot(forces, trace, color="#3e7667", alpha=.22, lw=.8)
        ax.plot(forces, np.median(measured, axis=0), color="#145c4d", label="Measured median")
        for method, (label, color, style) in colors.items():
            row = predictions[shape]["models"][method]
            ax.plot(forces, row["predicted_travel_mm"], ls=style, color=color, label=label)
        ax.axvspan(report["training_limit_n"], forces[-1], color="#cadce5", alpha=.28)
        ax.set(title=f"Held out {shape}", xlabel="Force (N)")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Travel relative to 250 N (mm)")
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    """@entry Check force-dependent compression transfer without refitting the held-out geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--compression-benchmark", type=Path, required=True)
    parser.add_argument("--ara-reconstruction", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--refine-ara", action="store_true")
    args = parser.parse_args()
    comp = json.loads(args.compression_benchmark.read_text())
    ara = json.loads(args.ara_reconstruction.read_text())
    digest = sha256(args.compression_benchmark.read_bytes()).hexdigest()
    if comp["dataset"] != DATASET or ara["compression_benchmark_sha256"] != digest:
        raise ValueError("the compression and ARA reference reports must use the same benchmark")
    reference = {name: comp["meshes"][name][-1]["conditions"]["sliding"] for name in ("Cubic", "BCC")}
    reference["ARA"] = ara["variants"][0]["compression"]["conditions"]["sliding"]
    stiffness = {name: row["stiffness_n_per_mm"] for name, row in reference.items()}
    curves, samples = {}, {}
    for name in SHAPES:
        book = read_compression(args.source_dir / f"EC {name} MPa.xlsx", force_stations_n=FORCE_N)
        if book["source_sha256"] != comp["observations"][name]["source_sha256"]:
            raise ValueError(f"raw compression workbook changed for {name}")
        rows = book["samples"]
        travel = np.array([row["deformation_mm"] for row in rows])
        curves[name] = travel - travel[:, :1]
        samples[name] = {"source_sha256": book["source_sha256"], "sample_ids": [r["id"] for r in rows]}
    result = {
        "dataset": DATASET, "compression_benchmark_sha256": digest,
        "ara_reconstruction_sha256": sha256(args.ara_reconstruction.read_bytes()).hexdigest(),
        "force_stations_n": FORCE_N.tolist(), "training_limit_n": TRAIN_LIMIT_N,
        "model_reference_stiffness_n_per_mm": stiffness, "samples": samples,
        "relative_travel_mm": {name: curve.tolist() for name, curve in curves.items()},
        "held_out_geometries": compare_curves(FORCE_N, curves, stiffness),
        "compliance_interval_diagnostics": compliance_intervals(FORCE_N, curves, stiffness),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "benchmark.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.refine_ara:
        try:
            study = refine_ara_reference(ara["variants"][0], comp["geometry"]["ARA"]["axis"], comp["coupon_modulus_mpa"])
        except (RuntimeError, ValueError) as error:
            result["ara_compression_refinement"] = {"error": str(error)}
        else:
            finer = {**stiffness, "ARA": study["refined"]["conditions"]["sliding"]["stiffness_n_per_mm"]}
            study["updated_compliance_intervals"] = compliance_intervals(FORCE_N, curves, finer)
            study["updated_held_out_geometries"] = compare_curves(FORCE_N, curves, finer)
            result["ara_compression_refinement"] = study
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_transfer(result, args.output_dir / "comparison.png")
    print(output)


if __name__ == "__main__":
    main()

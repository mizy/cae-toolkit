#!/usr/bin/env python3
"""Fit shared material parameters on Cubic/BCC in bending and compression and hold out ARA."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import nnls

from benchmark_lattice_fixture_compliance import score
from benchmark_lattice_layer_shear import energy_fractions, material_for_ratio, window_compliance
from benchmark_pla_lattice_compression import SHAPES
from benchmark_pla_lattice_transfer import DATASET, FORCE_BALANCE_LIMIT
from benchmark_print import measure_native
from mesh_tet import TetMesh, read_msh22
from native_solver import NATIVE_BIN


LOW_RATIO = .25
MODES = ("bending", "compression")
BENDING_DECKS = {
    "Cubic": ("structural-pla-lattice-convergence/nested-six/Cubic/round-6", None),
    "BCC": ("structural-pla-lattice-convergence/nested-six/BCC/round-5",
            "structural-pla-lattice-convergence/native-backends/BCC-round-5/current-result"),
    "ARA": ("structural-pla-ara-refinement/continuation/stress_recovery/round-1", None),
}
FINE_BCC_DECK = "structural-pla-lattice-convergence/native-backends/BCC-round-6"


def bending_deck(source, prefix, modulus):
    mesh, conditions = source / "lattice-t10.msh", source / "t10-conditions.json"
    summary, field = prefix.with_suffix(".summary.json"), prefix.with_suffix(".u.bin")
    case = json.loads(conditions.read_text())
    old = json.loads(summary.read_text())
    if case["material"] != material_for_ratio(modulus, 2, 1.) or old["reaction_balance"] > FORCE_BALANCE_LIMIT:
        raise ValueError(f"the isotropic deck does not match the checked reference: {source}")
    rhs = np.asarray(case["nodal"]["load_vector"])
    force = float(np.linalg.norm(rhs.reshape(-1, 3).sum(axis=0)))
    u = np.fromfile(field, dtype="<f8")
    work = float(rhs @ u)
    if (not np.isfinite(work) or work <= 0.
            or not np.isclose(2. * old["strain_energy_j"], work, rtol=1e-6, atol=0.)):
        raise ValueError(f"the isotropic solution failed the load-work check: {source}")
    return {"reference_mesh": str(mesh), "reference_mesh_sha256": sha256(mesh.read_bytes()).hexdigest(),
            "conditions": str(conditions), "force_n": force, "isotropic_displacement": str(field),
            "isotropic_summary": str(summary), "isotropic_stiffness_n_per_mm": force**2 / (1000. * work)}


def run_endpoints(root, output, modulus):
    """Use archived isotropic solutions and replay the force decks at the weak shear endpoint."""
    report = {"coupon_modulus_mpa": modulus, "assumed_layer_normal_axis": 2, "cases": {}}
    for name, (relative, isotropic) in BENDING_DECKS.items():
        source = root / relative
        prefix = root / isotropic if isotropic else source / "t10-result"
        data = bending_deck(source, prefix, modulus)
        case = json.loads(Path(data["conditions"]).read_text())
        rhs = np.asarray(case["nodal"]["load_vector"])
        folder = output / name
        folder.mkdir(exist_ok=True)
        case["material"] = material_for_ratio(modulus, 2, LOW_RATIO)
        value, trial = measure_native("ratio-quarter", NATIVE_BIN, "cpu", Path(data["reference_mesh"]),
                                      folder, case, 1, timeout=220.)
        if trial is not None:
            value["stiffness_n_per_mm"] = data["force_n"]**2 / (1000. * float(rhs @ trial))
        data["ratio_0.25"] = value
        report["cases"][name] = data
        (output / "bending-solves.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, data["isotropic_stiffness_n_per_mm"], value.get("stiffness_n_per_mm"), value.get("error"), flush=True)
    return report


def compliance_projection(compliance, shear_work, ratios):
    """Find the two-field Rayleigh–Ritz compliance and its convex secant bound."""
    first, last = compliance
    cross_shear = (last - first) / (1. - LOW_RATIO)
    projected_iso = np.array([[first, last], [last, last + (1. - LOW_RATIO) * shear_work[1]]])
    shear = np.array([[shear_work[0], cross_shear], [cross_shear, shear_work[1]]])
    eigenvalues, vectors = np.linalg.eigh(projected_iso)
    retained = eigenvalues > 1e-12 * eigenvalues[-1]
    basis = vectors[:, retained] / np.sqrt(eigenvalues[retained])
    projected_shear = basis.T @ shear @ basis
    rhs = basis.T @ compliance
    results = {}
    for ratio in ratios:
        if ratio in (LOW_RATIO, 1.):
            value = first if ratio == 1. else last
            results[f"{ratio:g}"] = {"compliance_mm_per_n": value, "secant_upper_mm_per_n": value,
                                     "full_solve": True}
            continue
        projected = float(rhs @ np.linalg.solve(np.eye(len(rhs)) - (1. - ratio) * projected_shear, rhs))
        chord = first + (1. - ratio) * (last - first) / (1. - LOW_RATIO)
        if projected <= 0. or projected > chord * (1. + 1e-6):
            raise ValueError("the bending projection violates the compliance secant")
        results[f"{ratio:g}"] = {"compliance_mm_per_n": projected, "secant_upper_mm_per_n": chord,
                                 "full_solve": False}
    return {"projected_rank": int(retained.sum()), "ratios": results}


def reduced_bending(case, low_field, modulus, ratios):
    start = perf_counter()
    path = Path(case["reference_mesh"])
    if sha256(path.read_bytes()).hexdigest() != case["reference_mesh_sha256"]:
        raise ValueError("the saved bending deck changed")
    if case["ratio_0.25"].get("reaction_balance", float("inf")) > FORCE_BALANCE_LIMIT:
        raise ValueError("the weak shear endpoint must pass force balance")
    node, cells, order = read_msh22(path)
    mesh = TetMesh(node, cells, order, "m", "lattice bending")
    raw = json.loads(Path(case["conditions"]).read_text())
    force = np.asarray(raw["nodal"]["load_vector"])
    fixed = np.asarray(raw["nodal"]["fixed_dofs"])
    if order != 2:
        raise ValueError("the bending projection requires T10 fields")
    factor = 1000. / case["force_n"]**2
    compliance, shear_work = [], []
    for ratio, file in ((1., Path(case["isotropic_displacement"])), (LOW_RATIO, low_field)):
        u = np.fromfile(file, dtype="<f8")
        if u.shape != force.shape or np.max(np.abs(u[fixed]), initial=0.) > 1e-12:
            raise ValueError("the displacement snapshots must match the fixed bending deck")
        work = float(force @ u)
        fractions, energy = energy_fractions(mesh, u, modulus)
        shear = 2. * energy * float(fractions[1] + fractions[2])
        if work <= 0. or abs((2. * energy - (1. - ratio) * shear) / work - 1.) > 1e-6:
            raise ValueError("a bending snapshot failed the integrated load-work check")
        compliance.append(work * factor)
        shear_work.append(shear * factor)
    ready = perf_counter()
    result = compliance_projection(compliance, shear_work, ratios)
    result["preparation_wall_seconds"] = ready - start
    result["evaluation_wall_seconds"] = perf_counter() - ready
    return result


def check_bending_ratio(case, modulus, folder, ratio, *, reuse, timeout=220.):
    conditions = json.loads(Path(case["conditions"]).read_text())
    force = np.asarray(conditions["nodal"]["load_vector"])
    conditions["material"] = material_for_ratio(modulus, 2, ratio)
    label = {LOW_RATIO: "ratio-quarter", .5: "ratio-half"}[ratio]
    prefix = folder / f"{label}-result"
    if reuse and prefix.with_suffix(".u.bin").exists():
        if json.loads((folder / f"{label}-conditions.json").read_text()) != {**conditions, "backend": "cpu"}:
            raise ValueError(f"the archived {label} conditions differ from the verification deck")
        stats = json.loads(prefix.with_suffix(".summary.json").read_text())
        u = np.fromfile(prefix.with_suffix(".u.bin"), dtype="<f8")
        native_seconds = stats["time_total_s"]
    else:
        stats, u = measure_native(label, NATIVE_BIN, "cpu", Path(case["reference_mesh"]), folder,
                                  conditions, 1, timeout=timeout)
        native_seconds = stats.get("seconds", {}).get("native")
    if u is None or u.shape != force.shape or stats["reaction_balance"] > FORCE_BALANCE_LIMIT:
        raise ValueError(f"{folder.name} {label} failed the displacement and force checks: {stats.get('error', '')}")
    work = float(force @ u)
    if not np.isfinite(work) or work <= 0. or not np.isclose(2. * stats["strain_energy_j"], work, rtol=1e-6, atol=0.):
        raise ValueError(f"{folder.name} {label} failed the load-work check")
    return {"compliance_mm_per_n": work * 1000. / case["force_n"]**2,
            "full_solve_native_seconds": native_seconds, "reaction_balance": stats["reaction_balance"],
            "relative_load_work_error": abs(2. * stats["strain_energy_j"] / work - 1.)}


def fit_joint(compliance, measured, modulus, *, holdout="ARA"):
    """Train one material scale and two fixture terms while holding out both modes of one geometry."""
    if holdout not in SHAPES:
        raise ValueError(f"unknown held-out geometry: {holdout}")
    training = [name for name in SHAPES if name != holdout]
    design, observed = [], []
    for i, mode in enumerate(MODES):
        for name in training:
            for k in measured[mode][name]:
                design.append([compliance[mode][name], .001 if i == 0 else 0., .001 if i == 1 else 0.])
                observed.append(1. / k)
    rows = np.asarray(design) / np.asarray(observed)[:, None]
    params, residual = nnls(rows, np.ones(len(rows)))
    scale = float(params[0])
    fixture = dict(zip(MODES, (params[1:] / 1000.).tolist(), strict=True))
    scores = {}
    for mode in MODES:
        fit = {"material_compliance_scale": scale, "common_series_compliance_mm_per_n": fixture[mode]}
        scores[mode] = score(fit, measured[mode][holdout], 1. / compliance[mode][holdout])
    return {
        "material_compliance_scale": scale,
        "effective_modulus_mpa": modulus / scale if scale > 0. else None,
        "common_series_compliance_mm_per_n": fixture,
        "training_relative_compliance_rmse": float(residual / np.sqrt(len(rows))),
        f"held_out_{holdout.lower()}": scores,
    }


def ara_window_checks(fit, compliance, bending_measurements, forces, ara_curve):
    """Score nearby force windows using the already fitted material and fixture values."""
    expected = {
        "bending": {
            f"{key} N": np.array([row["fits_by_force_n"][key]["stiffness"] for row in bending_measurements])
            for key in ("30–50", "50–70")
        },
        "compression": {f"{a:g}–{b:g} N": 1. / window_compliance(forces, ara_curve, a, b)
                        for a, b in ((250., 400.), (400., 600.))},
    }
    return {
        mode: {
            band: score({
                "material_compliance_scale": fit["material_compliance_scale"],
                "common_series_compliance_mm_per_n": fit["common_series_compliance_mm_per_n"][mode],
            }, stiffness, 1. / compliance[mode]["ARA"])
            for band, stiffness in expected[mode].items()
        } for mode in MODES
    }


def resample_training(fits, measured, modulus, *, draws=1024, seed=8507):
    """Assess ratio selection when the four training specimen groups are resampled."""
    solved = {key: fit["compliance_mm_per_n"] for key, fit in fits.items() if fit["bending_full_solve"]}
    rng = np.random.default_rng(seed)
    selections = dict.fromkeys(solved, 0)
    errors = {key: [] for key in solved}
    held_out = {mode: [] for mode in MODES}
    for _ in range(draws):
        sample = {
            mode: {name: values[rng.integers(len(values), size=len(values))] if name != "ARA" else values
                   for name, values in shapes.items()}
            for mode, shapes in measured.items()
        }
        results = {key: fit_joint(compliance, sample, modulus) for key, compliance in solved.items()}
        selected = min(results, key=lambda key: results[key]["training_relative_compliance_rmse"])
        selections[selected] += 1
        for key, result in results.items():
            errors[key].append(result["training_relative_compliance_rmse"])
        for mode in MODES:
            held_out[mode].append(results[selected]["held_out_ara"][mode]["relative_error_to_median"])
    quantiles = [.05, .5, .95]
    return {
        "draws": draws, "seed": seed, "selected_counts": selections, "quantiles": quantiles,
        "training_relative_compliance_rmse_by_ratio": {
            key: np.quantile(values, quantiles).tolist() for key, values in errors.items()
        },
        "selected_model_relative_ara_error": {
            mode: np.quantile(values, quantiles).tolist() for mode, values in held_out.items()
        },
    }


def check_bcc_refinement(root, output, coarse_deck, fits, measured, modulus, *, reuse):
    """Check the BCC bending grid change and a correction based on its isotropic solve."""
    source = root / FINE_BCC_DECK
    fine_deck = bending_deck(source, source / "longer-reference", modulus)
    folder = output / "bcc-round-6"
    folder.mkdir(exist_ok=True)
    reference = source.parent / "continued-nested.json"
    rounds = json.loads(reference.read_text())["specimens"]["BCC"]["rounds"]
    coarse, fine = rounds[4:6]
    for deck, row in ((coarse_deck, coarse), (fine_deck, fine)):
        if not row["passed_reaction_check"] or not np.isclose(
            deck["isotropic_stiffness_n_per_mm"], row["stiffness_n_per_mm"], rtol=1e-8, atol=0.,
        ):
            raise ValueError("the BCC isotropic solutions must match the checked nested benchmarks")
    if (fine["elements"] <= coarse["elements"]
            or not np.isclose(fine["material_volume_mm3"], coarse["material_volume_mm3"], rtol=1e-10, atol=0.)
            or not np.isclose(fine_deck["force_n"], coarse_deck["force_n"], rtol=1e-10, atol=0.)):
        raise ValueError("the BCC refinement must retain the material volume and bending force")
    for line in ("left", "load", "right"):
        for key in ("width_mm", "mean_x_mm", "mean_z_mm"):
            if not np.isclose(coarse["fixture_audit"][line][key], fine["fixture_audit"][line][key], rtol=0., atol=1e-8):
                raise ValueError(f"the BCC refinement moved the {line} line")
    checks = {"1": {"compliance_mm_per_n": 1. / fine_deck["isotropic_stiffness_n_per_mm"],
                    "full_solve_native_seconds": fine["seconds"]["native"],
                    "reaction_balance": fine["reaction_balance"]}}
    for ratio in (LOW_RATIO, .5):
        checks[f"{ratio:g}"] = check_bending_ratio(fine_deck, modulus, folder, ratio, reuse=reuse, timeout=450.)
        print("BCC round 6 checked", ratio, checks[f"{ratio:g}"]["full_solve_native_seconds"], flush=True)
    correction = checks["1"]["compliance_mm_per_n"] / fits["1"]["compliance_mm_per_n"]["bending"]["BCC"]
    replay, exact_fits, corrected_fits = {}, {}, {}
    for key, fit in fits.items():
        coarse_compliance = fit["compliance_mm_per_n"]["bending"]["BCC"]
        exact = checks[key]["compliance_mm_per_n"]
        corrected = coarse_compliance * correction
        if exact < coarse_compliance * (1. - 1e-6):
            raise ValueError(f"BCC nested bending compliance decreased at ratio {key}")
        replay[key] = {**checks[key], "coarse_stiffness_n_per_mm": 1. / coarse_compliance,
                       "fine_stiffness_n_per_mm": 1. / exact,
                       "corrected_stiffness_n_per_mm": 1. / corrected,
                       "coarse_relative_stiffness_error_to_fine": exact / coarse_compliance - 1.,
                       "corrected_relative_stiffness_error_to_fine": exact / corrected - 1.}
        inputs = fit["compliance_mm_per_n"]
        for is_exact, compliance, target in ((False, corrected, corrected_fits), (True, exact, exact_fits)):
            updated = {**inputs, "bending": {**inputs["bending"], "BCC": compliance}}
            target[key] = {"bending_full_solve": is_exact or key == "1", "compliance_mm_per_n": updated,
                           **fit_joint(updated, measured, modulus)}
    return {"geometry": "BCC", "mode": "bending", "source_reference": str(reference),
            "source_reference_sha256": sha256(reference.read_bytes()).hexdigest(),
            "fine_deck": fine_deck, "coarse_elements": coarse["elements"], "fine_elements": fine["elements"],
            "isotropic_compliance_correction": correction, "ratios": replay,
            "corrected_fits": corrected_fits, "exact_fits": exact_fits,
            "selected_corrected_ratio": min(corrected_fits, key=lambda key: corrected_fits[key]["training_relative_compliance_rmse"]),
            "selected_exact_ratio": min(exact_fits, key=lambda key: exact_fits[key]["training_relative_compliance_rmse"]),
            "exact_fit_resampling": resample_training(exact_fits, measured, modulus)}


def compare_geometry_holdouts(fits, measured, modulus):
    """Re-select the shear ratio in each fold with both modes of the test geometry removed."""
    full = {key: fit for key, fit in fits.items() if fit["bending_full_solve"]}
    results = {}
    for name in SHAPES:
        candidates = {key: fit_joint(fit["compliance_mm_per_n"], measured, modulus, holdout=name)
                      for key, fit in full.items()}
        selected = min(candidates, key=lambda key: candidates[key]["training_relative_compliance_rmse"])
        results[name] = {"calibration_geometries": [other for other in SHAPES if other != name],
                         "selected_ratio": selected, "fits_by_ratio": candidates}
    return results


def plot_joint(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.3, 3.65), layout="constrained")
    fits = report["joint_calibrations"]
    ratios = [float(key) for key in fits]
    left.plot(ratios, [100. * r["training_relative_compliance_rmse"] for r in fits.values()], ".-",
              color="#446d8a", label="Recorded specimens")
    intervals = report["training_resampling"]["training_relative_compliance_rmse_by_ratio"]
    for i, (key, (low, _, high)) in enumerate(intervals.items()):
        left.vlines(float(key), 100. * low, 100. * high, color="#446d8a", alpha=.5,
                    label="5–95% resampling range" if i == 0 else None)
    left.set(title="Cubic and BCC training", ylabel="Relative compliance RMSE (%)")
    left.legend(frameon=False, fontsize=8)
    for mode, color in (("bending", "#876086"), ("compression", "#187367")):
        values = [100. * r["held_out_ara"][mode]["relative_error_to_median"] for r in fits.values()]
        right.plot(ratios, values, ".-", label=mode.capitalize(), color=color)
    right.axhline(0., lw=.8, color="#68747a")
    right.set(title="Held-out ARA", ylabel="Median stiffness prediction error (%)")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.set(xlabel="Layer shear ratio", xticks=ratios)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    """@entry Compare two load modes using the same tested material assumptions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-bending", action="store_true")
    parser.add_argument("--verify-midpoints", action="store_true")
    parser.add_argument("--verify-bcc-refinement", action="store_true",
                        help="replay all ratios on the sixth BCC bending grid and test isotropic mesh correction")
    args = parser.parse_args()
    if args.verify_bcc_refinement and not args.verify_midpoints:
        parser.error("--verify-bcc-refinement requires --verify-midpoints on the original bending grids")
    root, output = args.outputs_root, args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    sources = [root / name / "benchmark.json" for name in (
        "structural-lattice-layer-shear", "structural-lattice-measurement-audit", "structural-lattice-seating-transfer",
    )]
    shear, bending, seating = (json.loads(source.read_text()) for source in sources)
    if any(report["dataset"] != DATASET for report in (shear, bending, seating)):
        raise ValueError("all reports must refer to the same compression and bending experiments")
    if sha256((root / "structural-pla-lattice-compression/benchmark.json").read_bytes()).hexdigest() != shear["compression_benchmark_sha256"]:
        raise ValueError("the shear cases refer to a different compression benchmark")
    modulus = shear["coupon_modulus_mpa"]
    endpoints = (json.loads((output / "bending-solves.json").read_text()) if args.reuse_bending
                 else run_endpoints(root, output, modulus))
    if endpoints["coupon_modulus_mpa"] != modulus or endpoints["assumed_layer_normal_axis"] != 2:
        raise ValueError("the bending endpoints must use the same coupon modulus and layer-normal assumption")
    curves = {name: np.asarray(u) for name, u in seating["relative_travel_mm"].items()}
    forces = np.asarray(seating["force_stations_n"])
    measured = {
        "bending": {name: np.array([row["fits_by_force_n"]["15–30"]["stiffness"]
                                    for row in bending["measured"][name]["samples"]]) for name in SHAPES},
        "compression": {name: 1. / window_compliance(forces, curves[name], 600., 800.) for name in SHAPES},
    }
    checks = {}
    if args.verify_midpoints:
        for name in SHAPES:
            checks[name] = check_bending_ratio(endpoints["cases"][name], modulus,
                                               output / name, .5, reuse=args.reuse_bending)
            print(name, "midpoint checked", checks[name]["full_solve_native_seconds"], flush=True)
    ratios = (LOW_RATIO, .5, 1.)
    projected = {name: reduced_bending(endpoints["cases"][name], output / name / "ratio-quarter-result.u.bin",
                                       modulus, ratios) for name in SHAPES}
    for name, check in checks.items():
        middle = projected[name]["ratios"]["0.5"]
        exact = check["compliance_mm_per_n"]
        lower, upper = middle["compliance_mm_per_n"], middle["secant_upper_mm_per_n"]
        if not lower * (1. - 1e-6) <= exact <= upper * (1. + 1e-6):
            raise ValueError(f"the independent {name} midpoint is outside the compliance bounds")
        check["projected_relative_stiffness_error"] = exact / lower - 1.
    fits = {}
    for ratio in ratios:
        key = f"{ratio:g}"
        verified_midpoint = ratio == .5 and bool(checks)
        compliance = {
            "bending": {name: (checks[name] if verified_midpoint else case["ratios"][key])["compliance_mm_per_n"]
                        for name, case in projected.items()},
            "compression": {name: 1. / case["ratios"][key]["stiffness_n_per_mm"]
                            for name, case in shear["cases"].items()},
        }
        fit = fit_joint(compliance, measured, modulus)
        fits[key] = {"bending_full_solve": ratio != .5 or verified_midpoint, "compliance_mm_per_n": compliance, **fit,
                     "held_out_ara_other_windows": ara_window_checks(fit, compliance, bending["measured"]["ARA"]["samples"],
                                                                   forces, curves["ARA"])}
    full = [key for key in fits if fits[key]["bending_full_solve"]]
    selected = min(full, key=lambda key: fits[key]["training_relative_compliance_rmse"])
    result = {"dataset": DATASET, "coupon_modulus_mpa": modulus, "bending_force_window_n": [15., 30.],
              "compression_force_window_n": [600., 800.], "assumed_layer_normal": "specimen depth",
              "calibration_geometries": ["Cubic", "BCC"], "held_out_geometry": "ARA",
              "input_report_sha256": {str(source): sha256(source.read_bytes()).hexdigest() for source in sources},
              "bending_response_projection": projected, "joint_calibrations": fits,
              "training_selected_full_solve_ratio": selected, "midpoint_checks": checks,
              "training_resampling": resample_training(fits, measured, modulus)}
    if args.verify_bcc_refinement:
        result["bcc_bending_refinement"] = check_bcc_refinement(root, output, endpoints["cases"]["BCC"], fits,
                                                                measured, modulus, reuse=args.reuse_bending)
        result["refined_geometry_holdouts"] = compare_geometry_holdouts(
            result["bcc_bending_refinement"]["exact_fits"], measured, modulus,
        )
    path = output / "benchmark.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot_joint(result, output / "comparison.png")
    print(path)


if __name__ == "__main__":
    main()

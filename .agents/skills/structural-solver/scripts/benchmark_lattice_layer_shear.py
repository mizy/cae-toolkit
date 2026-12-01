#!/usr/bin/env python3
"""Test a layer-shear stiffness reduction against held-out ARA compression."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from assembly import GAUSS4_W, TET10_GAUSS_DN, elasticity_D, physical_gradients, strain_displacement_matrix
from benchmark_lattice_fixture_compliance import fit_compliance, score
from benchmark_lattice_seating_transfer import compliance_intervals, refine_ara_reference
from benchmark_pla_lattice_compression import SHAPES, solve_native_platen_case
from benchmark_pla_lattice_transfer import DATASET, POISSON_RATIO, mesh_lattice
from mesh_tet import write_msh22
from orthotropic import OrthotropicMaterial


RATIOS = (1., .5, .25)
NORMAL_SHEARS = ((0, 2), (0, 1), (1, 2))


def material_for_ratio(modulus_mpa, axis, ratio):
    if ratio == 1.:
        return {"E": modulus_mpa * 1e6, "nu": POISSON_RATIO}
    nu = POISSON_RATIO
    shear = modulus_mpa / (2. * (1. + nu))
    pairs = {"12": (0, 1), "13": (0, 2), "23": (1, 2)}
    material = OrthotropicMaterial.from_properties({
        "young_moduli_mpa": [modulus_mpa] * 3,
        "poisson_ratios": {key: nu for key in pairs},
        "shear_moduli_mpa": {key: shear * (ratio if axis in components else 1.)
                            for key, components in pairs.items()},
    })
    return {"stiffness_pa": material.stiffness_pa.tolist()}


def energy_fractions(mesh, displacement_m, modulus_mpa):
    """Return the three isotropic shear energies and the energy of the full field."""
    material = elasticity_D(modulus_mpa * 1e6, POISSON_RATIO)
    shear_moduli = np.diag(material)[3:]
    movement = np.asarray(displacement_m).reshape(-1, 3)
    total = 0.
    shear_energies = np.zeros(3)
    for start in range(0, len(mesh.elements), 512):
        elements = mesh.elements[start:start + 512]
        nodes = mesh.nodes[elements]
        u = movement[elements]
        u = (u - u[:, :1]).reshape(-1, 30, 1)
        for dN, weight in zip(TET10_GAUSS_DN, GAUSS4_W, strict=True):
            gradients, determinant = physical_gradients(nodes, dN, 2)
            strain = (strain_displacement_matrix(gradients) @ u)[..., 0]
            factor = determinant * weight / 12.
            total += float(((strain @ material) * strain).sum(axis=1) @ factor)
            shear_energies += (strain[:, 3:]**2 * shear_moduli).T @ factor
    if not np.isfinite(total) or total <= 0.:
        raise ValueError("the prescribed-displacement field must have positive finite energy")
    return shear_energies / total, total


def window_compliance(forces, travel, lower, upper):
    high = int(np.flatnonzero(forces == upper)[0])
    low = int(np.flatnonzero(forces == lower)[0])
    return (travel[:, high] - travel[:, low]) / (upper - lower)


def evaluate_ratio(results, forces, travel, modulus):
    stiffness = {name: result["stiffness_n_per_mm"] for name, result in results.items()}
    measured_compliance = {name: window_compliance(forces, curve, 600., 800.) for name, curve in travel.items()}
    observed = np.concatenate([measured_compliance[name] for name in ("Cubic", "BCC")])
    ideal = np.repeat([1. / stiffness[name] for name in ("Cubic", "BCC")],
                      [len(measured_compliance[name]) for name in ("Cubic", "BCC")])
    weights = 1. / observed**2
    common_compliance = max(0., float(weights @ (observed - ideal) / weights.sum()))
    training_residual = (ideal + common_compliance) / observed - 1.
    fit = {"material_compliance_scale": 1., "common_series_compliance_mm_per_n": common_compliance}
    training = [(name, 1. / compliance) for name in ("Cubic", "BCC")
                for compliance in measured_compliance[name]]
    shared_fit = fit_compliance(training, stiffness, modulus, include_fixture=True)
    return {
        "training_geometries": ["Cubic", "BCC"], "held_out_geometry": "ARA",
        "series_compliance_mm_per_n": common_compliance,
        "training_relative_compliance_rmse": float(np.sqrt(np.mean(training_residual**2))),
        "ara_holdout": score(fit, 1. / measured_compliance["ARA"], stiffness["ARA"]),
        "shared_effective_modulus_and_series": {
            "training_fit": shared_fit,
            "ara_holdout": score(shared_fit, 1. / measured_compliance["ARA"], stiffness["ARA"]),
        },
        "ara_holdout_with_same_fit_by_window": {
            f"{low:g}–{high:g} N": score(fit, 1. / window_compliance(forces, travel["ARA"], low, high), stiffness["ARA"])
            for low, high in ((250., 400.), (400., 600.), (600., 800.))
        },
        "interval_diagnostics": compliance_intervals(forces, travel, stiffness)["600–800 N"],
    }


def ratio_interval_bound(cases, evaluated, forces, ara_travel):
    """Bound ARA predictions between sampled ratios by monotonicity in shear stiffness."""
    low, high = f"{min(RATIOS):g}", f"{max(RATIOS):g}"
    if low not in evaluated or high not in evaluated:
        return None
    maximum_body_compliance = 1. / cases["ARA"]["ratios"][low]["stiffness_n_per_mm"]
    maximum_series = evaluated[high]["series_compliance_mm_per_n"]
    # Body compliance decreases with the ratio. The fit on the other two
    # geometries increases with the ratio, since it subtracts those compliances.
    minimum_stiffness = 1. / (maximum_body_compliance + maximum_series)
    measured_max = float(np.max(1. / window_compliance(forces, ara_travel, 600., 800.)))
    return {
        "shear_ratio_interval": [min(RATIOS), max(RATIOS)],
        "lower_bound_predicted_ara_stiffness_n_per_mm": minimum_stiffness,
        "highest_measured_ara_stiffness_n_per_mm": measured_max,
        "lower_bound_exceeds_every_ara_specimen": minimum_stiffness > measured_max,
    }


def solve_variants(mesh, name, axis, modulus, base, displacement, directory):
    fractions, energy = energy_fractions(mesh, displacement, modulus)
    if abs(energy / base["strain_energy_j"] - 1.) > 1e-6:
        raise ValueError(f"local energy integration disagrees with the native baseline on {name}")
    result = {
        "elements": len(mesh.elements), "nodes": len(mesh.nodes), "assumed_layer_normal_axis": axis,
        "shear_energy_fractions_xy_yz_zx": fractions.tolist(),
        "d_log_stiffness_d_log_shear_by_layer_axis": [float(fractions[list(pair)].sum()) for pair in NORMAL_SHEARS],
        "ratios": {"1": base},
    }
    mesh_path = directory / "specimen.msh"
    if not mesh_path.exists():
        write_msh22(mesh.nodes, mesh.elements, mesh.order, mesh_path)
    for ratio in RATIOS[1:]:
        try:
            trial, _ = solve_native_platen_case(mesh, axis, material_for_ratio(modulus, axis, ratio),
                                                mesh_path, stick=False)
        except (RuntimeError, ValueError) as error:
            trial = {"error": str(error)}
        else:
            change = trial["stiffness_n_per_mm"] / base["stiffness_n_per_mm"] - 1.
            if change > 1e-7:
                raise ValueError("reducing elastic shear stiffness increased the platen stiffness")
            trial["relative_change_from_isotropic"] = change
        result["ratios"][f"{ratio:g}"] = trial
        print(name, ratio, trial.get("stiffness_n_per_mm"), trial.get("error", ""), flush=True)
    return result


def plot_shear_results(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(9.8, 3.9), layout="constrained")
    for name, color in (("Cubic", "#496a85"), ("BCC", "#a2583d"), ("ARA", "#217264")):
        case = report["cases"][name]["ratios"]
        baseline = case["1"]["stiffness_n_per_mm"]
        points = [(float(ratio), 100. * (row["stiffness_n_per_mm"] / baseline - 1.))
                  for ratio, row in case.items() if "stiffness_n_per_mm" in row]
        left.plot(*zip(*points), ".-", color=color, label=name)
    left.set(title="Fixed-mesh mechanical response", ylabel="Stiffness change (%)")
    left.legend(frameon=False, fontsize=8)
    evaluated = report["held_out_ara_by_ratio"]
    if evaluated:
        points = [(float(ratio), row["ara_holdout"]["predicted_n_per_mm"]) for ratio, row in evaluated.items()]
        right.plot(*zip(*points), ".-", color="#217264", label="Prediction after Cubic/BCC fit")
        adjusted = [(float(ratio), row["shared_effective_modulus_and_series"]["ara_holdout"]["predicted_n_per_mm"])
                    for ratio, row in evaluated.items()]
        right.plot(*zip(*adjusted), ".--", color="#496a85", label="Fit with shared effective modulus")
        observed = next(iter(evaluated.values()))["ara_holdout"]["measured_median_n_per_mm"]
        right.axhline(observed, color="#a2583d", ls="--", lw=1., label="Measured ARA median")
        right.legend(frameon=False, fontsize=8)
    right.set(title="Held-out ARA, 600–800 N", ylabel="Stiffness (N/mm)")
    for ax in (left, right):
        ax.set(xlabel="Shear modulus / coupon shear modulus", xticks=sorted(RATIOS))
        ax.grid(axis="y", alpha=.22)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    """@entry Run fixed-mesh shear variations with no ARA calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--compression-benchmark", type=Path, required=True)
    parser.add_argument("--ara-reconstruction", type=Path, required=True)
    parser.add_argument("--seating-transfer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    comp = json.loads(args.compression_benchmark.read_text())
    ara = json.loads(args.ara_reconstruction.read_text())
    curves = json.loads(args.seating_transfer.read_text())
    digest = sha256(args.compression_benchmark.read_bytes()).hexdigest()
    if (comp["dataset"] != DATASET or ara["compression_benchmark_sha256"] != digest
            or curves["compression_benchmark_sha256"] != digest
            or curves["ara_reconstruction_sha256"] != sha256(args.ara_reconstruction.read_bytes()).hexdigest()):
        raise ValueError("the reports must share the same compression and ARA references")
    modulus = comp["coupon_modulus_mpa"]
    report = {"dataset": DATASET, "compression_benchmark_sha256": digest, "coupon_modulus_mpa": modulus,
              "shear_ratios": RATIOS, "cases": {}, "held_out_ara_by_ratio": {}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "benchmark.json"
    for name in SHAPES:
        axis = comp["geometry"][name]["axis"]
        with TemporaryDirectory(prefix="lattice-layer-shear-") as folder:
            directory = Path(folder)
            if name == "ARA":
                refined = {}
                reference = refine_ara_reference(ara["variants"][0], axis, modulus, mesh_output=refined)
                mesh, u = refined["mesh"], refined["sliding_displacement_m"]
                base = reference["refined"]["conditions"]["sliding"]
            else:
                surface = args.source_dir / f"EC {name}.stl"
                geometry = comp["geometry"][name]
                if sha256(surface.read_bytes()).hexdigest() != geometry["source_sha256"]:
                    raise ValueError(f"the compression STL changed for {name}")
                mesh, _ = mesh_lattice(surface, geometry["signed_triangle_volume_mm3"], refinement=1)
                path = directory / "specimen.msh"
                write_msh22(mesh.nodes, mesh.elements, mesh.order, path)
                base, u = solve_native_platen_case(mesh, axis, material_for_ratio(modulus, axis, 1.), path, stick=False)
            report["cases"][name] = solve_variants(mesh, name, axis, modulus, base, u, directory)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    travel = {name: np.asarray(u) for name, u in curves["relative_travel_mm"].items()}
    for ratio in RATIOS:
        tag = f"{ratio:g}"
        responses = {name: case["ratios"][tag] for name, case in report["cases"].items()}
        if all("stiffness_n_per_mm" in response for response in responses.values()):
            report["held_out_ara_by_ratio"][tag] = evaluate_ratio(responses, np.asarray(curves["force_stations_n"]),
                                                                  travel, modulus)
    evaluated = report["held_out_ara_by_ratio"]
    if evaluated:
        report["training_selected_ratio"] = min(evaluated, key=lambda tag: evaluated[tag]["training_relative_compliance_rmse"])
    report["ara_ratio_interval_bound"] = ratio_interval_bound(report["cases"], evaluated,
                                                              np.asarray(curves["force_stations_n"]), travel["ARA"])
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_shear_results(report, args.output_dir / "comparison.png")
    print(output)


if __name__ == "__main__":
    main()

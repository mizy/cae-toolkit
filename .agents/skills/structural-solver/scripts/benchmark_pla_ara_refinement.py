#!/usr/bin/env python3
"""Compare energy and recovered-stress marking on the same ARA T10 parent mesh."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from assembly import GAUSS4_RST, GAUSS4_W, TET10_GAUSS_DN, elasticity_D, physical_gradients, strain_displacement_matrix
from benchmark_pla_flexure import LOAD_N, ThreePointBendGeometry, nodal_conditions
from benchmark_pla_lattice_nested import refine_nested, strain_energy_by_element
from benchmark_pla_lattice_transfer import FORCE_BALANCE_LIMIT, POISSON_RATIO, run_mesh
from mesh_tet import TetMesh, read_msh22


def recovered_stress_indicator(mesh, displacement_m, modulus_mpa):
    """Average stress over each corner patch and integrate the local energy discrepancy."""
    coordinates = mesh.nodes
    elements = mesh.elements
    movement = np.asarray(displacement_m).reshape(-1, 3)
    material = elasticity_D(modulus_mpa * 1e6, POISSON_RATIO)
    compliance = np.linalg.inv(material)
    stresses = np.empty((len(elements), 4, 6))
    quadrature_weights = np.empty((len(elements), 4))
    for start in range(0, len(elements), 512):
        batch = slice(start, start + 512)
        xyz = coordinates[elements[batch]]
        u = movement[elements[batch]]
        u = (u - u[:, :1]).reshape(-1, 30, 1)
        for i, (gradient, weight) in enumerate(zip(TET10_GAUSS_DN, GAUSS4_W, strict=True)):
            derivatives, determinant = physical_gradients(xyz, gradient, 2)
            strain = (strain_displacement_matrix(derivatives) @ u)[..., 0]
            stresses[batch, i] = strain @ material
            quadrature_weights[batch, i] = weight * determinant / 6.

    corners = elements[:, :4]
    volumes = quadrature_weights.sum(axis=1)
    stress_integral = np.einsum("egi,eg->ei", stresses, quadrature_weights)
    recovered = np.zeros((len(coordinates), 6))
    patch_volumes = np.zeros(len(coordinates))
    for ids in corners.T:
        np.add.at(recovered, ids, stress_integral)
        np.add.at(patch_volumes, ids, volumes)
    np.divide(recovered, patch_volumes[:, None], out=recovered, where=patch_volumes[:, None] > 0.)

    barycentric = np.column_stack((1. - GAUSS4_RST.sum(axis=1), GAUSS4_RST))
    scores = np.zeros(len(elements))
    for start in range(0, len(elements), 512):
        batch = slice(start, start + 512)
        delta = barycentric @ recovered[corners[batch]] - stresses[batch]
        scores[batch] = (((delta @ compliance) * delta).sum(axis=2) * quadrature_weights[batch]).sum(axis=1)
    return scores


def run_path(name, *, specimen, base_mesh, base_displacement, base_stiffness, modulus, reference, folder, args):
    mesh, u, stiffness = base_mesh, base_displacement, base_stiffness
    result = {"rounds": []}
    elapsed = 0.
    for number in range(1, args.rounds + 1):
        start = perf_counter()
        energy = strain_energy_by_element(mesh, u, modulus)
        work_error = abs(2. * energy.sum() * 1000 * stiffness / LOAD_N**2 - 1.)
        if work_error > 1e-5:
            result["stop"] = "The parent strain energy disagreed with the applied load work"
            break
        scores = recovered_stress_indicator(mesh, u, modulus) if name == "stress_recovery" else None
        mesh, audit = refine_nested(mesh, energy, marking_scores=scores)
        preparation = perf_counter() - start
        if len(mesh.elements) > args.element_limit:
            result["stop"] = "The next mesh exceeded the element budget"
            result["next_mesh_elements"] = len(mesh.elements)
            break
        stage = folder / f"round-{number}"
        stage.mkdir(parents=True, exist_ok=True)
        run = run_mesh(mesh, specimen, modulus, stage, 2, 1, timeout=args.solve_timeout)
        elapsed += perf_counter() - start
        run.update(audit, round=number, refinement_seconds=preparation, elapsed_seconds=elapsed,
                   input_energy_work_relative_error=float(work_error))
        result["rounds"].append(run)
        if not run.get("passed_reaction_check"):
            result["stop"] = run.get("error", "The refined solve failed the force-balance check")
            break
        previous, stiffness = stiffness, run["stiffness_n_per_mm"]
        if stiffness > previous * (1. + 1e-6):
            raise ValueError(f"nested stiffness increased in {name}")
        error = stiffness / reference - 1.
        run["relative_difference_from_reference"] = error
        print(f"{name} round {number}: {len(mesh.elements)} tets, {stiffness:.3f} N/mm, {elapsed:.2f} s", flush=True)
        if abs(error) <= args.reference_tolerance:
            result["stop"] = "Reached the stiffness reference tolerance"
            break
        u = np.fromfile(stage / "t10-result.u.bin", dtype="<f8")
    return result


def plot_paths(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.), sharey=True, layout="constrained")
    reference = report["reference_stiffness_n_per_mm"]
    tolerance = report["reference_tolerance"]
    for axis in axes:
        axis.axhspan(reference * (1. - tolerance), reference * (1. + tolerance), color="#dde5eb",
                    label="Saved T10 reference window")
        axis.grid(axis="y", alpha=.24)
    for name, label, color in (("energy", "Strain energy", "#285b86"),
                               ("stress_recovery", "Recovered stress", "#ae5335")):
        if name not in report["paths"]:
            continue
        rounds = [row for row in report["paths"][name]["rounds"] if row.get("passed_reaction_check")]
        stiffness = [report["base"]["stiffness_n_per_mm"], *[row["stiffness_n_per_mm"] for row in rounds]]
        counts = [report["base"]["elements"], *[row["elements"] for row in rounds]]
        axes[0].plot(np.asarray(counts) / 1000., stiffness, ".-", color=color, label=label)
        axes[1].plot([0., *[row["elapsed_seconds"] for row in rounds]], stiffness, ".-", color=color, label=label)
    axes[0].set(xlabel="Tetrahedra (thousands)", ylabel="Bending stiffness (N/mm)")
    axes[1].set(xlabel="Cumulative refinement and solve time (seconds)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("ARA refinement from the same checked parent mesh")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def compare_experiment(path, reference_report):
    """Apply the already-fitted Cubic/BCC scales to each checked ARA stiffness."""
    measured = float(np.median(reference_report["experiment_fit_15_to_30_percent_peak_n_per_mm"]))
    reference = reference_report["round_7"]["stiffness_n_per_mm"]
    for row in path["rounds"]:
        if not row.get("passed_reaction_check"):
            continue
        row["held_out_ara"] = []
        for fit in reference_report["held_out_ara_predictions"]:
            predicted = row["stiffness_n_per_mm"] * fit["stiffness_n_per_mm"] / reference
            row["held_out_ara"].append({
                "calibration_geometry": fit["calibration_geometry"],
                "predicted_stiffness_n_per_mm": predicted,
                "measured_median_n_per_mm": measured,
                "relative_error": predicted / measured - 1.,
            })


def main():
    """@entry Compare nested paths without fitting to experimental ARA measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--base-deck", type=Path, required=True, help="solved ARA directory containing the native deck")
    parser.add_argument("--reference", type=Path, required=True, help="refined-continuation.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--element-limit", type=int, default=310_000)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--reference-tolerance", type=float, default=.03)
    parser.add_argument("--marking", choices=("both", "energy", "stress_recovery"), default="both")
    parser.add_argument("--solve-timeout", type=float, default=60., metavar="SECONDS")
    args = parser.parse_args()
    if min(args.element_limit, args.rounds) < 1 or not 0. < args.reference_tolerance < 1.:
        parser.error("positive element limit and rounds, and a fractional reference tolerance are required")
    if not np.isfinite(args.solve_timeout) or args.solve_timeout <= 0.:
        parser.error("solve timeout must be finite and positive")
    source = json.loads((args.benchmark_dir / "benchmark.json").read_text())
    reference_report = json.loads(args.reference.read_text())
    if reference_report["dataset"] != source["dataset"] or not reference_report["round_7"]["passed_reaction_check"]:
        raise ValueError("the reference must be a checked solve for this dataset")
    reference = reference_report["round_7"]["stiffness_n_per_mm"]
    specimen = ThreePointBendGeometry(**source["specimens"]["ARA"]["test_geometry_mm"])
    modulus = source["coupon_modulus_mpa"]
    mesh_path = args.base_deck / "lattice-t10.msh"
    load_path = args.base_deck / "t10-conditions.json"
    solution_path = args.base_deck / "t10-result.u.bin"
    deck = json.loads(load_path.read_text())
    summary = json.loads((args.base_deck / "t10-result.summary.json").read_text())
    loads = np.asarray(deck["nodal"]["load_vector"])
    nodes, elements, order = read_msh22(mesh_path)
    u = np.fromfile(solution_path, dtype="<f8")
    if order != 2 or len(u) != len(nodes) * 3 or len(loads) != len(u) or loads @ u <= 0.:
        raise ValueError("the saved ARA mesh, force vector and solution must agree")
    fixture, expected_loads = nodal_conditions(nodes, specimen, line_tolerance_mm=.003)
    if (not np.allclose(loads, expected_loads, rtol=1e-12, atol=0.)
            or set(fixture["fixed_dofs"]) != set(deck["nodal"]["fixed_dofs"])
            or deck["material"]["nu"] != POISSON_RATIO
            or not np.isclose(deck["material"]["E"], modulus * 1e6, rtol=1e-12, atol=0.)
            or summary["reaction_balance"] > FORCE_BALANCE_LIMIT):
        raise ValueError("the saved ARA solution must use the benchmark fixture and material and pass force balance")
    base = TetMesh(nodes, elements, order, "m", "ARA")
    stiffness = LOAD_N**2 / (1000. * float(loads @ u))
    report = {
        "dataset": source["dataset"], "coupon_modulus_mpa": modulus,
        "base": {"stiffness_n_per_mm": stiffness, "elements": len(elements),
                 "reaction_balance": summary["reaction_balance"],
                 "sha256": {str(path): sha256(path.read_bytes()).hexdigest() for path in (mesh_path, load_path, solution_path)}},
        "reference_stiffness_n_per_mm": reference, "reference_tolerance": args.reference_tolerance,
        "element_limit": args.element_limit, "solve_timeout_seconds": args.solve_timeout, "paths": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "comparison.json"
    methods = ("energy", "stress_recovery") if args.marking == "both" else (args.marking,)
    for name in methods:
        report["paths"][name] = run_path(
            name, specimen=specimen, base_mesh=base, base_displacement=u, base_stiffness=stiffness,
            modulus=modulus, reference=reference, folder=args.output_dir / name, args=args,
        )
        compare_experiment(report["paths"][name], reference_report)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_paths(report, args.output_dir / "comparison.png")
    print(output)


if __name__ == "__main__":
    main()

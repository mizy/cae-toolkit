#!/usr/bin/env python3
"""Compare geometrically nonlinear T10 compression with a beam solution and ABS data."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from assembly import elasticity_D
from benchmark_abs_compression import E_MPA, POISSON, WINDOWS
from benchmark_elliptical_buckling import compress
from benchmark_elliptical_tube_transfer import SOURCE, loading_stiffness, sweep_tube
from mesh_tet import build_tet_mesh
from nonlinear_solid import PathConvergenceError, TotalLagrangianSolid, solve_displacement_path


CASES = ("EHS21", "EHS22")
BEAM_WIDTH_MM = 4.
BEAM_LENGTH_MM = 120.
BEAM_E_MPA = 2400.
BEAM_BOW_MM = .5


def compression_boundary(mesh, lock_upper=False):
    z = mesh.nodes[:, 2]
    lower = np.isclose(z, z.min(), rtol=0, atol=1e-12)
    upper = np.isclose(z, z.max(), rtol=0, atol=1e-12)
    fixed_mask = (lower | upper).repeat(3) if lock_upper else lower.repeat(3)
    top_z = 3 * np.flatnonzero(upper) + 2
    fixed_mask[top_z] = True
    fixed = np.flatnonzero(fixed_mask)
    motion = np.where(upper[fixed // 3] & (fixed % 3 == 2), -1e-3, 0.)
    return lower, upper, top_z, fixed, motion


def run_compression(mesh, e_mpa, nu, shortening_mm, library, *, lock_upper=False, reuse_tangent=True,
                    reuse_across_steps=False, reuse_factorization_structure=False, initial_guesses_m=None):
    lower, upper, top_z, fixed, motion = compression_boundary(mesh, lock_upper)
    start = perf_counter()
    solid = TotalLagrangianSolid(mesh, elasticity_D(e_mpa * 1e6, nu))
    prep_s = perf_counter() - start
    start = perf_counter()
    failure = None
    try:
        steps = solve_displacement_path(solid, fixed, motion, shortening_mm, accelerate_library=library,
                                        reuse_tangent=reuse_tangent, reuse_across_steps=reuse_across_steps,
                                        reuse_factorization_structure=reuse_factorization_structure,
                                        initial_guesses_m=initial_guesses_m)
    except PathConvergenceError as error:
        failure = {"failed_displacement_mm": error.failed_scale, "reason": str(error.__cause__)}
        steps = error.steps
    solve_s = perf_counter() - start
    reaction = np.array([-step.state.force_n[top_z].sum() for step in steps])
    travel = np.array([step.scale for step in steps])
    energy = np.array([step.state.energy_j for step in steps])
    work = np.r_[0., np.cumsum(.5 * (reaction[1:] + reaction[:-1]) * np.diff(travel) / 1000)]
    balance = np.array([np.linalg.norm(step.state.force_n.reshape(-1, 3)[lower | upper].sum(axis=0))
                        for step in steps]) / np.maximum(np.abs(reaction), 1.)
    if np.max(balance) > 1e-6:
        raise RuntimeError("nonlinear compression exceeded its force balance tolerance")
    return {
        "elements": len(mesh.elements), "dofs": solid.dof_count,
        "force_n": reaction.tolist(), "platen_displacement_mm": travel.tolist(),
        "strain_energy_j": energy.tolist(), "integrated_platen_work_j": work.tolist(),
        "final_work_relative_difference": float(abs(energy[-1] - work[-1]) / energy[-1]) if energy[-1] > 0 else None,
        "max_force_imbalance": float(np.max(balance)),
        "max_relative_free_residual": max(step.free_relative_residual for step in steps),
        "max_green_strain_norm": [step.state.max_strain_norm for step in steps],
        "minimum_det_f": min(step.state.min_det_f for step in steps),
        "newton_solves": [step.newton_solves for step in steps],
        "tangent_builds": [step.tangent_builds for step in steps], "requested_steps": len(shortening_mm),
        "symbolic_refactors": [step.symbolic_refactors for step in steps],
        "inserted_steps": len(steps) - 1 - int(np.count_nonzero(np.isin(travel[1:], shortening_mm))),
        "last_converged_displacement_mm": steps[-1].scale,
        "convergence_failure": failure, "prep_seconds": prep_s, "solve_seconds": solve_s,
    }, steps


def beam_validation(library, reuse_tangent, *, reuse_factorization_structure=False):
    length, width, modulus, bow = BEAM_LENGTH_MM, BEAM_WIDTH_MM, BEAM_E_MPA, BEAM_BOW_MM
    inertia = width**4 / 12
    critical = 4 * np.pi**2 * modulus * inertia / length**2
    # Small-slope clamped bow w=a(1-cos(2*pi*z/L))/2.
    fractions = np.linspace(.10, .80, 12)
    force = fractions * critical
    amplitude = bow / (1 - fractions)
    shortening = force * length / (modulus * width**2) + np.pi**2 * (amplitude**2 - bow**2) / (4 * length)
    cases = {}
    for step_mm in (4., 2.5, 1.6):
        mesh = build_tet_mesh(f"box:{width},{width},{length}", step_mm, 2, "mm")
        z_mm = mesh.nodes[:, 2] * 1000
        mesh.nodes[:, 0] += bow * (1 - np.cos(2 * np.pi * z_mm / length)) / 2000
        record, steps = run_compression(mesh, modulus, 0., shortening, library, lock_upper=True,
                                        reuse_tangent=reuse_tangent,
                                        reuse_factorization_structure=reuse_factorization_structure)
        if record["convergence_failure"] is not None:
            raise RuntimeError("beam verification did not reach all analytical targets")
        nearest = np.abs(z_mm - length / 2)
        midspan = nearest <= max(.5, nearest.min() + 1e-8)
        added_bow = [result.displacement_m.reshape(-1, 3)[midspan, 0].mean() * 1000 for result in steps]
        attained = np.asarray(record["platen_displacement_mm"])
        modeled_force = np.interp(shortening, attained, record["force_n"])
        modeled_bow = np.interp(shortening, attained, np.asarray(added_bow) + bow)
        cases[str(step_mm)] = {**record, "midspan_bow_mm": (np.asarray(added_bow) + bow).tolist(),
                               "max_relative_force_error": float(np.max(np.abs(modeled_force / force - 1))),
                               "max_relative_bow_error": float(np.max(np.abs(modeled_bow / amplitude - 1)))}
        print(f"Bow beam {step_mm:g} mm: force error {cases[str(step_mm)]['max_relative_force_error']:.2%}",
              flush=True)
    return {"euler_n": critical, "initial_bow_mm": bow, "expected_force_n": force.tolist(),
            "expected_shortening_mm": shortening.tolist(), "expected_midspan_bow_mm": amplitude.tolist(),
            "mesh_sizes_mm": cases}


def inward_mode(mesh, mode, dimensions, sectors, layers):
    outer = np.arange((layers + 1) * 2 * sectors).reshape(layers + 1, 2, sectors)[:, 0]
    xy = mesh.nodes[outer, :2]
    normal = xy / np.square(dimensions[:2])
    normal /= np.linalg.norm(normal, axis=2)[..., None]
    radial = np.sum(mode[outer, :2] * normal, axis=2)
    sign = np.sign(radial.flat[np.argmax(np.abs(radial))])
    return -sign * mode / np.max(np.abs(radial))


TUBE_CONFIGURATIONS = (
    ("EHS21", (48, 20), (0., .05, .50)),
    ("EHS21", (72, 28), (.50,)),
    ("EHS22", (48, 20), (.50,)),
)


def abs_compression_targets(data):
    observed = [travel for row in data["windows"].values() for travel in row["travel_mm"]]
    return np.unique(np.r_[np.linspace(0, max(observed) * 1.05, 9)[1:], observed])


def calibrate_early_stiffness(compared_forces, measured_windows, modulus_mpa):
    """Use the early displacement interval to scale force at fixed geometry and motion."""
    if "early" not in compared_forces:
        return None
    predicted_span = np.diff(compared_forces["early"])[0]
    if predicted_span <= 0:
        return None
    # With proportional elastic constants and prescribed displacements,
    # multiplying D scales all reactions on the same equilibrium branch.
    scale = float(np.diff(measured_windows["early"]["force_interval_n"])[0] / predicted_span)
    return {
        "fit_window": "early", "force_scale": scale, "conditional_modulus_mpa": scale * modulus_mpa,
        "scaled_force_at_measured_window_displacement_n": {
            label: (scale * np.asarray(values)).tolist() for label, values in compared_forces.items()
        },
        "relative_force_differences_at_window_endpoints": {
            label: (scale * np.asarray(values) / measured_windows[label]["force_interval_n"] - 1).tolist()
            for label, values in compared_forces.items()
        },
    }


def abs_validation(observed, library, reuse_tangent, configurations=TUBE_CONFIGURATIONS, *,
                   reuse_factorization_structure=False):
    results = {}
    for name, grid, amplitudes in configurations:
        data = observed["cases"][name]
        case = data["geometry"]
        dimensions = case["measured_mm"]
        mesh, _ = sweep_tube(dimensions, *grid)
        elastic, modes = compress(mesh, E_MPA, POISSON, False, accelerate_library=library)
        imperfection = inward_mode(mesh, modes[0], dimensions, *grid)
        shortening = abs_compression_targets(data)
        for rel_amplitude in amplitudes:
            magnitude = rel_amplitude * dimensions[2]
            imperfect = replace(mesh, nodes=mesh.nodes + imperfection * magnitude / 1000)
            response, _ = run_compression(imperfect, E_MPA, POISSON, shortening, library, reuse_tangent=reuse_tangent,
                                          reuse_factorization_structure=reuse_factorization_structure)
            response["published_peak_n"] = case["published_peak_n"]
            fits = {}
            for label, interval in WINDOWS.items():
                if max(response["force_n"]) >= interval[1] * case["published_peak_n"]:
                    fits[label] = loading_stiffness(response, interval)["stiffness_n_per_mm"]
            compared_forces = {label: np.interp(row["travel_mm"], response["platen_displacement_mm"],
                                               response["force_n"]).tolist()
                               for label, row in data["windows"].items()
                               if row["travel_mm"][-1] <= response["last_converged_displacement_mm"]}
            key = f"{grid[0]}x{grid[1]}-{rel_amplitude:g}t"
            results.setdefault(name, {})[key] = {
                "grid": grid, "imperfection_amplitude_mm": magnitude, "imperfection_relative_to_wall": rel_amplitude,
                "perfect_first_elastic_load_n": elastic["critical_loads_n"][0],
                "stiffness_by_measured_force_interval_n_per_mm": fits,
                "force_at_measured_window_displacement_n": compared_forces,
                "early_stiffness_calibration": calibrate_early_stiffness(compared_forces, data["windows"], E_MPA),
                **response,
            }
            status = "stopped" if response["convergence_failure"] else "converged"
            print(f"{name} {key}: {status} at {response['last_converged_displacement_mm']:.3f} mm, "
                  f"{response['solve_seconds']:.1f} s", flush=True)
    return results


def plot_comparison(report, traces, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    beam = report["beam"]
    fine = beam["mesh_sizes_mm"]["1.6"]
    axes[0].plot(beam["expected_shortening_mm"], beam["expected_force_n"], color="#4B585F", lw=1.6,
                 label="Imperfect-beam solution")
    axes[0].scatter(fine["platen_displacement_mm"][1:], fine["force_n"][1:], s=20,
                    facecolors="none", edgecolors="#24768D", label="T10 equilibrium")
    axes[0].set_title("Clamped beam verification", loc="left")
    axes[0].set_ylabel("Compression force (N)")
    for name, axis in zip(CASES, axes[1:], strict=True):
        cases = report["abs_cases"][name]
        trace = traces["trace_variants"]["nominal"][name]
        axis.plot(trace["platen_displacement_mm"], np.asarray(trace["force_n"]) / 1000,
                  lw=2, color="#343A3B", label="Measured")
        for key, color, style in (("48x20-0t", "#77818B", "--"), ("48x20-0.05t", "#62A9AD", ":"),
                                  ("48x20-0.5t", "#236980", "-."), ("72x28-0.5t", "#AE532E", "-")):
            if key in cases:
                row = cases[key]
                grid, magnitude = key.split("-")
                axis.plot(row["platen_displacement_mm"], np.asarray(row["force_n"]) / 1000,
                          color=color, ls=style, lw=1.5, label=f"{magnitude} imperfection, {grid.replace('x', '×')}")
        if name == "EHS21":
            best = cases["72x28-0.5t"]
            calibration = best["early_stiffness_calibration"]
            if calibration is not None:
                axis.plot(best["platen_displacement_mm"], calibration["force_scale"] * np.asarray(best["force_n"]) / 1000,
                          color="#745D84", ls="--", lw=1.4, label="0.5t, calibrated early stiffness")
        axis.set_xlim(0, max(max(row["platen_displacement_mm"]) for row in cases.values()))
        axis.set_ylim(bottom=0)
        axis.set_ylabel("Compression force (kN)")
        axis.set_title(f"{name} measured pre-peak response", loc="left")
    for axis in axes:
        axis.set_xlabel("Platen shortening (mm)")
        axis.legend(loc="upper left", frameon=False, fontsize=7)
        axis.grid(axis="y", alpha=.22)
        axis.set_axisbelow(True)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def main():
    """@entry Run numerical verification and evaluate ABS test curves."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path)
    parser.add_argument("--rebuild-every-iteration", action="store_true",
                        help="Measure a baseline with a fresh tangent at each correction")
    parser.add_argument("--reuse-factorization-structure", action="store_true",
                        help="Refactor new tangents using existing Accelerate sparse storage")
    args = parser.parse_args()
    traces = json.loads((args.reference_dir / "experiment.json").read_text())
    observed = json.loads((args.reference_dir / "benchmark.json").read_text())
    if (traces["source"] != SOURCE or observed["source"] != SOURCE
            or traces["source_pdf_sha256"] != observed["source_pdf_sha256"]):
        raise ValueError("expected equivalent ABS curve and geometry references")
    reuse_tangent = not args.rebuild_every_iteration
    structure = args.reuse_factorization_structure
    report = {"source": SOURCE, "source_pdf_sha256": traces["source_pdf_sha256"],
              "constitutive_model": "elastic St. Venant–Kirchhoff, undeformed imperfect reference",
              "tube_boundary_conditions": "fixed lower end, prescribed upper axial displacement, free transverse top",
              "reuse_tangent": reuse_tangent, "reuse_factorization_structure": structure,
              "beam": beam_validation(args.accelerate_library, reuse_tangent, reuse_factorization_structure=structure),
              "abs_cases": abs_validation(observed, args.accelerate_library, reuse_tangent,
                                          reuse_factorization_structure=structure)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    file = args.output_dir / "benchmark.json"
    file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_comparison(report, traces, args.output_dir / "comparison.png")
    print(file)


if __name__ == "__main__":
    main()

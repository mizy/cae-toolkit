#!/usr/bin/env python3
"""Test frictionless platen seating against a stepped-bar reference and three tubes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from assembly import assemble, elasticity_D
from benchmark_elliptical_tube_strain import gauge_boxes
from benchmark_elliptical_tube_transfer import MODULI_MPA, POISSON, SOURCE, WINDOW, loading_stiffness, sweep_tube
from boundary import face_nodes
from mesh_tet import TetMesh, build_tet_mesh
from platen_contact import prepare_platen
from stress_probe import compile_stress_probes


GAPS_MM = (0.05, 0.15, 0.30, 0.50)
SPECIMENS = ("EHS10", "EHS01", "EHS16")


def linear_solid(mesh, modulus, poisson):
    modulus_pa = modulus * 1e6
    start = perf_counter()
    stiffness, _ = assemble(mesh.nodes, mesh.elements, elasticity_D(modulus_pa, poisson), mesh.order)
    fixed = (3 * face_nodes(mesh.nodes, "z_min")[:, None] + np.arange(3)).ravel()
    top = face_nodes(mesh.nodes, "z_max")
    driving = 3 * top + 2
    kernel = prepare_platen(stiffness, fixed, driving)
    return kernel, stiffness, top, driving, perf_counter() - start


def stepped_bar_reference():
    """Check independent closed-form forces on two bars with a 0.16 mm gap."""
    first = build_tet_mesh("box:4,4,40", 4, 2, "mm")
    second = build_tet_mesh("box:8,4,40", 4, 2, "mm")
    mesh = TetMesh(np.vstack((first.nodes, second.nodes + [0.012, 0, 0])),
                   np.vstack((first.elements, second.elements + len(first.nodes))), 2, "mm", "two-bars")
    kernel, stiffness, top, driving, _ = linear_solid(mesh, 2400, 0)
    first_bar = mesh.nodes[top, 0] < .010
    bar_gaps_mm = np.array([0., .16])
    gap = np.where(first_bar, bar_gaps_mm[0], bar_gaps_mm[1]) / 1000
    bars = np.array([2400 * 4 * 4 / 40, 2400 * 8 * 4 / 40])
    samples = []
    for travel_mm in (0., .08, .15, .16, .20, .30):
        loads, separation = kernel.solve(travel_mm / 1000, gap)
        measured = np.array([loads[first_bar].sum(), loads[~first_bar].sum()])
        expected = bars * np.maximum(travel_mm - bar_gaps_mm, 0.)
        displacement = kernel.displacement(loads)
        residual = stiffness @ displacement
        residual[driving] += loads
        force_error = np.max(np.abs(measured - expected))
        equilibrium = np.linalg.norm(residual[kernel.free]) / max(1., np.linalg.norm(loads))
        if force_error > 1e-7 or equilibrium > 1e-8:
            raise RuntimeError("platen forces disagreed with the independent stepped-bar reference")
        samples.append({"travel_mm": travel_mm, "analytic_forces_n": expected.tolist(),
                        "computed_forces_n": measured.tolist(), "relative_equilibrium_residual": equilibrium,
                        "minimum_separation_m": float(separation.min())})
    return samples


def seating_sweep(kernel, gap_mm, specimen, rigid_stiffness, *, window=WINDOW):
    high_force = window[1] * specimen["published_peak_n"]
    max_travel = 1.2 * high_force / rigid_stiffness + float(np.max(gap_mm))
    motion = np.linspace(0, max_travel, 41)
    force_n, touching, max_separation_mm, elapsed = [], [], [], []
    previous_reaction = None
    gap = gap_mm / 1000
    for travel in motion:
        start = perf_counter()
        reactions, separation = kernel.solve(travel / 1000, gap, previous_reaction)
        previous_reaction = reactions
        elapsed.append(perf_counter() - start)
        force_n.append(float(reactions.sum()))
        touching.append(int(np.count_nonzero(separation <= 1e-10)))
        max_separation_mm.append(float(1000 * separation.max()))
    if np.any(np.diff(force_n) < -1e-7):
        raise RuntimeError("platen work is inconsistent with a monotone compressive reaction")
    curve = {"force_n": force_n, "platen_displacement_mm": motion.tolist(), "published_peak_n": specimen["published_peak_n"]}
    fitted = loading_stiffness(curve, window)
    seated = next((i for i, count in enumerate(touching) if count == len(gap_mm)), None)
    slope = np.diff(force_n) / np.diff(motion)
    within_tolerance = np.abs(slope / rigid_stiffness - 1) <= .001
    stable = np.flatnonzero(np.logical_and.accumulate(within_tolerance[::-1])[::-1])
    stable_force = force_n[stable[0]] if len(stable) else None
    return {**curve, "window_stiffness_n_per_mm": fitted["stiffness_n_per_mm"], "window_offset_mm": fitted["offset_mm"],
            "relative_stiffness_change": fitted["stiffness_n_per_mm"] / rigid_stiffness - 1,
            "fully_seated_sample_force_n": force_n[seated] if seated is not None else None,
            "stable_tangent_sample_force_n": stable_force,
            "stable_before_window": stable_force is not None and stable_force <= window[0]*specimen["published_peak_n"],
            "touching_node_count": touching, "maximum_remaining_gap_mm": max_separation_mm,
            "median_contact_update_seconds": float(np.median(elapsed))}


def local_slopes(kernel, probes, specimen, gap_mm, curve):
    modulus = MODULI_MPA[specimen["batch"]]
    elasticity = elasticity_D(modulus * 1e6, POISSON)
    trial_forces = np.array(WINDOW) * specimen["published_peak_n"]
    travel_mm = np.interp(trial_forces, curve["force_n"], curve["platen_displacement_mm"])
    strains, pressures = [], []
    for travel in travel_mm:
        reaction, _ = kernel.solve(travel / 1000, gap_mm / 1000)
        displacement = kernel.displacement(reaction)
        pressures.append(reaction.sum() / specimen["table_area_mm2"])
        state = {}
        for name, probe in probes.items():
            xx, yy, zz, *_ = probe.evaluate(displacement, elasticity, 1e-6)["mean_stress_tensor"]
            state[name] = (POISSON*(xx+yy) - zz) * 1e6 / modulus
        strains.append(state)
    expected = trial_forces / specimen["table_area_mm2"]
    if not np.allclose(pressures, expected, rtol=1e-5):
        raise RuntimeError("the requested probe loads did not match the interpolated platen travel")
    return {name: float((strains[1][name]-strains[0][name]) / (pressures[1]-pressures[0])) for name in probes}


def tube_cases(experiment, previous):
    result = {}
    for name in SPECIMENS:
        case = experiment[name]
        mesh, _ = sweep_tube(case["measured_mm"], 96, 16)
        kernel, _, top, _, setup_seconds = linear_solid(mesh, MODULI_MPA[case["batch"]], POISSON)
        expected = previous["specimens"][name]["measured_geometry"]["stiffness_n_per_mm"]
        experiment_fit = loading_stiffness(case, WINDOW)
        measured = experiment_fit["stiffness_n_per_mm"]
        flat = seating_sweep(kernel, np.zeros(len(top)), case, expected)
        if abs(flat["relative_stiffness_change"]) > 1e-7:
            raise RuntimeError("zero-gap contact disagreed with the previous uniform displacement benchmark")
        tilt_sweeps = {}
        boxes = gauge_boxes(case["measured_mm"])
        probes = dict(zip(boxes, compile_stress_probes(mesh, list(boxes.values()), 1000), strict=True))
        flat_slopes = local_slopes(kernel, probes, case, np.zeros(len(top)), flat)
        gauge_comparisons = {}
        for axis, coordinate in zip(("major", "minor"), mesh.nodes[top, :2].T, strict=True):
            fraction = (coordinate - coordinate.min()) / np.ptp(coordinate)
            tilt_sweeps[axis] = {}
            for gap in GAPS_MM:
                response = seating_sweep(kernel, gap*fraction, case, expected)
                response["relative_difference_from_experiment"] = response["window_stiffness_n_per_mm"] / measured - 1
                tilt_sweeps[axis][f"{gap:g}"] = response
            slopes = local_slopes(kernel, probes, case, GAPS_MM[-1]*fraction, response)
            gauge_comparisons[axis] = {site: slopes[site] / flat_slopes[site] - 1 for site in probes}
        result[name] = {"dofs": 3*len(mesh.nodes), "contact_nodes": len(top), "solver": kernel.solver,
                        "prep_seconds": setup_seconds, "flat": flat, "tilt": tilt_sweeps,
                        "measured_window_stiffness_n_per_mm": measured,
                        "measured_window_offset_mm": experiment_fit["offset_mm"],
                        "max_gap_relative_local_strain_slope_change": gauge_comparisons,
                        "flat_relative_difference_from_experiment": expected / measured - 1}
        variation = max(abs(v["relative_stiffness_change"]) for axis in tilt_sweeps.values() for v in axis.values())
        print(f"{name}: prep {setup_seconds:.2f} s, {len(top)} contact nodes, maximum window change {variation:.2%}", flush=True)
    return result


def main():
    """@entry Benchmark frictionless nodal seating on published geometry, without gap fitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    experiment = json.loads(args.experiment.read_text())
    previous = json.loads(args.reference.read_text())
    if experiment["source"] != SOURCE or previous["source"] != SOURCE:
        raise ValueError("expected the McCann et al. curves and elliptical tube reference")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    analytic = stepped_bar_reference()
    print("stepped-bar reference passed", flush=True)
    studies = tube_cases(experiment["cases"], previous)
    record = {"source": SOURCE, "force_window_peak_fraction": WINDOW,
              "model": "Small-strain frictionless nodal contact against a rigid platen; fixed bottom",
              "gap_assumption": "Linear ramps across the major or minor axis, not fitted to the printed parts",
              "tested_gap_ranges_mm": GAPS_MM, "stepped_bar_reference": analytic, "specimens": studies}
    path = args.output_dir / "benchmark.json"
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    print(path)


if __name__ == "__main__":
    main()

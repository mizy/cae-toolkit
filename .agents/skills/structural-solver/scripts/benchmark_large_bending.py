#!/usr/bin/env python3
"""Verify large-rotation cantilever bending against the planar elastica."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad_vec, solve_ivp
from scipy.optimize import brentq

from assembly import elasticity_D
from mesh_tet import tet10_from_hexes
from nonlinear_solid import PathConvergenceError, TotalLagrangianSolid, solve_displacement_path


SOURCE = "https://ntrs.nasa.gov/api/citations/19940028397/downloads/19940028397.pdf"
LENGTH_MM, THICKNESS_MM, WIDTH_MM = 120., 3., 4.
YOUNG_MPA = 2400.
GRIDS = {"coarse": (24, 2, 2), "medium": (48, 2, 2), "fine": (72, 4, 2)}
TARGETS = np.linspace(.04, .64, 16)


def _arc_integrand(t, tip_angle):
    # theta = tip_angle*(1-t²) removes the free-end square-root singularity.
    half_gap = .5 * tip_angle * t**2
    weight = 2 * np.sqrt(tip_angle / (np.cos(tip_angle - half_gap) * np.sinc(half_gap / np.pi)))
    angle = tip_angle - 2 * half_gap
    return weight * np.array([1., np.cos(angle), np.sin(angle)])


def elastica(deflection_fraction, stations):
    """Solve the inextensible clamped elastica with a force in the fixed Y direction."""
    if not 0 < deflection_fraction < 1:
        raise ValueError("the deflection fraction must be between zero and one")

    def integral(phi):
        value, _ = quad_vec(lambda t: _arc_integrand(t, phi), 0., 1., epsabs=1e-12)
        return value

    def residual(phi):
        length, _, vertical = integral(phi)
        return vertical / length - deflection_fraction

    angle = brentq(residual, 1e-9, np.pi / 2 - 1e-9, xtol=1e-12)
    whole = integral(angle)
    length, horizontal, vertical = whole
    # The first integral gives P L² / (E I) = (arc integral)² / 2.
    load = .5 * length**2
    profile = solve_ivp(lambda t, _: _arc_integrand(t, angle), (0., 1.), np.zeros(3),
                        dense_output=True, atol=1e-12, rtol=1e-11)
    if not profile.success:
        raise RuntimeError("could not integrate the elastica profile")
    coordinates = []
    for station in stations:
        if station == 0:
            coordinates.append([0., 0.])
        elif station == 1:
            coordinates.append([horizontal / length, vertical / length])
        else:
            sample = brentq(lambda t: profile.sol(t)[0] / profile.y[0, -1] - (1 - station), 0., 1.)
            coordinates.append(((profile.y[1:, -1] - profile.sol(sample)[1:]) / length).tolist())
    return load, angle, np.asarray(coordinates)


def beam_mesh(counts, section_scale=1.):
    nx, ny, nz = counts
    axis = (np.linspace(0, LENGTH_MM, nx + 1),
            np.linspace(-THICKNESS_MM / 2, THICKNESS_MM / 2, ny + 1) * section_scale,
            np.linspace(-WIDTH_MM / 2, WIDTH_MM / 2, nz + 1) * section_scale)
    points = np.stack(np.meshgrid(*axis, indexing="ij"), axis=-1).reshape(-1, 3) / 1000
    grid = np.arange(len(points)).reshape(nx + 1, ny + 1, nz + 1)
    cells = np.stack((grid[:-1, :-1, :-1], grid[:-1, :-1, 1:], grid[:-1, 1:, :-1], grid[:-1, 1:, 1:],
                      grid[1:, :-1, :-1], grid[1:, :-1, 1:], grid[1:, 1:, :-1], grid[1:, 1:, 1:]), axis=-1)
    mesh, _ = tet10_from_hexes(points, cells, "mm", "elastica-cantilever")
    return mesh


def run_grid(counts, library, section_scale=1.):
    start = perf_counter()
    mesh = beam_mesh(counts, section_scale)
    length_m = LENGTH_MM / 1000
    x, y, z = mesh.nodes.T
    neutral = np.isclose(y, 0., atol=1e-14, rtol=0)
    root = np.flatnonzero(x == 0)
    tip = np.flatnonzero(np.isclose(x, length_m, atol=1e-14, rtol=0) & neutral)
    center = np.flatnonzero(neutral & np.isclose(z, 0., atol=1e-14, rtol=0))
    center = center[np.argsort(x[center])]
    stations = x[center] / length_m
    stations[0], stations[-1] = 0., 1.
    support_dofs = (3 * root[:, None] + np.arange(3)).ravel()
    driver_dofs = 3 * tip + 1
    fixed = np.r_[support_dofs, driver_dofs]
    motion = np.r_[np.zeros(len(support_dofs)), np.full(len(tip), length_m)]
    model = TotalLagrangianSolid(mesh, elasticity_D(YOUNG_MPA * 1e6, 0.))
    prep_s = perf_counter() - start
    start = perf_counter()
    stopped = None
    try:
        steps = solve_displacement_path(model, fixed, motion, TARGETS, accelerate_library=library,
                                        reuse_factorization_structure=library is not None)
    except PathConvergenceError as error:
        stopped = {"failed_fraction": error.failed_scale, "reason": str(error.__cause__)}
        steps = error.steps
    solve_s = perf_counter() - start
    inertia_mm4 = WIDTH_MM * THICKNESS_MM**3 * section_scale**4 / 12
    force_scale = YOUNG_MPA * inertia_mm4 / LENGTH_MM**2
    samples = []
    for step in steps[1:]:
        force = step.state.force_n
        displacement = step.displacement_m.reshape(-1, 3)
        current = mesh.nodes + displacement
        total = force[driver_dofs].sum()
        support = force[support_dofs].reshape(-1, 3)
        force_residual = np.linalg.norm(support.sum(axis=0) + [0., total, 0.])
        root_moment = np.cross(current[root], support).sum(axis=0)
        tip_forces = np.column_stack((np.zeros(len(tip)), force[driver_dofs], np.zeros(len(tip))))
        tip_moment = np.cross(current[tip], tip_forces).sum(axis=0)
        moment_residual = np.linalg.norm(root_moment + tip_moment)
        p, angle, profile = elastica(step.scale, stations)
        centerline = current[center, :2] / length_m
        samples.append({
            "tip_displacement_mm": float(step.scale * LENGTH_MM), "requested": bool(step.scale in TARGETS),
            "reaction_n": float(total), "reference_reaction_n": float(force_scale * p),
            "relative_reaction_error": float(total / (force_scale * p) - 1),
            "tip_x_mm": float(centerline[-1, 0] * LENGTH_MM),
            "reference_tip_x_mm": float(profile[-1, 0] * LENGTH_MM),
            "reference_tip_angle_deg": float(np.rad2deg(angle)),
            "maximum_centerline_error_mm": float(np.linalg.norm(centerline - profile, axis=1).max() * LENGTH_MM),
            "force_balance_n": float(force_residual), "moment_balance_nm": float(moment_residual),
            "force_balance_relative": float(force_residual / abs(total)),
            "moment_balance_relative": float(moment_residual / (abs(total) * length_m)),
            "free_relative_residual": step.free_relative_residual, "min_deformation_jacobian": step.state.min_det_f,
            "max_green_strain_norm": step.state.max_strain_norm,
            "newton_solves": step.newton_solves, "tangent_builds": step.tangent_builds,
            "symbolic_refactors": step.symbolic_refactors,
        })
    if samples:
        samples[-1]["final_centerline_mm"] = (centerline * LENGTH_MM).tolist()
        samples[-1]["reference_final_centerline_mm"] = (profile * LENGTH_MM).tolist()
    requested = [row for row in samples if row["requested"]]
    return {
        "grid": counts, "elements": len(mesh.elements), "dofs": model.dof_count, "driver_nodes": len(tip),
        "prep_seconds": prep_s, "solve_seconds": solve_s, "convergence_failure": stopped, "path": samples,
        "requested_steps_reached": len(requested), "inserted_steps": len(samples) - len(requested),
        "max_requested_reaction_error": max((abs(row["relative_reaction_error"]) for row in requested), default=None),
        "max_requested_centerline_error_mm": max((row["maximum_centerline_error_mm"] for row in requested), default=None),
    }


def plot(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (forces, shape, errors) = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    colors = {"coarse": "#BC6943", "medium": "#6C7093", "fine": "#256F82"}
    last_grid = list(report)[-1]
    terminal = report[last_grid]["path"][-1]
    forces.plot([s["tip_displacement_mm"] for s in report[last_grid]["path"]],
                [s["reference_reaction_n"] for s in report[last_grid]["path"]], color="#283139", label="Elastica")
    points = np.array(terminal["reference_final_centerline_mm"])
    shape.plot(points[:, 0], points[:, 1], color="#283139", lw=2, label="Elastica")
    for name, row in report.items():
        steps = row["path"]
        forces.plot([s["tip_displacement_mm"] for s in steps], [s["reaction_n"] for s in steps], "o",
                    markersize=3, color=colors[name], label=f"{name.capitalize()} T10")
        curve = np.array(steps[-1]["final_centerline_mm"])
        shape.plot(curve[:, 0], curve[:, 1], "--", color=colors[name], lw=1.2, label=f"{name.capitalize()} T10")
        errors.plot([s["tip_displacement_mm"] for s in steps],
                    [100 * s["relative_reaction_error"] for s in steps],
                    color=colors[name], marker="o", markersize=2.5, label=f"{name.capitalize()} T10")
    forces.set(title="Cantilever tip reaction", xlabel="Tip displacement (mm)", ylabel="Reaction (N)")
    shape.set(title="Final centerline", xlabel="X (mm)", ylabel="Y (mm)", aspect="equal")
    errors.set(title="T10 compared with elastica", xlabel="Tip displacement (mm)", ylabel="Reaction difference (%)")
    errors.axhline(0., lw=.8, color="#283139")
    for panel in (forces, shape, errors):
        panel.grid(alpha=.22)
        panel.legend(frameon=False, fontsize=8)
    fig.savefig(output, dpi=175)
    plt.close(fig)


def compare_grids(results):
    completed = [(name, grid) for name, grid in results.items() if grid["convergence_failure"] is None]
    comparisons = []
    for (name_a, a), (name_b, b) in zip(completed, completed[1:]):
        first = {step["tip_displacement_mm"]: step for step in a["path"] if step["requested"]}
        second = {step["tip_displacement_mm"]: step for step in b["path"] if step["requested"]}
        shared = first.keys() & second.keys()
        comparisons.append({
            "grids": [name_a, name_b], "matched_requested_steps": len(shared),
            "max_relative_reaction_change": max(abs(second[x]["reaction_n"] / first[x]["reaction_n"] - 1)
                                               for x in shared),
            "maximum_tip_x_change_mm": max(abs(second[x]["tip_x_mm"] - first[x]["tip_x_mm"]) for x in shared),
        })
    return comparisons


def main():
    """@entry Verify a large-rotation 3D path against a fixed-direction elastica."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--accelerate-library", type=Path)
    parser.add_argument("--grids", nargs="+", choices=GRIDS, default=list(GRIDS))
    parser.add_argument("--section-scale", type=float, default=1.,
                        help="scale width and thickness, and maintain the nominal axial mesh size relative to thickness")
    args = parser.parse_args()
    if not np.isfinite(args.section_scale) or args.section_scale <= 0:
        parser.error("--section-scale must be finite and positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"source": SOURCE, "length_mm": LENGTH_MM, "thickness_mm": THICKNESS_MM * args.section_scale,
              "width_mm": WIDTH_MM * args.section_scale,
              "young_modulus_mpa": YOUNG_MPA, "requested_tip_displacement_fractions": TARGETS.tolist(), "grids": {}}
    path = args.output_dir / "benchmark.json"
    for name in args.grids:
        nx, ny, nz = GRIDS[name]
        counts = (max(1, round(nx / args.section_scale)), ny, nz)
        row = run_grid(counts, args.accelerate_library, args.section_scale)
        report["grids"][name] = row
        report["grid_comparisons"] = compare_grids(report["grids"])
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"{name} grid, {row['elements']} elements, {row['requested_steps_reached']} requested steps, "
              f"{row['solve_seconds']:.2f} s, reaction error {row['max_requested_reaction_error']}", flush=True)
    completed = {name: grid for name, grid in report["grids"].items() if grid["convergence_failure"] is None}
    if completed:
        plot(completed, args.output_dir / "comparison.png")


if __name__ == "__main__":
    main()

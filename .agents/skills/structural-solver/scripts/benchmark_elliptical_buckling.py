#!/usr/bin/env python3
"""Compare ideal elastic buckling of T10 columns and printed PLA tubes."""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from assembly import elasticity_D
from benchmark_elliptical_tube_transfer import LENGTH_MM, MODULI_MPA, POISSON, SOURCE, section_area, sweep_tube
from buckling import solve_buckling
from elliptical_resistance import equivalent_diameter_critical_stress_mpa
from mesh_tet import build_tet_mesh


CASES = ("EHS10", "EHS01", "EHS16", "EHS08", "EHS15")
LEVELS = {"coarse": (48, 20), "mid": (72, 28), "fine": (112, 40)}
PRELOAD_MM = 0.05


def compress(mesh, e_mpa, nu, lock_upper, shortening_mm=PRELOAD_MM, *, accelerate_library=None):
    z = mesh.nodes[:, 2]
    lower = np.isclose(z, z.min(), atol=1e-12, rtol=0)
    upper = np.isclose(z, z.max(), atol=1e-12, rtol=0)
    fixed = (lower | upper).repeat(3) if lock_upper else lower.repeat(3)
    top_z = 3 * np.flatnonzero(upper) + 2
    fixed[top_z] = True
    prescribed = np.zeros(3 * len(z))
    prescribed[top_z] = -shortening_mm / 1000
    result = solve_buckling(mesh, elasticity_D(e_mpa * 1e6, nu), np.flatnonzero(fixed), prescribed[fixed],
                            accelerate_library=accelerate_library)
    reaction = result.preload_reactions
    force = float(-reaction[upper, 2].sum())
    balance = float(np.linalg.norm(reaction[lower | upper].sum(axis=0)) / force)
    if (force <= 0 or balance > 1e-8 or result.preload_relative_residual > 1e-8
            or np.max(result.eigen_relative_residuals) > 1e-6):
        raise RuntimeError("compression buckling failed the force or equation check")
    return {
        "preload_n": force, "preload_mm": shortening_mm,
        "elements": len(mesh.elements), "dofs": 3 * len(z),
        "critical_loads_n": (force * result.load_factors).tolist(),
        "load_factors": result.load_factors.tolist(),
        "relative_force_imbalance": balance, "preload_relative_residual": result.preload_relative_residual,
        "eigen_relative_residuals": result.eigen_relative_residuals.tolist(),
        "solve_stage_seconds": result.timings_s, "solve_seconds": sum(result.timings_s.values()),
    }, result.modes


def run_columns(accelerate_library):
    size = 4.0
    e_mpa = 2400.0
    results = []
    for length in (120., 160.):
        expected = 4 * np.pi**2 * e_mpa * (size**4 / 12) / length**2
        for step in (4., 2.5, 1.6):
            start = perf_counter()
            mesh = build_tet_mesh(f"box:{size},{size},{length}", step, 2, "mm")
            mesh_s = perf_counter() - start
            row, _ = compress(mesh, e_mpa, 0., True, accelerate_library=accelerate_library)
            results.append({"length_mm": length, "width_mm": size, "mesh_size_mm": step,
                            "young_modulus_mpa": e_mpa, "poisson_ratio": 0.,
                            "euler_n": expected, "relative_error": row["critical_loads_n"][0] / expected - 1,
                            "mesh_seconds": mesh_s, **row})
    return results


def outer_mode(mesh, mode, dimensions, sectors, layers):
    # These are the exact outer corner nodes in the swept-ring mesh.
    corners = np.arange((layers + 1) * 2 * sectors).reshape(layers + 1, 2, sectors)[:, 0]
    theta = 2 * np.pi * np.arange(sectors) / sectors
    normal = np.column_stack((np.cos(theta) / dimensions[0], np.sin(theta) / dimensions[1]))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    radial = np.sum(mode[corners, :2] * normal, axis=2)
    angle = np.rad2deg(theta)
    height = mesh.nodes[corners[:, 0], 2] * 1000
    row, column = np.unravel_index(np.argmax(np.abs(radial)), radial.shape)
    radial *= np.sign(radial[row, column])
    location = {"theta_deg": float(angle[column]), "z_mm": float(height[row]),
                "distance_to_minor_axis_deg": float(abs(angle[column] % 180 - 90)),
                "normalized_radial_amplitude": float(radial[row, column])}
    return location, (angle, height, radial)


def run_tube(case, output, accelerate_library):
    dims = case["measured_mm"]
    e_mpa = MODULI_MPA[case["batch"]]
    reference_stress = equivalent_diameter_critical_stress_mpa(*dims, e_mpa, POISSON)
    offset_area = section_area(dims)
    levels = {}
    locked_mesh = None
    for level, (sectors, layers) in LEVELS.items():
        start = perf_counter()
        mesh, area_mm2 = sweep_tube(dims, sectors, layers)
        mesh_s = perf_counter() - start
        result, modes = compress(mesh, e_mpa, POISSON, False, accelerate_library=accelerate_library)
        location, surface = outer_mode(mesh, modes[0], dims, sectors, layers)
        levels[level] = {"sectors": sectors, "layers": layers, "mesh_area_mm2": area_mm2,
                         "mesh_seconds": mesh_s, "mode_one_outer_wall_peak": location, **result}
        if level == "mid":
            locked_mesh = mesh
    np.savez_compressed(output, theta_deg=surface[0], z_mm=surface[1], radial_mode=surface[2],
                        nodes_m=mesh.nodes, mode_one=modes[0])
    lock, _ = compress(locked_mesh, e_mpa, POISSON, True, accelerate_library=accelerate_library)
    return {"batch": case["batch"], "measured_dimensions_mm": dims, "young_modulus_mpa": e_mpa,
            "poisson_ratio": POISSON, "published_peak_n": case["published_peak_n"],
            "published_section_area_mm2": case["table_area_mm2"],
            "uniform_offset_section_area_mm2": offset_area,
            "equivalent_diameter_critical_stress_mpa": reference_stress,
            "equivalent_diameter_critical_load_n": reference_stress * offset_area,
            "axial_only_upper_platen": levels, "laterally_locked_upper_platen_mid": lock}


def plot_comparison(cases, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (loads, mode) = plt.subplots(2, 1, figsize=(9, 7), layout="constrained")
    x = np.arange(len(cases))
    rows = list(cases.values())
    for shift, values, label, color in (
        (-0.24, [row["equivalent_diameter_critical_load_n"] for row in rows], "Equivalent diameter, elastic", "#9AA4B2"),
        (0.00, [row["axial_only_upper_platen"]["fine"]["critical_loads_n"][0] for row in rows],
         "T10 first elastic mode", "#236D8B"),
        (0.24, [row["published_peak_n"] for row in rows], "Measured ultimate load", "#D47C40"),
    ):
        loads.bar(x + shift, np.array(values) / 1000, width=.22, label=label, color=color)
    loads.set(xlabel="Printed PLA specimen", ylabel="Axial force (kN)", xticks=x, xticklabels=list(cases))
    loads.set_title("Elastic buckling and measured ultimate load", loc="left")
    loads.legend(loc="upper right", frameon=False, fontsize=8)
    loads.grid(axis="y", alpha=.23)
    loads.set_axisbelow(True)

    chosen = "EHS16" if "EHS16" in cases else next(iter(cases))
    with np.load(output.parent / f"{chosen}-first-mode.npz") as surface:
        angle, height, radial = (surface[key] for key in ("theta_deg", "z_mm", "radial_mode"))
    angle = np.r_[angle, 360.]
    radial = np.column_stack((radial, radial[:, 0]))
    field = mode.pcolormesh(angle, height, radial, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto")
    for pole in (90, 270):
        mode.axvline(pole, ls="--", color="#323232", alpha=.4, linewidth=.9)
    mode.set(xlabel="Circumferential angle (°)", ylabel="Height (mm)",
             xlim=(0, 360), ylim=(0, LENGTH_MM), xticks=np.arange(0, 361, 45))
    mode.set_title(f"{chosen} first T10 mode, outer-wall normal component", loc="left")
    fig.colorbar(field, ax=mode, label="Normalized displacement")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    """@entry Run analytical and published-geometry checks for linear eigenbuckling."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--accelerate-library", type=Path, help="Optional native macOS Cholesky library")
    args = parser.parse_args()
    experiment = json.loads(args.experiment.read_text())
    if experiment["source"] != SOURCE:
        raise ValueError("expected the McCann et al. elliptical tube dataset")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    columns = run_columns(args.accelerate_library)
    cases = {}
    for name in args.cases:
        cases[name] = run_tube(experiment["cases"][name], args.output_dir / f"{name}-first-mode.npz",
                              args.accelerate_library)
        fine = cases[name]["axial_only_upper_platen"]["fine"]
        print(f"{name}: first mode {fine['critical_loads_n'][0]:.1f} N, solve {fine['solve_seconds']:.2f} s",
              flush=True)
    factorization = "Accelerate sparse Cholesky" if args.accelerate_library else "SuperLU"
    results = {"source": SOURCE, "source_pdf_sha256": experiment["pdf_sha256"],
               "machine": platform.machine(), "platform": platform.platform(), "scipy": scipy.__version__,
               "method": "T10 prestress, reused elastic factorization, ARPACK positive reciprocals",
               "factorization": factorization,
               "tube_height_mm": LENGTH_MM, "columns": columns, "tubes": cases}
    (args.output_dir / "benchmark.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    plot_comparison(cases, args.output_dir / "comparison.png")


if __name__ == "__main__":
    main()

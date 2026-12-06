"""Build and compare the FDA sudden-expansion nozzle at throat Re=500."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

THROAT_RADIUS = 0.002
PIPE_RADIUS = 0.006
TAPER_START = -0.062685
THROAT_START = -0.04
X_INLET = -0.105
X_OUTLET = 0.110
CROSS_CENTER = 0.0072
FLOW_RATE = 5.20624e-6
DENSITY = 1056
DYNAMIC_VISCOSITY = 0.0035
THROAT_SPEED = FLOW_RATE / (np.pi * THROAT_RADIUS**2)
THROAT_DYNAMIC_PRESSURE = 0.5 * DENSITY * THROAT_SPEED**2
PRESSURE_DATUM = -0.01999


def radius(x):
    return np.where(
        x >= 0,
        PIPE_RADIUS,
        np.interp(x, [TAPER_START, THROAT_START], [PIPE_RADIUS, THROAT_RADIUS]),
    )


def centers(edges):
    return (edges[1:] + edges[:-1]) * 0.5


def radial_edges(count, inner_count):
    if inner_count is None:
        return np.linspace(0, 2 * CROSS_CENTER, count + 1)
    lo, hi = CROSS_CENTER - 0.0025, CROSS_CENTER + 0.0025
    outer_count = (count - inner_count) // 2
    return np.r_[
        np.linspace(0, lo, outer_count, endpoint=False),
        np.linspace(lo, hi, inner_count, endpoint=False),
        np.linspace(hi, 2 * CROSS_CENTER, outer_count + 1),
    ]


def make_case(output, dt, mesh, wall_flux):
    breakpoints = [X_INLET, TAPER_START, THROAT_START, 0, 0.025, X_OUTLET]
    intervals = [12, 12, 22, 20, 30]
    axial = (
        np.r_[
            np.concatenate(
                [
                    np.linspace(a, b, n, endpoint=False)
                    for a, b, n in zip(
                        breakpoints[:-1], breakpoints[1:], intervals, strict=True
                    )
                ]
            ),
            X_OUTLET,
        ]
        - X_INLET
    )
    x, y, z = edges = [
        np.asarray(axis, dtype=np.float32).astype(float)
        for axis in [
            axial,
            radial_edges(40, 20 if mesh == "throat" else None),
            radial_edges(64, 36 if mesh == "throat" else None),
        ]
    ]
    r2 = (centers(z)[:, None] - CROSS_CENTER) ** 2 + (
        centers(y)[None, :] - CROSS_CENTER
    ) ** 2
    solid = r2[:, :, None] >= radius(centers(x) + X_INLET) ** 2
    transitions = np.flatnonzero(np.diff(np.r_[False, solid.ravel(), False]))
    starts, ends = transitions[::2], transitions[1::2]
    area = np.diff(z)[:, None] * np.diff(y)[None, :]
    open_area = area[~solid[:, :, 0]].sum()
    profile = np.where(solid[:, :, 0], 0, 1 - r2 / PIPE_RADIUS**2)
    profile *= open_area / (area * profile).sum()
    case = {
        "version": 1,
        "grid_cells": [len(edge) - 1 for edge in edges],
        "cell_edges_m": [edge.tolist() for edge in edges],
        "cell_size_m": min(np.diff(edge).min() for edge in edges),
        "time_step_s": dt,
        "max_fractional_volume_imbalance_per_step": 5e-6,
        "geometry": {
            "type": "voxel_body",
            "solid_runs": np.c_[starts, ends - starts].tolist(),
        },
        "density_kg_m3": DENSITY,
        "kinematic_viscosity_m2_s": DYNAMIC_VISCOSITY / DENSITY,
        "inlet_speed_m_s": FLOW_RATE / open_area,
        "axial_inlet_profile": profile.ravel().tolist(),
        "wall": "no_slip",
        "wall_flux": wall_flux,
        "inlet": "uniform",
        "span": "full",
        "outlet_pressure_pa": 0.0,
        "pressure": "learned",
    }
    output.write_text(json.dumps(case, indent=2) + "\n")


def experiment_sections(path):
    lines = iter(path.read_text().splitlines())
    for line in lines:
        if line.startswith("plot-"):
            name, *arguments = line.split()
            values = np.array(
                [next(lines).split() for _ in range(int(next(lines)))], dtype=float
            )
            yield name, arguments, values


def errors(measured, predicted, scale):
    difference = predicted - measured
    return {
        "n": len(measured),
        "rmse_si": float(np.sqrt(np.mean(difference**2))),
        "normalized_rmse": float(np.sqrt(np.mean(difference**2)) / scale),
    }


def compare(field, experiment):
    from scipy.interpolate import RegularGridInterpolator

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from check_field_export import inspect, read_field

    meta, arrays = read_field(field)
    grid_check = inspect(meta, arrays)
    x, y, z = [np.asarray(edge, dtype=float) for edge in meta["cell_edges_m"]]
    xs, ys, zs = (
        centers(x) + X_INLET,
        centers(y) - CROSS_CENTER,
        centers(z) - CROSS_CENTER,
    )
    interpolation = RegularGridInterpolator(
        (zs, ys, xs), arrays["velocity_m_s"][..., 0]
    )
    fluid = arrays["solid_mask"] == 0
    r2 = zs[:, None] ** 2 + ys[None, :] ** 2
    near_wall = fluid & (r2[:, :, None] >= (radius(xs) - 0.00045) ** 2)
    areas = np.diff(z)[:, None] * np.diff(y)[None, :]
    shell_areas = near_wall * areas[:, :, None]
    wall_pressure = (arrays["pressure_pa"] * shell_areas).sum(
        axis=(0, 1)
    ) / shell_areas.sum(axis=(0, 1))
    p_datum = np.interp(PRESSURE_DATUM, xs, wall_pressure)
    q = (arrays["u_xface_m_s"] * areas[:, :, None]).sum(axis=(0, 1))
    by_experiment = {}
    for path in sorted(experiment.glob("PIV_Sudden_Expansion_500_*.txt")):
        summary = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "axial_profiles": [],
        }
        for name, arguments, values in experiment_sections(path):
            position, measured = values.T
            if name == "plot-z-distribution-axial-velocity":
                predicted = interpolation(
                    np.c_[np.zeros_like(position), np.zeros_like(position), position]
                )
                summary["centerline"] = {
                    **errors(measured, predicted, THROAT_SPEED),
                    "rows_m_measured_predicted": np.c_[
                        position, measured, predicted
                    ].tolist(),
                }
            if name == "plot-profile-axial-velocity-at-z":
                station = float(arguments[0])
                # Keep PIV points away from the voxelized wall, where interpolation can mix solids.
                keep = abs(position) < radius(station) - 0.00045
                predicted = interpolation(
                    np.c_[
                        np.zeros(keep.sum()),
                        position[keep],
                        np.full(keep.sum(), station),
                    ]
                )
                summary["axial_profiles"].append(
                    {
                        "station_m": station,
                        **errors(measured[keep], predicted, THROAT_SPEED),
                        "rows_m_measured_predicted": np.c_[
                            position[keep], measured[keep], predicted
                        ].tolist(),
                    }
                )
            if name == "plot-wall-distribution-pressure" and len(values) > 1:
                # A tap at the abrupt change has no unique matching radius on this lattice.
                keep = abs(position) >= 0.002
                observed = measured - np.interp(PRESSURE_DATUM, position, measured)
                predicted = np.interp(position, xs, wall_pressure) - p_datum
                pressure_ends = [-0.07696, -0.008]
                dp_measured = -np.diff(np.interp(pressure_ends, position, measured))[0]
                dp_predicted = -np.diff(np.interp(pressure_ends, xs, wall_pressure))[0]
                summary["wall_pressure_proxy"] = {
                    **errors(observed[keep], predicted[keep], THROAT_DYNAMIC_PRESSURE),
                    "rows_m_measured_predicted": np.c_[
                        position[keep], observed[keep], predicted[keep]
                    ].tolist(),
                    "pressure_drop_stations_m": pressure_ends,
                    "pressure_drop_measured_pa": float(dp_measured),
                    "pressure_drop_predicted_pa": float(dp_predicted),
                }
        by_experiment[path.stem.rsplit("_", 1)[-1]] = summary
    if not by_experiment:
        raise ValueError("no official FDA Re=500 experiment files found")
    return {
        "step": meta["step"],
        "time_s": meta["time_s"],
        "grid_cells": meta["grid_cells"],
        "solver_revision": meta["solver_revision"],
        "device": meta["device"],
        "tolerance_s_inv": meta["divergence_tolerance_s_inv"],
        "wall_flux": meta["run"]["case"].get("wall_flux", "linear"),
        "fluid": {
            "density_kg_m3": DENSITY,
            "viscosity_pa_s": DYNAMIC_VISCOSITY,
            "target_flow_m3_s": FLOW_RATE,
        },
        "throat_re": DENSITY * THROAT_SPEED * (2 * THROAT_RADIUS) / DYNAMIC_VISCOSITY,
        "throat_mean_speed_m_s": THROAT_SPEED,
        "mass_conservation": {
            **grid_check,
            "inlet_m3_s": float(q[0]),
            "outlet_m3_s": float(q[-1]),
            "max_section_flow_difference_fraction": float(np.max(abs(q - q[0])) / q[0]),
        },
        "wall_pressure_datum_m": PRESSURE_DATUM,
        "experiments": by_experiment,
    }


def main():  # @entry
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("case")
    generate.add_argument("output", type=Path)
    generate.add_argument("--dt", type=float, default=0.00025)
    generate.add_argument("--mesh", choices=("uniform", "throat"), default="uniform")
    generate.add_argument(
        "--wall-flux", choices=("linear", "quadratic"), default="quadratic"
    )
    report = sub.add_parser("compare")
    for name in ["field", "experiment", "output"]:
        report.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "case":
        make_case(args.output, args.dt, args.mesh, args.wall_flux)
    else:
        args.output.write_text(
            json.dumps(compare(args.field, args.experiment), indent=2) + "\n"
        )


if __name__ == "__main__":
    main()

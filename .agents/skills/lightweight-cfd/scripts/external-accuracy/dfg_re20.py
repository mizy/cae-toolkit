"""@entry Run and audit the native MAC solver on the DFG 2D-1 cylinder benchmark."""

import argparse
import base64
import json
import math
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from dfg_immersed_cylinder import audit_cylinder_wall, register_cylinder

LENGTH, HEIGHT, DIAMETER, SPAN = 2.2, 0.41, 0.1, 0.16
CX, CY = 0.2, 0.2
MEAN, DENSITY, VISCOSITY, DT = 0.2, 1.0, 0.001, 0.004
NX, NY, NZ = 96, 40, 8
MAX_DIVERGENCE = 0.000625
REFERENCE = {
    "featflow_url": "https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html",
    "schaefer_turek_url": "https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/SchaeferTurek1996.pdf",
    "spectral": {"cd": 5.57953523384, "cl": 0.010618948146, "dp_pa": 0.11752016697},
    "table_3_intervals": {
        "cd": [5.57, 5.59],
        "cl": [0.0104, 0.0110],
        "dp_pa": [0.1172, 0.1176],
        "wake_length_m": [0.0842, 0.0852],
    },
}


def centres(edges):
    return 0.5 * (edges[1:] + edges[:-1])


def graded_edges(start, end, cells, near_width, reverse=False):
    """Geometric widths starting at near_width, widening away from the cylinder."""
    low, high = 1.0, 2.0
    for _ in range(50):
        ratio = 0.5 * (low + high)
        if near_width * sum(ratio**i for i in range(cells)) < end - start:
            low = ratio
        else:
            high = ratio
    widths = near_width * high ** np.arange(cells)
    if reverse:
        widths = widths[::-1]
    edges = np.r_[start, start + np.cumsum(widths)]
    edges[-1] = end
    return edges


def make_case(grid, max_divergence=MAX_DIVERGENCE):
    if grid == "10mm":
        x = np.r_[
            np.linspace(0, 0.10, 9)[:-1],
            np.linspace(0.10, 0.46, 37)[:-1],
            graded_edges(0.46, LENGTH, 52, 0.01),
        ]
        y = np.r_[
            np.linspace(0, 0.13, 14)[:-1],
            np.linspace(0.13, 0.27, 15)[:-1],
            np.linspace(0.27, HEIGHT, 14),
        ]
    else:
        x = np.r_[
            np.linspace(0, 0.102, 11)[:-1],
            np.linspace(0.102, 0.438, 49)[:-1],
            graded_edges(0.438, LENGTH, 38, 0.007),
        ]
        y = np.r_[
            graded_edges(0, 0.137, 11, 0.007, reverse=True)[:-1],
            np.linspace(0.137, 0.263, 19)[:-1],
            graded_edges(0.263, HEIGHT, 11, 0.007),
        ]
    z = np.linspace(0, SPAN, NZ + 1)
    inside = (centres(x)[None, :] - CX) ** 2 + (centres(y)[:, None] - CY) ** 2 < (
        DIAMETER / 2
    ) ** 2
    runs = []
    for k in range(NZ):
        for j, row in enumerate(inside):
            cells = np.flatnonzero(row)
            if cells.size:
                runs.append([int(cells[0]) + NX * (j + NY * k), int(cells.size)])
    return {
        "version": 1,
        "grid_cells": [NX, NY, NZ],
        "cell_edges_m": [x.tolist(), y.tolist(), z.tolist()],
        "cell_size_m": float(min(np.min(np.diff(a)) for a in (x, y, z)) * (1 - 2e-5)),
        "time_step_s": DT,
        "max_fractional_volume_imbalance_per_step": max_divergence * DT,
        "geometry": {"type": "voxel_body", "solid_runs": runs},
        "density_kg_m3": DENSITY,
        "kinematic_viscosity_m2_s": VISCOSITY,
        "inlet_speed_m_s": MEAN,
        "inlet": "parabolic",
        "wall": "no_slip",
        "span": "full",
        "outlet_pressure_pa": 0,
        "pressure": "learned",
        "wall_flux": "quadratic",
    }


def data_array(root, name):
    item = root.find(f'.//DataArray[@Name="{name}"]')
    payload = base64.b64decode(item.text)
    if int.from_bytes(payload[:4], "little") != len(payload) - 4:
        raise ValueError(f"incomplete field array {name}")
    return payload[4:]


def wake_end(x_face, u):
    tail = np.flatnonzero(x_face > CX + DIAMETER / 2)
    deepest = tail[np.argmin(u[tail])]
    if u[deepest] >= 0:
        return None
    for i in range(deepest, len(u) - 1):
        if u[i + 1] >= 0:
            return float(
                x_face[i] - u[i] * (x_face[i + 1] - x_face[i]) / (u[i + 1] - u[i])
            )
    return None


def inspect(field_path, replay):
    root = ET.parse(field_path).getroot()
    manifest = json.loads(data_array(root, "manifest_utf8"))
    for key in ("step", "solver_revision", "accepted_batches_fnv1a64"):
        expected = replay["steps" if key == "step" else key]
        if manifest[key] != expected:
            raise ValueError(f"field and steady replay disagree on {key}")
    x, y, z = (np.array(axis, dtype=float) for axis in manifest["cell_edges_m"])
    dx, dy, dz = (np.diff(axis) for axis in (x, y, z))
    u = (
        np.frombuffer(data_array(root, "u_xface_m_s"), "<f4")
        .astype(float)
        .reshape(NZ, NY, NX + 1)
    )
    v = (
        np.frombuffer(data_array(root, "v_yface_m_s"), "<f4")
        .astype(float)
        .reshape(NZ, NY + 1, NX)
    )
    w = (
        np.frombuffer(data_array(root, "w_zface_m_s"), "<f4")
        .astype(float)
        .reshape(NZ + 1, NY, NX)
    )
    p = (
        np.frombuffer(data_array(root, "pressure_pa"), "<f4")
        .astype(float)
        .reshape(NZ, NY, NX)
    )
    solid = (
        np.frombuffer(data_array(root, "solid_mask"), np.uint8)
        .reshape(NZ, NY, NX)
        .astype(bool)
    )
    if not all(np.isfinite(a).all() for a in (u, v, w, p)):
        raise ValueError("nonfinite field in accepted replay")
    np.testing.assert_array_equal(v[:, [0, -1]], 0)
    np.testing.assert_array_equal(w[0], w[-1])
    if manifest["body_wall_method"] == "voxel_faces":
        for axis, speed in enumerate((u, v, w)):
            face = np.moveaxis(speed, 2 - axis, -1)
            mask = np.moveaxis(solid, 2 - axis, -1)
            np.testing.assert_array_equal(face[..., :-1][mask], 0)
            np.testing.assert_array_equal(face[..., 1:][mask], 0)

    # Integrate the continuous polynomial over each strip independently of Rust.
    eta = y / y[-1]
    strip = MEAN * np.diff(3 * eta**2 - 2 * eta**3) / np.diff(eta)
    inlet_error = float(np.max(abs(u[:, :, 0] - strip)))
    if inlet_error > 3e-7:
        raise ValueError(f"exported inlet strip profile mismatch: {inlet_error} m/s")
    area = dz[:, None] * dy[None, :]
    q = np.einsum("kji,kj->i", u, area) / z[-1]
    target = MEAN * HEIGHT
    div = (
        np.diff(u, axis=2) / dx[None, None, :]
        + np.diff(v, axis=1) / dy[None, :, None]
        + np.diff(w, axis=0) / dz[:, None, None]
    )
    div_max = float(np.max(abs(div[~solid])))
    projected = (
        ~solid if manifest["body_wall_method"] == "voxel_faces" else np.ones_like(solid)
    )
    if (
        float(np.max(abs(div[projected])))
        > manifest["divergence_tolerance_s_inv"] + 5e-5
    ):
        raise ValueError("reconstructed fluid divergence exceeds projection tolerance")

    xc, yc = centres(x), centres(y)
    rows = [int(np.searchsorted(yc, CY)) - 1, int(np.searchsorted(yc, CY))]
    p_mean = p.mean(axis=0)
    probes = {}
    for label, probe_x, side in (
        ("front", CX - DIAMETER / 2, -1),
        ("rear", CX + DIAMETER / 2, 1),
    ):
        vals = []
        for j in rows:
            outside = np.flatnonzero((side * (xc - probe_x) >= 0) & ~solid[0, j])
            a, b = outside[:2] if side > 0 else outside[-2:]
            vals.append(
                p_mean[j, a]
                + (p_mean[j, b] - p_mean[j, a]) * (probe_x - xc[a]) / (xc[b] - xc[a])
            )
        probes[label] = float(np.interp(CY, yc[rows], vals))
    u_mean = u.mean(axis=0)
    u_center = np.array(
        [np.interp(CY, yc[rows], u_mean[rows, i]) for i in range(NX + 1)]
    )
    x_end = wake_end(x, u_center)
    dp = probes["front"] - probes["rear"]
    force = replay["steady"]["final_flow"]
    scale = 0.5 * DENSITY * MEAN**2 * DIAMETER * float(z[-1])
    values = {
        "cd": force["drag_n"] / scale,
        "cl": force["lift_n"] / scale,
        "dp_pa": dp,
        "wake_length_m": None if x_end is None else x_end - (CX + DIAMETER / 2),
    }
    comparison = {
        "values": values,
        "error_from_spectral_reference": {
            name: {
                "signed": values[name] - ref,
                "absolute_relative": abs(values[name] / ref - 1),
            }
            for name, ref in REFERENCE["spectral"].items()
        },
        "inside_original_intervals": {
            name: values[name] is not None and bounds[0] <= values[name] <= bounds[1]
            for name, bounds in REFERENCE["table_3_intervals"].items()
        },
        "pressure_probe_pa": probes,
        "wake_end_centerline_proxy_m": x_end,
        "wake_min_centerline_u_m_s": float(np.min(u_center[x > CX + DIAMETER / 2])),
        "downstream_centerline_u": [
            [float(xi - (CX + DIAMETER / 2)), float(ui)]
            for xi, ui in zip(x, u_center)
            if xi >= CX + DIAMETER / 2
        ],
        "raster_area_m2": float(np.sum(solid[0] * dy[:, None] * dx[None, :])),
        "circle_area_m2": math.pi * (DIAMETER / 2) ** 2,
        "mass_conservation": {
            "inlet_per_span_m2_s": float(q[0]),
            "outlet_per_span_m2_s": float(q[-1]),
            "max_flux_error_over_all_sections_fraction": float(
                np.max(abs(q - target)) / target
            ),
            "final_inout_flux_mismatch_fraction": float(abs(q[-1] - q[0]) / target),
            "inlet_max_strip_error_m_s": inlet_error,
            "final_max_abs_fluid_divergence_s_inv": div_max,
        },
    }
    if manifest["body_wall_method"] == "immersed_direct_forcing":
        comparison["side_wall_quadrature"] = audit_cylinder_wall(
            replay["case"],
            (x, y, z),
            (u, v, w),
            (CX, CY),
            DIAMETER,
            MEAN,
        )
    return comparison


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run(solver, out, grid, max_time, max_divergence, immersed_wall):
    out.mkdir(parents=True, exist_ok=True)
    case_path, policy_path = out / "case.json", out / "steady-policy.json"
    record_path, field_path = out / "steady-replay.json", out / "accepted.vtr"
    case = make_case(grid, max_divergence)
    if immersed_wall:
        register_cylinder(case, out / "periodic-cylinder.stl", (CX, CY), DIAMETER)
    write_json(case_path, case)
    write_json(policy_path, {"window_s": 1.0, "max_steps": round(max_time / DT)})
    started = time.perf_counter()
    with record_path.open("w") as record, (out / "steady.stderr").open("w") as err:
        status = subprocess.run(
            [solver, "--steady", case_path, policy_path],
            check=False,
            stdout=record,
            stderr=err,
        )
    steady_s = time.perf_counter() - started
    if record_path.stat().st_size == 0:
        raise RuntimeError(
            f"native solver wrote no replay; see {out / 'steady.stderr'}"
        )
    replay = json.loads(record_path.read_text())
    state = replay["steady"]["status"]
    if status.returncode and state != "budget_exhausted":
        raise RuntimeError(f"native solver failed; see {out / 'steady.stderr'}")
    started = time.perf_counter()
    with field_path.open("w") as field, (out / "replay.stderr").open("w") as err:
        subprocess.run(
            [solver, "--case", record_path, "--vtr"],
            stdout=field,
            stderr=err,
            check=True,
        )
    replay_export_s = time.perf_counter() - started
    result = {
        "solver_revision": replay["solver_revision"],
        "device": replay["device"],
        "grid_cells": [NX, NY, NZ],
        "cylinder_near_grid_label": grid,
        "body_force_method": "immersed_reaction"
        if immersed_wall
        else "voxel_face_traction",
        "reynolds": MEAN * DIAMETER / VISCOSITY,
        "accepted_steps": replay["steps"],
        "time_s": replay["steady"]["time_s"],
        "state": state,
        "passing_streak": replay["steady"]["passing_streak"],
        "peak_divergence_s_inv": replay["steady"]["peak_divergence_s_inv"],
        "divergence_tolerance_s_inv": replay["steady"]["divergence_tolerance_s_inv"],
        "native_steady_wall_s": steady_s,
        "native_replay_and_export_wall_s": replay_export_s,
        "comparison": inspect(field_path, replay),
    }
    write_json(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--grid", choices=("10mm", "7mm"), action="append")
    parser.add_argument(
        "--max-time", type=float, default=18.0, help="physical seconds per grid"
    )
    parser.add_argument(
        "--max-divergence",
        type=float,
        default=MAX_DIVERGENCE,
        help="pressure projection tolerance in s^-1",
    )
    parser.add_argument(
        "--immersed-wall",
        action="store_true",
        help="run the exact-circle side quadrature control",
    )
    args = parser.parse_args()
    if not math.isfinite(args.max_time) or args.max_time < 60 * DT:
        parser.error("--max-time must allow the 60-step inlet ramp to complete")
    if not math.isfinite(args.max_divergence) or args.max_divergence <= 0:
        parser.error("--max-divergence must be finite and positive")
    grids = args.grid or (("10mm",) if args.immersed_wall else ("10mm", "7mm"))
    result = {
        grid: run(
            args.solver.resolve(),
            args.output / (f"immersed-control-{grid}" if args.immersed_wall else grid),
            grid,
            args.max_time,
            args.max_divergence,
            args.immersed_wall,
        )
        for grid in grids
    }
    report = "dfg-re20-immersed.json" if args.immersed_wall else "dfg-re20.json"
    write_json(args.output / report, {"reference": REFERENCE, "results": result})
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

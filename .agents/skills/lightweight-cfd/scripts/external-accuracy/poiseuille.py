"""@entry Run native pressure-driven plane-Poiseuille cases against analytic flow."""

import argparse
import base64
import json
import os
import struct
import subprocess
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

SKILL_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = SKILL_ROOT.parents[2]


def read_field(path):
    """Read production ASCII metadata and inline-base64 binary VTI arrays."""
    root = ElementTree.parse(path).getroot()
    entries = {
        node.attrib["Name"]: node
        for node in root.iter("DataArray")
        if "Name" in node.attrib
    }

    def bytes_array(name):
        node = entries[name]
        raw = base64.b64decode((node.text or "").strip())
        size = struct.unpack("<I", raw[:4])[0]
        if size != len(raw) - 4:
            raise ValueError(f"bad VTK binary length for {name}")
        return raw[4:]

    manifest = json.loads(bytes_array("manifest_utf8"))
    nx, ny, nz = manifest["grid_cells"]

    def array(name, shape):
        node = entries[name]
        if node.attrib.get("format") == "ascii":
            values = np.fromstring(node.text or "", sep=" ", dtype=np.float64)
        else:
            dtype = {"Float32": "<f4", "Float64": "<f8", "UInt8": "u1"}[
                node.attrib["type"]
            ]
            values = np.frombuffer(bytes_array(name), dtype=dtype)
        expected = int(np.prod(shape))
        if values.size != expected:
            raise ValueError(f"{name}: expected {expected} values, got {values.size}")
        return values.reshape(shape)

    arrays = {
        "velocity_m_s": array("velocity_m_s", (nz, ny, nx, 3)),
        "pressure_pa": array("pressure_pa", (nz, ny, nx)),
        "divergence_s_inv": array("divergence_s_inv", (nz, ny, nx)),
        "solid_mask": array("solid_mask", (nz, ny, nx)),
    }
    for name, info in manifest["mac_faces"].items():
        arrays[name] = array(name, info["shape_zyx"])
    for values in arrays.values():
        if not np.isfinite(values).all():
            raise ValueError("nonfinite value in solver VTI output")
    return manifest, arrays


def inspect(meta, arrays):
    """Check grid shape, projected divergence, and streamwise conservation."""
    nx, ny, nz = meta["grid_cells"]
    h = float(meta["run"]["case"]["cell_size_m"])
    u, v, w = (arrays[name] for name in ("u_xface_m_s", "v_yface_m_s", "w_zface_m_s"))
    if u.shape != (nz, ny, nx + 1) or v.shape != (nz, ny + 1, nx):
        raise ValueError("unexpected MAC face grid shape")
    if w.shape != (nz + 1, ny, nx):
        raise ValueError("unexpected spanwise MAC face grid shape")
    div = np.diff(u, axis=2) / h + np.diff(v, axis=1) / h + np.diff(w, axis=0) / h
    stored_div = arrays["divergence_s_inv"]
    rounding = 2e-5 * max(1., float(np.max(np.abs(div))))
    if not np.allclose(div, stored_div, rtol=2e-5, atol=rounding):
        raise ValueError("VTI divergence does not match its MAC face velocities")
    fluid = arrays["solid_mask"] == 0
    peak = float(np.max(np.abs(div[fluid])))
    if peak > meta["divergence_tolerance_s_inv"] + rounding:
        raise ValueError("projected divergence exceeds the run's recorded tolerance")
    flow = np.sum(u, axis=(0, 1)) * h**2
    closure = float(np.max(np.abs(flow - flow[0])) / max(abs(flow[0]), 1e-30))
    if closure > 1e-5:
        raise ValueError(f"streamwise mass flow drifts by {closure:.3g}")
    if meta["step"] != meta["run"]["steps"]:
        raise ValueError("field step differs from the recorded run length")
    return {
        "max_abs_div_s_inv": peak,
        "max_streamwise_flow_drift_relative": closure,
    }


def analytic_profile(y, height, time_s, gradient, density, viscosity):
    """Transient plane-Poiseuille speed from rest; nu is kinematic viscosity."""
    nu = viscosity
    mu = density * nu
    steady = gradient * y * (height - y) / (2 * mu)
    odd = np.arange(1, 600, 2, dtype=np.float64)
    decay = np.exp(-nu * (odd * np.pi / height) ** 2 * time_s)
    transient = (4 * gradient * height**2 / (mu * np.pi**3)) * np.sum(
        np.sin(np.pi * y[:, None] * odd[None, :] / height)
        * decay[None, :]
        / odd[None, :] ** 3,
        axis=1,
    )
    return steady - transient


def analytic_strip_average(height, spacing, time_s, gradient, density, viscosity):
    """Analytical velocity averaged over each uniform cell-height interval."""
    nu = viscosity
    mu = density * nu
    lower = np.arange(round(height / spacing), dtype=np.float64) * spacing
    upper = lower + spacing
    steady = gradient / (2 * mu * spacing) * (
        height * (upper**2 - lower**2) / 2 - (upper**3 - lower**3) / 3
    )
    odd = np.arange(1, 600, 2, dtype=np.float64)
    decay = np.exp(-nu * (odd * np.pi / height) ** 2 * time_s)
    sine_average = height / (odd * np.pi * spacing) * (
        np.cos(np.pi * lower[:, None] * odd[None, :] / height)
        - np.cos(np.pi * upper[:, None] * odd[None, :] / height)
    )
    transient = 4 * gradient * height**2 / (mu * np.pi**3) * np.sum(
        sine_average * decay[None, :] / odd[None, :] ** 3, axis=1
    )
    return steady - transient


def analytic_flow(height, gradient, density, viscosity, time_s):
    """Exact volumetric flow per unit span for the transient and steady channel."""
    nu = viscosity
    mu = density * nu
    odd = np.arange(1, 600, 2, dtype=np.float64)
    decay = np.exp(-nu * (odd * np.pi / height) ** 2 * time_s)
    steady = gradient * height**3 / (12 * mu)
    transient = steady - 8 * gradient * height**3 / (mu * np.pi**4) * np.sum(
        decay / odd**4
    )
    return float(transient), float(steady)


def evaluate(meta, arrays):
    case = meta["run"]["case"]
    nx, ny, nz = meta["grid_cells"]
    h = float(case["cell_size_m"])
    height, length = ny * h, nx * h
    density = float(case["density_kg_m3"])
    viscosity = float(case["kinematic_viscosity_m2_s"])
    pressure_drop = float(case["inlet_pressure_pa"] - case["outlet_pressure_pa"])
    gradient = pressure_drop / length
    time_s = float(meta["time_s"])

    y = (np.arange(ny, dtype=np.float64) + 0.5) * h
    transient = analytic_profile(y, height, time_s, gradient, density, viscosity)
    steady = analytic_profile(y, height, np.inf, gradient, density, viscosity)
    transient_average = analytic_strip_average(
        height, h, time_s, gradient, density, viscosity
    )
    steady_average = analytic_strip_average(
        height, h, np.inf, gradient, density, viscosity
    )
    z = nz // 2
    x_cell, x_face = nx // 2, nx // 2
    profile = arrays["velocity_m_s"][z, :, x_cell, 0].astype(np.float64)
    u_faces = arrays["u_xface_m_s"].astype(np.float64)
    section_profile_flow = float(np.sum(u_faces[z, :, x_face]) * h)
    transient_flow, steady_flow = analytic_flow(
        height, gradient, density, viscosity, time_s
    )

    flow_by_face = np.sum(u_faces, axis=(0, 1)) * h**2
    inlet_flow, outlet_flow = float(flow_by_face[0]), float(flow_by_face[-1])
    pressure = arrays["pressure_pa"].astype(np.float64)
    x1, x2 = nx // 4, 3 * nx // 4
    measured_pressure_drop = float(
        np.mean(pressure[:, :, x1]) - np.mean(pressure[:, :, x2])
    )
    expected_pressure_drop = pressure_drop * (x2 - x1) / nx
    divergence = arrays["divergence_s_inv"].astype(np.float64)

    return {
        "wall_flux": case.get("wall_flux", "linear"),
        "steps": meta["step"],
        "time_s": time_s,
        "device": meta["device"],
        "solver_revision": meta["solver_revision"],
        "grid_cells": meta["grid_cells"],
        "dt_s": case["time_step_s"],
        "transient_profile_relative_l2": float(
            np.linalg.norm(profile - transient) / np.linalg.norm(transient)
        ),
        "steady_profile_relative_l2": float(
            np.linalg.norm(profile - steady) / np.linalg.norm(steady)
        ),
        "transient_strip_average_relative_l2": float(
            np.linalg.norm(profile - transient_average)
            / np.linalg.norm(transient_average)
        ),
        "steady_strip_average_relative_l2": float(
            np.linalg.norm(profile - steady_average) / np.linalg.norm(steady_average)
        ),
        "section_flow_m2_s_per_span": section_profile_flow,
        "reported_inlet_flow_m3_s": inlet_flow,
        "reported_outlet_flow_m3_s": outlet_flow,
        "transient_exact_flow_m2_s_per_span": transient_flow,
        "steady_exact_flow_m2_s_per_span": steady_flow,
        "transient_flow_relative_error": inlet_flow / (transient_flow * nz * h) - 1,
        "steady_flow_relative_error": inlet_flow / (steady_flow * nz * h) - 1,
        "inlet_outlet_relative_imbalance": abs(inlet_flow - outlet_flow)
        / max(abs(inlet_flow), abs(outlet_flow), 1e-30),
        "max_streamwise_flow_drift_relative": float(
            np.max(np.abs(flow_by_face - flow_by_face[0]))
            / max(abs(flow_by_face[0]), 1e-30)
        ),
        "measured_pressure_drop_x_quarter_to_three_quarters_pa": measured_pressure_drop,
        "expected_pressure_drop_x_quarter_to_three_quarters_pa": expected_pressure_drop,
        "pressure_drop_relative_error": (
            measured_pressure_drop / expected_pressure_drop - 1
        ),
        "max_abs_divergence_s_inv": float(np.max(np.abs(divergence))),
        "projection_tolerance_s_inv": meta["divergence_tolerance_s_inv"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "outputs/lightweight-cfd/standard-benchmarks/channel",
        help="directory for generated cases, VTI fields and metrics",
    )
    parser.add_argument(
        "--steps", type=int, nargs="+", default=[4000, 20000],
        help="native steps per snapshot (default: startup and near-steady endpoints)",
    )
    parser.add_argument(
        "--binary", type=Path, help="use an existing release CLI instead of building it"
    )
    args = parser.parse_args()
    if not args.steps or any(step <= 0 for step in args.steps):
        parser.error("--steps values must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    binary = (
        args.binary.resolve()
        if args.binary
        else output / "target/release/lightweight-cfd"
    )
    if not args.binary:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(output / "target")
        subprocess.run(
            ["cargo", "build", "--release", "--bin", "lightweight-cfd"],
            cwd=SKILL_ROOT,
            env=env,
            check=True,
        )
    if not binary.is_file():
        raise FileNotFoundError(f"native CLI not found: {binary}")

    base_case = {
        "version": 1,
        "geometry": {"type": "empty"},
        "grid_cells": [96, 40, 8],
        "cell_size_m": 0.01,
        "time_step_s": 0.0025,
        "density_kg_m3": 1.0,
        "kinematic_viscosity_m2_s": 0.004,
        "inlet_speed_m_s": 0.0,
        "inlet_pressure_pa": 0.05,
        "wall": "no_slip",
        "inlet": "pressure",
        "span": "full",
        "outlet_pressure_pa": 0.0,
        "pressure": "baseline",
    }

    records = []
    timings = []
    for wall_flux in ("linear", "quadratic"):
        case = {**base_case, "wall_flux": wall_flux}
        case_path = output / f"from-rest-{wall_flux}.json"
        case_path.write_text(json.dumps(case, indent=2) + "\n")
        for steps in args.steps:
            field_path = output / f"{wall_flux}-{steps}.vti"
            command = [
                str(binary), "--case", str(case_path), "--steps", str(steps), "--vti"
            ]
            start = time.perf_counter()
            with field_path.open("wb") as field:
                subprocess.run(command, cwd=SKILL_ROOT, stdout=field, check=True)
            elapsed = time.perf_counter() - start
            meta, arrays = read_field(field_path)
            checks = inspect(meta, arrays)
            record = evaluate(meta, arrays)
            record["native_wall_clock_s"] = elapsed
            record["case_file"] = str(case_path)
            record["field_file"] = str(field_path)
            record["field_checks"] = checks
            records.append(record)
            timings.append({"command": command, "wall_clock_s": elapsed})
            print(json.dumps(record, indent=2))

    report = {
        "reference": (
            "unsteady plane-Poiseuille solution from rest under a constant pressure gradient"
        ),
        "grid_refinement": (
            "not run: refined-volume case validation excludes pressure inlets"
        ),
        "runtime_scope": "native production CLI only; browser WebGPU not exercised",
        "cases": records,
        "commands": timings,
    }
    report_path = output / "analysis.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()

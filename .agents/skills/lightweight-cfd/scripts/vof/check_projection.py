"""@entry Compare a resting bubble's first MAC step with an independent FP64 projection."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from compare_coppus import ROOT, load_run, make_case
from scipy import sparse
from scipy.sparse.linalg import cg


def reference(case, alpha):
    # Closed sides and bottom. The upper face has p=0 at half-cell distance.
    dims = alpha.shape
    ids = np.arange(alpha.size).reshape(dims)
    rho = case["air_density"] + (case["water_density"] - case["air_density"]) * alpha
    spacing = np.array(case["size_m"], dtype=np.float32) / np.array(
        case["grid"], dtype=np.float32
    )
    matrix = sparse.csr_matrix((alpha.size, alpha.size))
    faces = []
    for component, h in enumerate(spacing.astype(float)):
        axis = 2 - component
        left = [slice(None)] * 3
        right = left.copy()
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        i, j = ids[tuple(left)].ravel(), ids[tuple(right)].ravel()
        beta = 2.0 / (rho.ravel()[i] + rho.ravel()[j])
        coeff = beta / h**2
        matrix += sparse.coo_matrix(
            (
                np.r_[coeff, coeff, -coeff, -coeff],
                (np.r_[i, j, i, j], np.r_[i, j, j, i]),
            ),
            shape=matrix.shape,
        ).tocsr()
        faces.append((i, j, h, beta))
    top = ids[:, -1, :].ravel()
    dy = float(spacing[1])
    matrix += sparse.coo_matrix(
        (2.0 / (rho.ravel()[top] * dy**2), (top, top)), shape=matrix.shape
    ).tocsr()
    rhs = np.zeros_like(alpha)
    rhs[:, 0, :] = -case["gravity_y"] / dy
    rhs = rhs.ravel()
    pressure, info = cg(
        matrix, rhs, M=sparse.diags(1.0 / matrix.diagonal()), rtol=1e-11, atol=0
    )
    assert info == 0
    velocity = np.zeros((alpha.size, 3))
    dt, g = float(np.float32(case["dt_s"])), case["gravity_y"]
    for component, (i, j, h, beta) in enumerate(faces):
        velocity[i, component] = dt * (
            (g if component == 1 else 0.0) - beta * (pressure[j] - pressure[i]) / h
        )
    velocity[top, 1] = dt * (g + 2 * pressure[top] / (rho.ravel()[top] * dy))
    return (
        pressure,
        velocity,
        np.linalg.norm(matrix @ pressure - rhs) / np.linalg.norm(rhs),
    )


def run(binary, config, steps, work):
    src, dst = work / "case.json", work / "field.f32"
    src.write_text(json.dumps(config))
    result = subprocess.run(
        [binary, "--case", src, "--steps", str(steps), "--field", dst, "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    nx, ny, nz = config["grid"]
    field = np.fromfile(dst, dtype="<f4").astype(float).reshape(2, nz, ny, nx, 4)
    return json.loads(result.stdout), field


def compare(binary, work):
    case = make_case([32, 52, 32], 0.0001)
    initial, data = run(binary, case, 0, work)
    alpha = data[0, ..., 3]
    pressure, velocity, residual = reference(case, alpha)
    pocket = case["entrainment"]["air_pockets"][0]
    spacing = np.array(case["size_m"]) / case["grid"]
    centres = (np.indices(alpha.shape)[::-1].reshape(3, -1).T + 0.5) * spacing
    positions = centres[:, None, :] + 0.5 * np.diag(spacing)[None, :, :]
    near = (
        np.linalg.norm(positions - pocket["center_m"], axis=2) <= 2 * pocket["radius_m"]
    )
    result = {
        "device": initial["device"],
        "revision": initial["revision"],
        "case": case.copy(),
        "reference_relative_residual": residual,
        "runs": [],
    }
    for tolerance in [1e-5, 1e-6, 1e-7, 1e-8]:
        case["max_div_dt"] = tolerance
        try:
            record, data = run(binary, case, 1, work)
        except RuntimeError as err:
            if tolerance != 1e-8 or "pressure projection at step 1" not in str(err):
                raise
            result["runs"].append({"tolerance": tolerance, "error": str(err)})
            continue
        delta_u = data[0, ..., :3].reshape(-1, 3) - velocity
        delta_p = data[1, ..., 0].ravel() - pressure
        step = record["history"][-1]
        result["runs"].append(
            {
                "tolerance": tolerance,
                "pressure_iterations": step["pressure_sweeps"],
                "max_div_dt": step["max_div_dt"],
                "relative_velocity_l2": np.linalg.norm(delta_u)
                / np.linalg.norm(velocity),
                "near_bubble_relative_velocity_l2": np.linalg.norm(delta_u[near])
                / np.linalg.norm(velocity[near]),
                "pressure_rmse_pa": np.sqrt(np.mean(delta_p**2)),
                "ref_velocity_l2": np.linalg.norm(velocity),
                "phase_changed_max": float(np.max(np.abs(data[0, ..., 3] - alpha))),
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--bubble-runs",
        type=Path,
        help="directory with default/ and tight/ 5000-step snapshots",
    )
    args = parser.parse_args()
    subprocess.run(
        ["cargo", "build", "--release", "--bin", "lightweight-cfd"],
        cwd=ROOT,
        check=True,
    )
    with tempfile.TemporaryDirectory() as temp:
        report = compare(ROOT / "target/release/lightweight-cfd", Path(temp))
    if args.bubble_runs:
        report["trajectory"] = []
        for name, tolerance in [("default", 1e-5), ("tight", 1e-6)]:
            config = report["case"] | {"max_div_dt": tolerance}
            data = load_run(args.bubble_runs, name, config)
            if (
                data["revision"] != report["revision"]
                or data["device"] != report["device"]
            ):
                raise ValueError(
                    "trajectory and projection use different builds or devices"
                )
            report["trajectory"].append(
                {
                    "tolerance": tolerance,
                    "fit_window_s": [0.25, 0.5],
                    "steps": 5000,
                    "centroid_rise_m_s": data["summary"]["centroid_rise_m_s"],
                    "main_share": data["summary"]["main_share"],
                    "max_submerged_gas_drift": data["summary"][
                        "submerged_gas_max_relative_volume_change"
                    ],
                }
            )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

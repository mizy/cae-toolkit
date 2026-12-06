"""Compare both GPU transport schemes to a refined 1-D Crank–Nicolson solve."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from check_field_export import read_field
from scipy.linalg import solve_banded

ROOT = Path(__file__).resolve().parents[1]
STEPS = 200


def front(temperature, dx):
    def crossing(value):
        (i,) = np.flatnonzero((temperature[:-1] >= value) != (temperature[1:] >= value))
        return dx * (
            i + 0.5 + (value - temperature[i]) / (temperature[i + 1] - temperature[i])
        )

    return {"centre_m": crossing(0.5), "width_10_90_m": crossing(0.1) - crossing(0.9)}


def reference(case, cells, refine):
    dt = case["time_step_s"] / refine
    dx = case["cell_size_m"] / refine
    t = case["thermal"]
    alpha = t["fluid_conductivity_w_m_k"] / (
        case["density_kg_m3"] * t["fluid_cp_j_kg_k"]
    )
    d = alpha / dx**2
    q = np.zeros(cells * refine)
    for step in range(1, STEPS + 1):
        u = min(step / 60, 1) * case["inlet_speed_m_s"]
        lo, hi = d + u / (2 * dx), d - u / (2 * dx)
        diag = np.full(len(q), -2 * d)
        # Left face has prescribed temperature and inflow. The outlet has zero conductive flux.
        diag[0], diag[-1] = -3 * d - u / (2 * dx), -lo
        ab = np.zeros((3, len(q)))
        ab[0, 1:], ab[1], ab[2, :-1] = -dt / 2 * hi, 1 - dt / 2 * diag, -dt / 2 * lo
        for _ in range(refine):
            rhs = (1 + dt / 2 * diag) * q
            rhs[1:] += dt / 2 * lo * q[:-1]
            rhs[:-1] += dt / 2 * hi * q[1:]
            rhs[0] += dt * (2 * d + u / dx)
            q = solve_banded((1, 1), ab, rhs, overwrite_b=True, check_finite=False)
    return q.reshape(cells, refine).mean(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bin", type=Path, default=ROOT / "target/release/lightweight-cfd"
    )
    parser.add_argument(
        "--plot", type=Path, help="write a temperature-profile comparison"
    )
    args = parser.parse_args()
    case = json.loads((ROOT / "web/samples/warm-front.json").read_text())
    dx = case["cell_size_m"]
    t = case["thermal"]
    t0, delta = (
        t["initial_temperature_k"],
        t["inlet_temperature_k"] - t["initial_temperature_k"],
    )
    profiles = {}
    with tempfile.TemporaryDirectory() as tmp:
        config, output = Path(tmp) / "case.json", Path(tmp) / "field.vti"
        for scheme in ["upwind", "muscl_minmod", "muscl_mc"]:
            t["advection_scheme"] = scheme
            config.write_text(json.dumps(case))
            with output.open("wb") as fp:
                subprocess.run(
                    [args.bin, "--case", config, "--steps", str(STEPS), "--vti"],
                    stdout=fp,
                    check=True,
                )
            _, arrays = read_field(output)
            profiles[scheme] = (
                arrays["temperature_k"].astype(float).mean(axis=(0, 1)) - t0
            ) / delta
    cells = len(profiles["upwind"])
    refs = {r: reference(case, cells, r) for r in [40, 80]}
    fine = refs[80]
    result = {
        name: {
            **front(q, dx),
            "profile_rmse_k": float(delta * np.sqrt(np.mean((q - fine) ** 2))),
        }
        for name, q in profiles.items()
    }
    result["refined_on_solver_grid"] = {r: front(q, dx) for r, q in refs.items()}
    print(json.dumps(result, indent=2))
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.6, 3.4), layout="constrained")
        x = 100 * dx * (np.arange(cells) + 0.5)
        for q, label in [
            (profiles["upwind"], "First-order upwind"),
            (profiles["muscl_minmod"], "MUSCL–minmod"),
            (profiles["muscl_mc"], "MUSCL–MC"),
            (fine, "Refined 1D reference (cell averaged)"),
        ]:
            ax.plot(x, t0 + delta * q, label=label, lw=2)
        ax.set(
            xlim=(25, 60),
            xlabel="Distance from inlet (cm)",
            ylabel="Temperature (K)",
            title="Duct temperature front at 0.50 s",
        )
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
        fig.savefig(args.plot, dpi=150)


# @entry Run the production CLI and compare cell-averaged temperatures.
if __name__ == "__main__":
    main()

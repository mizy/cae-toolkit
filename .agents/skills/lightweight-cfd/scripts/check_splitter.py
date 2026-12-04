"""Compare the production splitter diagnostic to independent transient FP64 MAC fields.

The fully developed planar-slot prediction additionally assumes equal end pressures.
The finite plenum and branch entrances are present in the simulated cases.
"""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from check_refinement import Channel

ROOT = Path(__file__).resolve().parents[1]


def read_gpu(binary, case, steps):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.json"
        path.write_text(json.dumps(case))
        return json.loads(
            subprocess.check_output(
                [binary, "--case", path, "--steps", str(steps), "--sections"]
            )
        )


def reference(case, level, checkpoints):
    c = Channel(level, True, case)
    middle = c.nx // 2
    d = c.h
    depth = 8 * float(np.float32(case["cell_size_m"]))
    wet = ~(c.solid[:, middle - 1] | c.solid[:, middle])
    lower = wet & (np.arange(c.ny) < c.ny // 2)
    values = {}
    for step in range(1, level * max(checkpoints) + 1):
        c.step(case["inlet_speed_m_s"] * min(1, step / (60 * level)))
        if step % level == 0 and step // level in checkpoints:
            q = c.u[0, :, middle - 1] * d * depth
            qpos = np.maximum(q, 0)
            values[step // level] = {
                "lower_forward_fraction": float(qpos[lower].sum() / qpos[wet].sum()),
                "lower_net_m3_s": float(q[lower].sum()),
                "upper_net_m3_s": float(q[wet & ~lower].sum()),
                "pressure_drop_pa": float(c.rho * (c.p[:, 0] - c.p[:, -1]).mean()),
            }
    return values


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--binary", type=Path, default=ROOT / "target/release/lightweight-cfd"
    )
    p.add_argument("--refinements", nargs="+", type=int, default=[1, 2])
    p.add_argument(
        "--designs",
        nargs="+",
        choices=["center", "offset", "mirror", "subcell"],
        default=["center", "offset", "mirror"],
    )
    a = p.parse_args()
    base = json.loads((ROOT / "web/samples/splitter-channel.json").read_text())
    report = {}
    for design in a.designs:
        case = json.loads(json.dumps(base))
        shift = {"center": 0, "offset": 0.01, "mirror": -0.01, "subcell": 0.002}[design]
        g = case["geometry"]
        for key in ("y_min_m", "y_max_m"):
            g[key] = round(g[key] + shift, 6)
        bottom = g["y_min_m"]
        top = 40 * case["cell_size_m"] - g["y_max_m"]
        run = read_gpu(a.binary, case, 800)
        profile = run["streamwise_sections"]
        station = profile["stations"][48]
        assert len(station["openings"]) == 2 and profile["suggested_face_x"] == 48
        report[design] = {
            "revision": run["solver_revision"],
            "steps": run["steps"],
            "slot_model_lower_fraction": bottom**3 / (top**3 + bottom**3),
            "gpu_lower_fraction": station["openings"][0]["forward_fraction"],
            "gpu_net_m3_s": station["net_flow_m3_s"],
            "max_abs_net_minus_inlet_m3_s": profile["max_abs_net_minus_inlet_m3_s"],
            "fp64": {
                level: reference(case, level, {400, 640, 800})
                for level in a.refinements
            },
        }
        same = report[design]["fp64"].get(1)
        if same:
            np.testing.assert_allclose(
                report[design]["gpu_lower_fraction"],
                same[800]["lower_forward_fraction"],
                atol=2e-5,
                rtol=0,
            )
            np.testing.assert_allclose(
                station["openings"][0]["net_flow_m3_s"],
                same[800]["lower_net_m3_s"],
                atol=1e-8,
                rtol=0,
            )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

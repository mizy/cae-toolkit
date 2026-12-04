"""Independent FP64 transverse buoyancy reference on the plane MAC grid.

Reads examples/mixed-convection.json; emits snapshots for physical gravity,
its reversal, disabled coupling, and simultaneous reflected geometry and BCs.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from check_refinement import Channel
from reference_energy import Energy


def run(case, steps, target_speed=None):
    fluid = Channel(1, True, case)
    heat = Energy(case, fluid.solid[None], fluid.h, fluid.dt)
    buoyancy = case["thermal"].get("buoyancy")
    for step in range(1, steps + 1):
        accel = None
        if buoyancy is not None:
            kelvin = heat.theta[0] + heat.t0
            delta = kelvin - buoyancy["reference_temperature_k"]
            accel = []
            for k in range(2):
                neighbour = np.roll(delta, -1, axis=1 - k)
                if k == 0:
                    neighbour[:, -1] = delta[:, -1]
                else:
                    neighbour[-1, :] = delta[-1, :]
                accel.append(
                    -0.5
                    * buoyancy["expansion_per_k"]
                    * buoyancy["gravity_m_s2"][k]
                    * (delta + neighbour)
                )
        target = case["inlet_speed_m_s"] if target_speed is None else target_speed(step)
        uin = target * min(1, step / 60)
        frame = fluid.step(uin, accel)
        velocity = np.zeros((3, 1, fluid.ny, fluid.nx))
        velocity[:2, 0] = fluid.u
        thermal = heat.step(velocity, np.full(fluid.ny, uin))
    wet = fluid.fluid
    theta = heat.theta[0]
    wet_theta = theta * wet
    y_m = (np.arange(fluid.ny) + 0.5) * fluid.h
    return {
        "step": steps,
        "drag_n_per_m": float(frame[..., 2].sum()),
        "pressure_min_pa": float(frame[..., 0][wet].min()),
        "pressure_max_pa": float(frame[..., 0][wet].max()),
        "max_speed_m_s": float(frame[..., 1][wet].max()),
        "pressure_drop_pa": float(fluid.rho * (fluid.p[:, 0] - fluid.p[:, -1]).mean()),
        "solid_to_fluid_w_per_m": thermal["solid_to_fluid_w_per_m"],
        "temperature_max_k": thermal["temperature_max_k"],
        "fluid_theta_centroid_y_m": float(
            (wet_theta * y_m[:, None]).sum() / wet_theta.sum()
        ),
        "vertical_wake_velocity_m_s": float(fluid.u[1, 18, 22]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument(
        "--stationary",
        action="store_true",
        help="validate zero inlet, rest-to-flow-to-rest and natural convection",
    )
    args = parser.parse_args()
    sample_root = Path(__file__).resolve().parents[1] / "examples"
    if args.stationary:
        idle = json.loads(
            (sample_root.parent / "web/samples/stationary-conjugate.json").read_text()
        )
        natural = copy.deepcopy(idle)
        natural["thermal"]["buoyancy"] = {
            "expansion_per_k": 0.003,
            "reference_temperature_k": 300.0,
            "gravity_m_s2": [0.0, -9.81, 0.0],
        }

        def scheduled(step):
            return 0.2 if 60 < step <= 120 else 0.0

        checks = {f"step_{n}": run(idle, n, scheduled) for n in [60, 120, 121, 150]}
        checks["idle"] = run(idle, args.steps)
        checks["natural"] = run(natural, args.steps)
        print(json.dumps(checks, indent=2, allow_nan=False))
        raise SystemExit(0)
    original = json.loads(
        (
            Path(__file__).resolve().parents[1] / "examples/mixed-convection.json"
        ).read_text()
    )
    variants = {}
    for name in ["rise", "reversed", "passive", "mirrored"]:
        config = copy.deepcopy(original)
        t = config["thermal"]
        if name in ("reversed", "mirrored"):
            t["buoyancy"]["gravity_m_s2"][1] *= -1
        if name == "passive":
            t.pop("buoyancy")
        if name == "mirrored":
            g = config["geometry"]
            height = 40 * config["cell_size_m"]
            g["y_min_m"], g["y_max_m"] = height - g["y_max_m"], height - g["y_min_m"]
            t["upper_wall_temperature_k"], t["lower_wall_temperature_k"] = (
                t["lower_wall_temperature_k"],
                t["upper_wall_temperature_k"],
            )
        variants[name] = run(config, args.steps)
    print(json.dumps(variants, indent=2, allow_nan=False))

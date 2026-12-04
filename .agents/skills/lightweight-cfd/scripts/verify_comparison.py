"""Recompute an exported A/B comparison using an independent f64 pressure solve."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from check_refinement import Channel
from check_volume_reference import rollout
from reference_energy import Energy


def reference(case, base_steps, window, refinement):
    start = time.perf_counter()
    if case["inlet"] == "pressure":
        from reference_pressure_ports import reference_run

        result = reference_run(case, base_steps, window, refinement)
        result["elapsed_s"] = time.perf_counter() - start
        return result
    if case["geometry"]["type"] == "voxel_body":
        if refinement != 1:
            raise ValueError(
                "a voxel run contains one sampled geometry; use --refinement 1 for the independent volume solve and re-rasterize source geometry for a physical grid study"
            )
        dt = case["time_step_s"]
        end = base_steps * dt
        total = 0.0
        for field in rollout(case, range(1, base_steps + 1)):
            weight = min(dt, max(0.0, field["step"] * dt - (end - window)))
            total += weight * field["drag_n_per_m"]
        span = 8 * case["cell_size_m"]
        return {
            "nx": 96,
            "ny": 40,
            "nz": 8,
            "dt_s": dt,
            "time_s": end,
            "mean_drag_n_per_m": total / window,
            "mean_drag_n": span * total / window,
            "pressure_drop_pa": field["pressure_drop_pa"],
            **({"thermal": field["thermal"]} if "thermal" in field else {}),
            "elapsed_s": time.perf_counter() - start,
        }
    solver = Channel(refinement, True, case)
    base_dt = case.get("time_step_s", 0.0025)
    target = case["inlet_speed_m_s"]
    inlet_peak = target * (1.5 if solver.parabolic else 1.0)
    # Maintain the prescribed ramp in physical time. Explicit diffusion may
    # require more substeps than the geometric refinement factor.
    substeps = max(
        refinement,
        math.ceil(base_dt * (inlet_peak / solver.h + 4 * solver.nu / solver.h**2)),
    )
    solver.dt = base_dt / substeps
    heat = (
        Energy(case, solver.solid[None, :, :], solver.h, solver.dt)
        if case.get("thermal")
        else None
    )
    if heat is not None:
        substeps = max(
            substeps,
            math.ceil(base_dt * (heat.diffusion_rate.max() + inlet_peak / solver.h)),
        )
        solver.dt = heat.dt = base_dt / substeps
    heat_flows = np.zeros((3, 1, solver.ny, solver.nx)) if heat is not None else None
    energy_metrics = None
    end = base_steps * base_dt
    integral = 0.0
    for i in range(1, base_steps * substeps + 1):
        inlet = target * min(i / (60 * substeps), 1.0)
        acceleration = heat.face_acceleration() if heat is not None else None
        frame = solver.step(
            inlet, None if acceleration is None else acceleration[:2, 0]
        )
        if heat is not None:
            heat_flows[:2, 0] = solver.u
            eta = (np.arange(solver.ny) + 0.5) / solver.ny
            inlet_rows = (
                6.0 * inlet * eta * (1.0 - eta)
                if solver.parabolic
                else np.full(solver.ny, inlet)
            )
            energy_metrics = heat.step(heat_flows, inlet_rows)
        if not np.isfinite(frame).all():
            raise ArithmeticError(f"non-finite reference field at step {i}")
        weight = min(solver.dt, max(0.0, i * solver.dt - (end - window)))
        if weight:
            integral += frame[:, :, 2].sum() * weight
    return {
        "nx": solver.nx,
        "ny": solver.ny,
        "dt_s": solver.dt,
        "time_s": end,
        "mean_drag_n_per_m": float(integral / window),
        "pressure_drop_pa": float(
            solver.rho * np.mean(solver.p[:, 0] - solver.p[:, -1])
        ),
        **({"thermal": energy_metrics} if energy_metrics is not None else {}),
        "elapsed_s": time.perf_counter() - start,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--refinement", type=int, choices=[1, 2, 4], default=2)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if report["format"] != "lightweight-cfd-comparison-v1":
        parser.error("expected a browser A/B comparison export")
    results = {
        k: reference(
            report[k]["case"], report[k]["steps"], report["window_s"], args.refinement
        )
        for k in ("a", "b")
    }
    results["delta_mean_drag_n_per_m"] = (
        results["b"]["mean_drag_n_per_m"] - results["a"]["mean_drag_n_per_m"]
    )
    if all("thermal" in results[k] for k in ("a", "b")):
        results["delta_temperature_max_k"] = (
            results["b"]["thermal"]["temperature_max_k"]
            - results["a"]["thermal"]["temperature_max_k"]
        )
        results["delta_solid_to_fluid_w_per_m"] = (
            results["b"]["thermal"]["solid_to_fluid_w_per_m"]
            - results["a"]["thermal"]["solid_to_fluid_w_per_m"]
        )
    print(json.dumps(results, indent=2, allow_nan=False))

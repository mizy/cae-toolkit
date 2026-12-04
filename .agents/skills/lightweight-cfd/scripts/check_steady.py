"""Compare settling stops with a longer continuation sharing the complete accepted prefix.

The unresisted pressure channel and an isothermal melting plateau are nonstationary
controls. The slow no-slip duct and cold-wall enclosure have independent steady limits.
"""

import argparse
import copy
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from check_field_export import inspect, read_field

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "web/samples"


def fixtures():
    a = json.loads((SAMPLES / "pressure-splitter.json").read_text())
    b = copy.deepcopy(a)
    b["geometry"].update(y_min_m=0.06, y_max_m=0.36)
    duct = {**a, "geometry": {"type": "empty"}, "inlet_pressure_pa": 0.00216}
    cooling = json.loads((SAMPLES / "stationary-conjugate.json").read_text())
    walls = copy.deepcopy(cooling)
    walls["thermal"].update(lower_wall_temperature_k=300, upper_wall_temperature_k=300)
    plateau = json.loads((SAMPLES / "phase-store.json").read_text())
    plateau["thermal"]["melting"].update(solidus_k=299, liquidus_k=299)
    offplane = {
        **plateau,
        "span": "full",
        "geometry": {
            "type": "voxel_body",
            "solid_runs": [[3840 + y * 96 + 35, 6] for y in range(18, 22)],
        },
    }
    return {
        "offplane": (offplane, {"window_s": 0.02, "max_steps": 160}, None),
        "center": (a, {}, 4000),
        "offset": (b, {}, 4000),
        "slow": (duct, {"window_s": 0.25, "max_steps": 32000}, 32000),
        "walls": (walls, {"window_s": 2, "max_steps": 100000}, 100000),
        "cooling": (cooling, {"window_s": 0.5, "max_steps": 24000}, None),
        "isothermal": (plateau, {"window_s": 0.02, "max_steps": 160}, None),
        "accelerating": (
            {**duct, "wall": "slip"},
            {
                "window_s": 0.05,
                "max_steps": 500,
                "relative_change": 0.5,
                "velocity_absolute_m_s": 1,
                "flow_absolute_m3_s": 1,
            },
            None,
        ),
        "wake": (
            json.loads((ROOT / "examples/reference-square.json").read_text()),
            {"max_steps": 4000},
            None,
        ),
    }


def dump(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


def continuation(report, steps):
    run = {
        k: copy.deepcopy(report[k])
        for k in ("format", "solver_revision", "case", "steps", "changes", "batches")
    }
    remaining = steps - run["steps"]
    if remaining < 0:
        raise ValueError("continuation must cover the original prefix")
    for count, repeats in [(16, remaining // 16), (remaining % 16, 1)]:
        if count and repeats:
            if run["batches"] and run["batches"][-1]["count"] == count:
                run["batches"][-1]["repeats"] += repeats
            else:
                run["batches"].append({"count": count, "repeats": repeats})
    run["steps"] = steps
    return run


def verify_stop(binary, work, name, report, steps):
    data = {}
    values = {}
    for kind, plan in [
        ("stopped", continuation(report, report["steps"])),
        ("long", continuation(report, steps)),
    ]:
        path = work / f"{name}-{kind}.json"
        dump(path, plan)
        data[kind] = json.loads(
            subprocess.check_output([binary, "--case", path, "--json"])
        )
        file = work / f"{name}-{kind}.vti"
        with file.open("wb") as f:
            subprocess.run([binary, "--case", path, "--vti"], stdout=f, check=True)
        meta, arrays = read_field(file)
        inspect(meta, arrays)
        assert meta["step"] == plan["steps"]
        values[kind] = arrays
    short, long = data["stopped"], data["long"]
    flow = report["steady"]["final_flow"]
    h = float(np.float32(report["case"]["cell_size_m"]))
    span = 8 * h
    np.testing.assert_allclose(
        [
            short["final"]["drag_n_per_m"] * span,
            short["final_flow"]["outlet_flow_m2_s"] * span,
            short["final_flow"]["pressure_drop_pa"],
        ],
        [flow["drag_n"], flow["outlet_flow_m3_s"], flow["section_pressure_drop_pa"]],
        atol=1e-12,
    )
    a, b = values["stopped"], values["long"]
    wet = a["solid_mask"] == 0
    facenames = ["u_xface_m_s", "v_yface_m_s", "w_zface_m_s"]
    qref = long["final_flow"]["outlet_flow_m2_s"] * span
    out = {
        "long_steps": steps,
        "long_outlet_flow_m3_s": qref,
        "long_section_drop_pa": long["final_flow"]["pressure_drop_pa"],
        "outlet_flow_error_m3_s": flow["outlet_flow_m3_s"] - qref,
        "section_drop_error_pa": flow["section_pressure_drop_pa"]
        - long["final_flow"]["pressure_drop_pa"],
        "drag_error_n": flow["drag_n"] - long["final"]["drag_n_per_m"] * span,
        "max_face_component_delta_m_s": max(
            float(np.max(abs(a[k].astype(float) - b[k]))) for k in facenames
        ),
        "max_fluid_pressure_delta_pa": float(
            np.max(
                abs(
                    a["kinematic_pressure_m2_s2"][wet].astype(float)
                    - b["kinematic_pressure_m2_s2"][wet]
                )
            )
        )
        * report["case"]["density_kg_m3"],
    }
    policy = report["steady"]["policy"]
    speed_scale = max(float(abs(a[k]).max()) for k in facenames)
    pressure_scale = (
        float(np.max(abs(a["kinematic_pressure_m2_s2"][wet])))
        * report["case"]["density_kg_m3"]
    )
    out["velocity_comparison_limit_m_s"] = (
        policy["velocity_absolute_m_s"] + policy["relative_change"] * speed_scale
    )
    out["pressure_comparison_limit_pa"] = (
        policy["pressure_absolute_pa"] + policy["relative_change"] * pressure_scale
    )
    assert out["max_face_component_delta_m_s"] <= out["velocity_comparison_limit_m_s"]
    assert out["max_fluid_pressure_delta_pa"] <= out["pressure_comparison_limit_pa"]
    if name == "slow":
        c = report["case"]
        height = 40 * h
        length = 96 * h
        mean = (
            (c["inlet_pressure_pa"] - c["outlet_pressure_pa"])
            * height**2
            / (12 * c["density_kg_m3"] * c["kinematic_viscosity_m2_s"] * length)
        )
        exact = mean * height * span
        # Discrete half-cell wall ghosts add a constant to the sampled parabola.
        grid = exact * (1 + 2 / 40**2)
        out.update(
            continuum_steady_flow_m3_s=exact,
            discrete_steady_flow_m3_s=grid,
            relative_to_discrete_steady=flow["outlet_flow_m3_s"] / grid - 1,
        )
        assert abs(out["relative_to_discrete_steady"]) < 0.005
    if name == "walls":
        out.update(
            max_temperature_change_k=float(
                abs(a["temperature_k"] - b["temperature_k"]).max()
            ),
            max_temperature_above_300k=float(a["temperature_k"].max() - 300),
        )
        assert out["max_temperature_above_300k"] < 0.011
    if name in ("center", "offset"):
        assert abs(out["outlet_flow_error_m3_s"]) / abs(qref) < 0.005
    return out


def timings(binary, work, name, rounds):
    stopped = json.loads((work / (name + "-run.json")).read_text())
    fixed = continuation({**stopped, "steps": 0, "batches": []}, 800)
    short = work / (name + "-4s.json")
    dump(short, fixed)
    commands = {
        "steady": ["--steady", work / (name + ".json"), work / (name + "-policy.json")],
        "fixed_same_stop": ["--case", work / (name + "-stopped.json"), "--json"],
        "fixed_4s": ["--case", short, "--json"],
        "fixed_20s": ["--case", work / (name + "-long.json"), "--json"],
    }
    measurements = {k: [] for k in commands}
    methods = list(commands)
    for rnd in range(rounds + 1):
        for k in methods[rnd % len(methods) :] + methods[: rnd % len(methods)]:
            start = time.perf_counter()
            report = json.loads(subprocess.check_output([binary, *commands[k]]))
            ms = 1000 * (time.perf_counter() - start)
            if k == "steady":
                assert (
                    report["steps"] == stopped["steps"]
                    and report["steady"]["status"] == "settled"
                )
            if rnd:
                measurements[k].append(ms)
    return {
        k: {"runs_ms": rows, "median_ms": statistics.median(rows)}
        for k, rows in measurements.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--binary", type=Path, default=ROOT / "target/release/lightweight-cfd"
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=[*fixtures(), "finite"],
        default=[*fixtures(), "finite"],
    )
    parser.add_argument("--browser", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive timed rounds required")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    binary = args.binary.resolve()
    configs = fixtures()
    if "finite" in args.cases:
        volume = json.loads(
            subprocess.check_output(
                [
                    binary,
                    "--stl",
                    SAMPLES / "tapered-block-mm.stl",
                    "--scale-to-m",
                    ".001",
                    "--case-only",
                ]
            )
        )
        volume.update(
            inlet="parabolic",
            wall="no_slip",
            inlet_speed_m_s=0.08,
            kinematic_viscosity_m2_s=0.002,
            max_fractional_volume_imbalance_per_step=2e-6,
        )
        configs["finite"] = (volume, {"window_s": 0.5, "max_steps": 12000}, 12000)
    summary = {}
    for name in args.cases:
        case, policy, long = configs[name]
        cp = work / (name + ".json")
        pp = work / (name + "-policy.json")
        dump(cp, case)
        dump(pp, policy)
        proc = subprocess.run(
            [binary, "--steady", cp, pp], capture_output=True, check=False
        )
        if not proc.stdout:
            raise RuntimeError(proc.stderr.decode())
        run = json.loads(proc.stdout)
        s = run["steady"]
        assert s["status"] == ("settled" if long else "budget_exhausted"), (
            name,
            s["status"],
            s["error"],
        )
        assert (proc.returncode == 0) == (s["status"] == "settled")
        dump(work / (name + "-run.json"), run)
        last = s["windows"][-1]
        summary[name] = {
            "revision": run["solver_revision"],
            "device": run["device"],
            "steps": run["steps"],
            "policy": s["policy"],
            "time_s": s["time_s"],
            "status": s["status"],
            "final": s["final_flow"],
            "temperature_max_k": s["temperature_max_k"],
            "liquid_fraction": s["material_liquid_fraction"],
            "last_window": last,
            "windows_checked": s["windows_checked"],
        }
        if long:
            summary[name]["continuation"] = verify_stop(binary, work, name, run, long)
        if name in ("isothermal", "offplane"):
            assert (
                s["temperature_max_k"] == 299
                and abs(s["material_liquid_fraction"] - 0.5) < 1e-4
            )
        print(name, run["steps"], s["status"], flush=True)
        dump(work / "validation.json", summary)
    for name in ("center", "offset"):
        if name in summary:
            summary[name]["timings"] = timings(binary, work, name, args.rounds)
    if args.browser:
        req = work / "browser-request.json"
        result = work / "browser-results.json"
        cases = [
            {
                "name": name,
                "case": configs[name][0],
                "policy": configs[name][1],
                "expected_status": summary[name]["status"],
            }
            for name in args.cases
        ]
        dump(req, {"cases": cases, "rounds": args.rounds})
        env = {
            **os.environ,
            "CFD_BIN": str(binary),
            "CFD_STEADY_REQUEST": str(req),
            "CFD_STEADY_OUTPUT": str(result),
        }
        subprocess.run(
            ["node", ROOT / "scripts/check_dual_runtime.mjs", "--steady"],
            cwd=ROOT,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for name, entry in json.loads(result.read_text()).items():
            run = entry.pop("report")
            dump(work / (name + "-browser-steady.json"), run)
            s = run["steady"]
            entry.update(
                steps=run["steps"],
                revision=run["solver_revision"],
                status=s["status"],
                final_flow=s["final_flow"],
                time_s=s["time_s"],
                temperature_max_k=s["temperature_max_k"],
                liquid_fraction=s["material_liquid_fraction"],
            )
            assert entry["revision"] == summary[name]["revision"]
            if "continuation" in summary[name]:
                ref = summary[name]["continuation"]
                entry["outlet_flow_minus_native_long_m3_s"] = (
                    s["final_flow"]["outlet_flow_m3_s"] - ref["long_outlet_flow_m3_s"]
                )
                entry["section_drop_minus_native_long_pa"] = (
                    s["final_flow"]["section_pressure_drop_pa"]
                    - ref["long_section_drop_pa"]
                )
            for key, ms in entry.get("timings", {}).items():
                entry["timings"][key] = {
                    "runs_ms": ms,
                    "median_ms": statistics.median(ms),
                }
            summary[name]["browser"] = entry
    dump(work / "validation.json", summary)


if __name__ == "__main__":
    main()

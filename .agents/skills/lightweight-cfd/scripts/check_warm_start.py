"""Prepare converged source fields and test warm starts on held-out pressure settings."""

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
TRAIN = [0.07, 0.12, 0.20, 0.28, 0.36]
HELD = [0.10, 0.175, 0.255, 0.31]
METHODS = ["cold", "reuse", "scaled", "linear", "cubic", "rbf"]
SOURCE_POLICY = {
    "relative_change": 0.0003,
    "velocity_absolute_m_s": 2e-7,
    "window_s": 1.0,
    "max_steps": 12000,
}


def dump(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


def invoke(binary, *args):
    return json.loads(subprocess.check_output([binary, *args]))


def field(binary, run, path):
    with path.open("wb") as out:
        subprocess.run([binary, "--case", run, "--vti"], stdout=out, check=True)
    meta, a = read_field(path)
    inspect(meta, a)
    return a


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument(
        "--binary", type=Path, default=ROOT / "target/release/lightweight-cfd"
    )
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--browser", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    if args.rounds < 1:
        p.error("positive timed rounds required")
    binary = args.binary.resolve()
    work = args.work.resolve()
    work.mkdir(exist_ok=True, parents=True)
    source_policy = work / "source-policy.json"
    dump(source_policy, SOURCE_POLICY)
    summary = {}
    browser_items = []
    for name, shift in [("center", 0.0), ("offset", 0.01)]:
        base = json.loads((ROOT / "web/samples/pressure-splitter.json").read_text())
        base["geometry"]["y_min_m"] += shift
        base["geometry"]["y_max_m"] += shift
        bank = []
        training = []
        for q in TRAIN:
            cp = work / f"{name}-source-{q}.json"
            dump(cp, {**base, "inlet_pressure_pa": q})
            t = time.perf_counter()
            seed = invoke(binary, "--steady-seed", cp, source_policy)
            training.append(1000 * (time.perf_counter() - t))
            bank.append(seed)
        bank_path = work / f"{name}-bank.json"
        dump(bank_path, bank)
        summary[name] = {
            "source_pressures_pa": TRAIN,
            "held_pressures_pa": HELD,
            "source_policy": SOURCE_POLICY,
            "source_end_steps": [s["initial_flow"]["capture"]["step"] for s in bank],
            "source_wall_ms": training,
            "bank_bytes": bank_path.stat().st_size,
            "cases": {},
        }
        print(name, "bank", round(sum(training)), flush=True)
        if args.prepare_only:
            continue
        for q in HELD:
            cp = work / f"{name}-target-{q}.json"
            target = {**base, "inlet_pressure_pa": q}
            dump(cp, target)
            browser_items.append(
                {"name": name, "head": q, "case": target, "bank": str(bank_path)}
            )
            results = {}
            for rnd in range(args.rounds + 1):
                modes = METHODS[rnd % len(METHODS) :] + METHODS[: rnd % len(METHODS)]
                for mode in modes:
                    t = time.perf_counter()
                    run = (
                        invoke(binary, "--steady", cp)
                        if mode == "cold"
                        else invoke(binary, "--steady-warm", cp, bank_path, mode)
                    )
                    ms = 1000 * (time.perf_counter() - t)
                    assert run["steady"]["status"] == "settled"
                    if rnd == 0:
                        results[mode] = {
                            "first_ms": ms,
                            "wall_ms": [],
                            "steps": run["steps"],
                            "revision": run["solver_revision"],
                            "flow": run["steady"]["final_flow"],
                            "first_window_max_velocity_change_m_s": run["steady"][
                                "windows"
                            ][0]["checks"][0]["max_departure"],
                        }
                        dump(work / f"{name}-{q}-{mode}-run.json", run)
                        if mode != "cold":
                            dump(work / f"{name}-{q}-{mode}.json", run["case"])
                    else:
                        assert results[mode]["steps"] == run["steps"]
                        results[mode]["wall_ms"].append(ms)
            # Independent trajectory from rest with a conservative time budget.
            long = invoke(binary, "--case", cp, "--steps", "6000", "--json")
            reference_run = work / "long.json"
            dump(reference_run, long)
            ref_field = field(binary, reference_run, work / "long.vti")
            qref = long["final_flow"]["outlet_flow_m3_s"]
            dpref = long["final_flow"]["pressure_drop_pa"]
            names = ["u_xface_m_s", "v_yface_m_s", "w_zface_m_s"]
            scale = max(float(abs(ref_field[k]).max()) for k in names)
            for mode, r in results.items():
                final = field(
                    binary, work / f"{name}-{q}-{mode}-run.json", work / "warm-stop.vti"
                )
                r["max_velocity_error_m_s"] = max(
                    float(np.max(abs(final[k].astype(float) - ref_field[k])))
                    for k in names
                )
                r["velocity_limit_m_s"] = 1e-5 + 0.005 * scale
                r["outlet_relative_error"] = r["flow"]["outlet_flow_m3_s"] / qref - 1
                r["pressure_drop_error_pa"] = (
                    r["flow"]["section_pressure_drop_pa"] - dpref
                )
                r["median_ms"] = statistics.median(r["wall_ms"])
                if mode != "cold":
                    seeded = json.loads((work / f"{name}-{q}-{mode}.json").read_text())
                    initial = work / "initial.json"
                    dump(
                        initial,
                        dict(format="lightweight-cfd-run-v1", case=seeded, steps=0),
                    )
                    initial_field = field(binary, initial, work / "initial.vti")
                    r["initial_max_velocity_error_m_s"] = max(
                        float(
                            np.max(abs(initial_field[k].astype(float) - ref_field[k]))
                        )
                        for k in names
                    )
                    r["initial_max_div_s_inv"] = float(
                        abs(initial_field["divergence_s_inv"]).max()
                    )
                assert (
                    abs(r["outlet_relative_error"]) < 0.005
                    and r["max_velocity_error_m_s"] <= r["velocity_limit_m_s"]
                ), (name, q, mode, r)
            summary[name]["cases"][str(q)] = {
                "reference_flow_m3_s": qref,
                "native": results,
            }
            print(
                name,
                q,
                [
                    (m, results[m]["steps"], round(results[m]["median_ms"]))
                    for m in METHODS
                ],
                flush=True,
            )
            dump(work / "study.json", summary)
    dump(work / "study.json", summary)
    if args.browser and not args.prepare_only:
        request = work / "browser-request.json"
        output = work / "browser-results.json"
        dump(
            request, {"items": browser_items, "methods": METHODS, "rounds": args.rounds}
        )
        env = {
            **os.environ,
            "CFD_BIN": str(binary),
            "CFD_WARM_REQUEST": str(request),
            "CFD_WARM_OUTPUT": str(output),
        }
        subprocess.run(
            ["node", ROOT / "scripts/check_dual_runtime.mjs", "--warm"],
            cwd=ROOT,
            env=env,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        for entry in json.loads(output.read_text()):
            target = summary[entry["name"]]["cases"][str(entry["head"])]
            for m, r in entry["methods"].items():
                r["median_ms"] = statistics.median(r["wall_ms"])
                r["outlet_relative_error"] = (
                    r["flow"]["outlet_flow_m3_s"] / target["reference_flow_m3_s"] - 1
                )
                assert (
                    abs(r["outlet_relative_error"]) < 0.005
                    and r["revision"] == target["native"][m]["revision"]
                )
            target["browser"] = entry["methods"]
        dump(work / "study.json", summary)


if __name__ == "__main__":
    main()

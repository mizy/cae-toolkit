"""Measure matched projection tolerances on one calibration source and two held-out sources.

Writes replay inputs, a same-grid double-precision reference force window per source,
and the measured errors. Optional Chrome measurements use the shared dual-runtime harness.
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
from check_acoustic_spectrum import compare_source, reference_force, verify

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("taper", "web/samples/tapered-block-mm.stl", 1.0, "uniform", "slip"),
    (
        "tetra",
        "examples/volume-operator/oblique-tetra-mm.stl",
        0.85,
        "parabolic",
        "no_slip",
    ),
    ("wedges", "examples/volume-operator/tandem-wedges-mm.stl", 1.1, "uniform", "slip"),
]
METHODS = [("baseline", 2e-4), ("learned", 2e-4), ("baseline", 2e-6), ("learned", 2e-6)]


def prepare(binary, work):
    models = []
    observer = json.loads((ROOT / "examples/axial-observer.json").read_text())
    for name, asset, speed, inlet, wall in CASES:
        raw = subprocess.check_output(
            [binary, "--stl", ROOT / asset, "--scale-to-m", ".001", "--case-only"]
        )
        case = json.loads(raw)
        case.update(inlet_speed_m_s=speed, inlet=inlet, wall=wall)
        dt = float(np.float32(case["time_step_s"]))
        changes = []
        if name == "wedges":
            # Smooth 6.25 Hz forcing after the initial ramp. Record every changed inlet.
            changes = [
                {
                    "step": i,
                    "inlet_speed_m_s": float(
                        np.float32(
                            speed
                            + 0.025 * math.sin(2 * math.pi * 6.25 * (i - 160) * dt)
                        )
                    ),
                }
                for i in range(161, 771)
            ]
        run = {
            "format": "lightweight-cfd-run-v1",
            "steps": 770,
            "case": case,
            "changes": changes,
        }
        ref_path = work / (name + "-reference.json")
        ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
        if ref.get("run") != run or ref.get("observer") != observer:
            force = reference_force(
                run, observer["first_step"] - 2, observer["samples"] + 4
            )
            ref = {"run": run, "observer": observer, "force": force.tolist()}
            ref_path.write_text(json.dumps(ref, allow_nan=False))
        models.append((name, ref))
    return models


def validate_measurement(report, force):
    verify(report)
    final = report["source_projection"]
    first = report["force_first_step"]
    assert final["checked_through_step"] >= first + len(report["streamwise_drag_n"]) - 1
    assert final["peak_divergence_per_s"] <= final["tolerance_per_s"]
    measured = compare_source(report, force)
    measured.update(
        band_db=report["band"]["hann_band_spl_db"],
        full_db=report["signal"]["ac_spl_db"],
        peak_hz=report["signal"]["spectrum"]["peak_bin_hz"],
        solver_revision=report["solver_revision"],
        device=report["device"],
        projection=final,
    )
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument(
        "--binary", type=Path, default=ROOT / "target/release/lightweight-cfd"
    )
    parser.add_argument(
        "--rounds", type=int, default=3, help="rotated timed rounds after one warmup"
    )
    parser.add_argument("--browser", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("positive timed round count required")
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    binary = args.binary.resolve()
    setups = prepare(binary, work)
    output = {}
    for name, ref in setups:
        force = np.asarray(ref["force"])
        observer_file = work / (name + "-observer.json")
        observer_file.write_text(json.dumps(ref["observer"]))
        variants = []
        for mode, limit in METHODS:
            run = {
                **ref["run"],
                "case": {
                    **ref["run"]["case"],
                    "pressure": mode,
                    "max_fractional_volume_imbalance_per_step": limit,
                },
            }
            path = work / f"{name}-{mode}-{limit:g}-run.json"
            path.write_text(json.dumps(run))
            variants.append({"key": path.stem, "run": run, "path": str(path)})
        samples = {}
        for rnd in range(args.rounds + 1):
            for v in variants[rnd % len(variants) :] + variants[: rnd % len(variants)]:
                start = time.perf_counter()
                report = json.loads(
                    subprocess.check_output(
                        [binary, "--sound", v["path"], observer_file]
                    )
                )
                ms = 1000 * (time.perf_counter() - start)
                if rnd == 0:
                    samples[v["key"]] = {
                        "first_ms": ms,
                        "ms": [],
                        "result": validate_measurement(report, force),
                    }
                    (work / (v["key"] + "-native-report.json")).write_text(
                        json.dumps(report)
                    )
                else:
                    samples[v["key"]]["ms"].append(ms)
        output[name] = {"native": samples}
        if args.browser:
            req = work / (name + "-request.json")
            dest = work / (name + "-chrome.json")
            req.write_text(
                json.dumps(
                    {
                        "observer": ref["observer"],
                        "variants": variants,
                        "rounds": args.rounds,
                    }
                )
            )
            env = {
                **os.environ,
                "CFD_BIN": str(binary),
                "CFD_ACCURACY_REQUEST": str(req),
                "CFD_ACCURACY_RESULT": str(dest),
            }
            subprocess.run(
                ["node", ROOT / "scripts/check_dual_runtime.mjs", "--source-tolerance"],
                cwd=ROOT,
                env=env,
                stdout=subprocess.DEVNULL,
                check=True,
            )
            browser = json.loads(dest.read_text())
            for key, row in browser.items():
                report = row.pop("report")
                (work / (key + "-browser-report.json")).write_text(json.dumps(report))
                row["result"] = validate_measurement(report, force)
                assert (
                    row["result"]["solver_revision"]
                    == samples[key]["result"]["solver_revision"]
                )
            output[name]["browser"] = browser
        for backend, rows in output[name].items():
            for key, row in rows.items():
                row["median_ms"] = statistics.median(row["ms"])
                print(
                    name,
                    backend,
                    key,
                    round(row["median_ms"]),
                    round(row["result"]["band_level_error_db"], 3),
                    flush=True,
                )
        (work / "tolerance-results.json").write_text(
            json.dumps(output, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()

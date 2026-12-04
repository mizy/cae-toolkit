"""Recompute a matched-time axial receiver on the tapered-block fixture.

The spatial grid is held fixed. On refinement the inlet ramp, observation
interval and frequency bins stay aligned in physical time.
"""

import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from check_acoustic_spectrum import verify


def study(binary, stl, work, pressure="baseline", imbalance=None, first=256):
    case = json.loads(
        subprocess.check_output(
            [binary, "--stl", stl, "--scale-to-m", "0.001", "--case-only"]
        )
    )
    out = []
    for factor in (1, 2):
        obs = {
            "axial_offset_m": 100.0,
            "sound_speed_m_s": 343.0,
            "reference_pressure_pa": 2e-5,
            "first_step": first * factor,
            "samples": 512 * factor,
            "band_hz": [2.0, 20.0],
        }
        changes = []
        if factor == 2:
            changes = [{"step": 1, "inlet_speed_m_s": 0.5}]
            changes.extend(
                {"step": i, "inlet_speed_m_s": i / 120} for i in range(61, 121)
            )
        plan = {
            "format": "lightweight-cfd-run-v1",
            "case": {
                **case,
                "pressure": pressure,
                "time_step_s": case["time_step_s"] / factor,
            },
            "changes": changes,
            "steps": obs["first_step"] + obs["samples"] + 1,
        }
        if imbalance is not None:
            # Compare discretization at a matched divergence tolerance in s^-1.
            plan["case"]["max_fractional_volume_imbalance_per_step"] = (
                imbalance / factor
            )
        run = work / "run.json"
        settings = work / "observer.json"
        saved = work / "sound.json"
        run.write_text(json.dumps(plan))
        settings.write_text(json.dumps(obs))
        start = time.perf_counter()
        raw = subprocess.check_output([binary, "--sound", run, settings])
        fresh_ms = 1000 * (time.perf_counter() - start)
        saved.write_bytes(raw)
        result = json.loads(raw)
        signal = result["signal"]
        check = verify(result)
        settings.write_text(json.dumps({**obs, "axial_offset_m": -200.0}))
        times = []
        for _ in range(5):
            start = time.perf_counter()
            cached = json.loads(
                subprocess.check_output([binary, "--sound", saved, settings])
            )
            times.append(1000 * (time.perf_counter() - start))
            assert cached["load_origin"] == "stored-force-window"
            assert (
                abs(cached["signal"]["ac_spl_db"] - signal["ac_spl_db"] + 6.020599913)
                < 1e-8
            )
        out.append(
            {
                "solver_revision": result["solver_revision"],
                "device": result["device"],
                "dt_s": signal["sample_interval_s"],
                "first_source_step": obs["first_step"],
                "projection": result.get("source_projection"),
                "samples": obs["samples"],
                "travel_time_s": signal["travel_time_s"],
                "full_band_ac_spl_db": signal["ac_spl_db"],
                "peak_derivative_amplitude_ratio": result[
                    "peak_derivative_amplitude_ratio"
                ],
                "band": result["band"],
                "scipy_check": check,
                "force_replay_and_analysis_ms": fresh_ms,
                "reuse_including_process_ms_median": statistics.median(times),
                "reuse_runs_ms": times,
            }
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--binary", type=Path, default=root / "target/release/lightweight-cfd"
    )
    parser.add_argument(
        "--pressure", choices=("baseline", "learned"), default="baseline"
    )
    parser.add_argument(
        "--imbalance",
        type=float,
        help="coarse-step fractional limit, halved when dt is halved",
    )
    parser.add_argument("--first-step", type=int, default=256)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(
            json.dumps(
                study(
                    args.binary.resolve(),
                    root / "web/samples/tapered-block-mm.stl",
                    Path(tmp),
                    args.pressure,
                    args.imbalance,
                    args.first_step,
                ),
                indent=2,
                allow_nan=False,
            )
        )

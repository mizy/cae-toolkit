"""@entry Benchmark the native volume path on a fixed trajectory checkpoint."""

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_cfd import move_case
from case_data import read_case
from latent_solver import LatentSolver

CHANNELS = ("u/U", "v/U", "w/U", "Cp")


def clock():
    return time.perf_counter_ns()


def milliseconds(start):
    return (clock() - start) / 1_000_000


def statistics(values):
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "samples_ms": values,
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fields_difference(prediction, target):
    error = prediction.astype(np.float64) - target
    return {
        "rmse": dict(zip(CHANNELS, np.sqrt(np.mean(error**2, axis=(0, 1))).tolist())),
        "max_abs": dict(zip(CHANNELS, np.max(np.abs(error), axis=(0, 1)).tolist())),
    }


def prepare(model, case):
    field = model.bind(case)
    initial = case.get("initial_uniform")
    if initial is None:
        initial = case["initial_xyz"], case["initial_values"]
    return field.start(initial)


def torch_benchmark(model, case, rounds, device):
    synchronizer = torch.mps.synchronize if device == "mps" else lambda: None
    model = model.to(device).eval()
    case = move_case(case, device)
    coords = case["volume_xyz"]
    intervals = list(zip(case["times"].diff(), case["controls"], strict=True))

    def solve(initial):
        frame = initial
        rows = [frame.network.query(frame.z, coords, "volume")]
        for dt, controls in intervals:
            frame = frame.step(dt, controls)
            rows.append(frame.network.query(frame.z, coords, "volume"))
        return torch.stack(rows)

    def readback(output):
        return output.cpu().numpy().copy()

    def timed(callable_, *args):
        started = clock()
        value = callable_(*args)
        synchronizer()
        return value, milliseconds(started)

    def predict(initial):
        return readback(solve(initial))

    def query(frame):
        return frame.network.query(frame.z, coords, "volume")

    for _ in range(2):
        predict(prepare(model, case))
    end_to_end = []
    prepared = []
    for _ in range(rounds):
        prediction, duration = timed(lambda: readback(solve(prepare(model, case))))
        end_to_end.append(duration)
        # A bound case can be reused between predictions on these coordinates.
        frame = prepare(model, case)
        synchronizer()
        _, duration = timed(predict, frame)
        prepared.append(duration)

    # Synchronize every phase only for a separately reported diagnostic pass.
    phases = {name: [] for name in ("bind_initial", "step", "decode", "readback")}
    for _ in range(rounds):
        frame, dt_ms = timed(prepare, model, case)
        phases["bind_initial"].append(dt_ms)
        first, decode_ms = timed(query, frame)
        rows = [first]
        step_ms = 0.0
        for dt, controls in intervals:
            frame, t = timed(frame.step, dt, controls)
            row, q = timed(query, frame)
            rows.append(row)
            step_ms += t
            decode_ms += q
        _, elapsed = timed(readback, torch.stack(rows))
        phases["step"].append(step_ms)
        phases["decode"].append(decode_ms)
        phases["readback"].append(elapsed)
    return prediction, {
        "end_to_end": statistics(end_to_end),
        "prepared_end_to_end": statistics(prepared),
        "separately_synchronized_phases": {
            name: statistics(values) for name, values in phases.items()
        },
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("case", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--backend", action="append", choices=("cpu", "mps", "mlx"))
    args = parser.parse_args()
    if args.rounds < 1 or args.threads < 1:
        parser.error("Rounds and threads must be positive")
    torch.set_num_threads(args.threads)

    case = read_case(args.case)
    target = case["volume"].numpy()
    backends = args.backend or ["cpu", "mps", "mlx"]
    report = {
        "format": "ai-cfd-trajectory-native-benchmark-v1",
        "platform": platform.platform(),
        "torch": torch.__version__,
        "checkpoint_sha256": digest(args.checkpoint),
        "case_sha256": digest(args.case),
        "shape": list(target.shape),
        "rounds": args.rounds,
        "threads": args.threads,
        "device": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    reference = None
    for device in dict.fromkeys(["cpu", *backends]):
        print(f"Benchmarking {device}", flush=True)
        model = LatentSolver.from_checkpoint(args.checkpoint)
        try:
            if device == "mlx":
                from native_mlx import mlx_benchmark

                prediction, timings = mlx_benchmark(model, case, args.rounds)
            else:
                prediction, timings = torch_benchmark(model, case, args.rounds, device)
            if not np.isfinite(prediction).all() or prediction.shape != target.shape:
                raise ValueError(
                    "Backend returned nonfinite fields or incorrect volume shape"
                )
            if device == "cpu":
                reference = prediction
            output = args.output.with_name(f"{args.output.stem}-{device}.f32")
            prediction.astype("<f4").tofile(output)
            report["device"][device] = {
                "status": "passed",
                **timings,
                "against_cpu": fields_difference(prediction, reference),
                "against_CFD": fields_difference(prediction[1:], target[1:]),
                "prediction_sha256": digest(output),
            }
        except (ImportError, NotImplementedError, RuntimeError) as error:
            report["device"][device] = {
                "status": "failed",
                "error": str(error),
            }
            print(f"{device} failed: {error}", flush=True)
            if device == "cpu":
                raise
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(device, report["device"][device]["status"], flush=True)


if __name__ == "__main__":
    main()

"""Evaluate one trained trajectory checkpoint on the archived obstacle field."""

import argparse
import json
from pathlib import Path

import torch
from ai_cfd import constraint_loss, rollout, targets_for_window
from case_data import read_case
from latent_solver import LatentSolver


@torch.inference_mode()
def evaluate(model, case, options):
    """@entry Score all observed volume points at fixed frames and averaging window."""
    times = case["times"]
    truth = case["volume"]
    if len(times) < 2 or not torch.isfinite(truth).all() or not truth.shape[1]:
        raise ValueError("Expected complete transient volume labels")
    predictions = rollout(
        model,
        case,
        {"volume": case["volume_xyz"], "wall": case["wall_xyz"][:0]},
        (1, len(times) - 1),
        2048,
    )
    error = predictions["volume"] - truth
    if not torch.isfinite(error).all():
        raise ValueError("Nonfinite decoded field")
    mean_target = targets_for_window(truth[1:], times[1:])
    field_loss = (
        error.square().mean()
        + (predictions["mean_volume"] - mean_target).square().mean()
    ) / 2
    penalty = constraint_loss(
        predictions,
        {"volume": truth},
        options["span_mean_weight"],
        options["span_fluctuation_weight"],
        0,
    )
    groups = {}
    for horizon in (2, 5, 20):
        if horizon >= len(times):
            continue
        window = error[1 : horizon + 1]
        groups[str(horizon)] = {
            "rmse": window.square().mean((0, 1)).sqrt().tolist(),
            "last_frame_rmse": window[-1].square().mean(0).sqrt().tolist(),
            "hold_initial": (truth[:1] - truth[1 : horizon + 1])
            .square()
            .mean((0, 1))
            .sqrt()
            .tolist(),
            "last_frame_hold_initial": (truth[0] - truth[horizon])
            .square()
            .mean(0)
            .sqrt()
            .tolist(),
            "w_mean_bias_rms": window[..., 2].mean(1).square().mean().sqrt().item(),
        }
    return {
        "frames": len(times),
        "points": truth.shape[1],
        "horizons": groups,
        "fixed_window_loss": (field_loss + penalty).item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = LatentSolver.from_checkpoint(args.checkpoint).eval()
    report = {
        "checkpoint": str(args.checkpoint),
        "config": model.config,
        "seed": checkpoint["seed"],
        "epoch": checkpoint["epochs"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "bytes": args.checkpoint.stat().st_size,
        "channels": ["u/U", "v/U", "w/U", "Cp"],
        "cases": {
            str(path): evaluate(model, read_case(path), checkpoint["training_options"])
            for path in args.cases
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Compare trajectory checkpoints against immutable lightweight CFD splits."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from ai_cfd import rollout
from case_data import near_wake, read_case
from latent_solver import LatentSolver


def rmse(error):
    return error.square().mean((0, 1)).sqrt().tolist()


def direction_metrics(velocity, truth, threshold):
    truth_speed = truth.norm(dim=-1)
    predicted_speed = velocity.norm(dim=-1)
    observed = truth_speed >= threshold
    if not observed.any():
        return None
    cosine = (velocity * truth).sum(dim=-1) / (predicted_speed * truth_speed).clamp_min(
        1e-8
    )
    angle = cosine[observed].clamp(-1, 1).acos().rad2deg()
    return {
        "sample_count": int(observed.sum()),
        "mean_deg": angle.mean().item(),
        "median_deg": angle.quantile(0.5).item(),
        "p90_deg": angle.quantile(0.9).item(),
        "under_15_deg": (angle < 15).float().mean().item(),
    }


def score_fields(predict, case):
    truth = case["volume"]
    error = predict - truth
    cp_error = error[..., 3]
    motion_error = error.diff(dim=0)
    future = slice(1, None)
    post_ramp = slice(8, None)
    wake = near_wake(case, case["volume_xyz"])
    return {
        "frames": len(truth),
        "points_each_frame": truth.shape[1],
        "wake_points_each_frame": int(wake.sum()),
        "first_two_rmse": rmse(error[1:3]),
        "first_five_rmse": rmse(error[1:6]),
        "all_future_rmse": rmse(error[future]),
        "post_ramp_rmse": rmse(error[post_ramp]),
        "frame_8_rmse": rmse(error[8:9]),
        "frame_20_rmse": rmse(error[-1:]),
        "frame_change_rmse": rmse(motion_error),
        "pressure_shape_rmse": (
            cp_error[future] - cp_error[future].mean(dim=1, keepdim=True)
        )
        .square()
        .mean()
        .sqrt()
        .item(),
        "pressure_mean_at_7_8": predict[7:9, :, 3].mean(dim=1).tolist(),
        "future_velocity_direction": direction_metrics(
            predict[future, :, :3], truth[future, :, :3], 0.15
        ),
        "wake_velocity_direction_after_ramp": (
            direction_metrics(
                predict[post_ramp, wake, :3], truth[post_ramp, wake, :3], 0.15
            )
            if wake.any()
            else None
        ),
    }


@torch.inference_mode()
def evaluate(manifest, checkpoints, splits):
    """@entry Evaluate fixed probes and autonomous rollouts on the requested corpus partitions."""
    torch.set_num_threads(2)
    root = manifest.parent
    corpus = json.loads(manifest.read_text())
    cases = {}
    for row in corpus["cases"]:
        if row["split"] not in splits:
            continue
        path = root / row["archive"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["case_sha256"]:
            raise ValueError(f"Corpus archive checksum differs: {path}")
        cases[row["id"]] = (row["split"], read_case(path))
    if not cases:
        raise ValueError("No cases match the requested splits")
    result = {"channels": ["u/U", "v/U", "w/U", "Cp"], "cases": {}}
    for name, (split, case) in cases.items():
        truth = case["volume"]
        if len(truth) != 21 or not torch.isfinite(truth).all():
            raise ValueError(f"Expected 21 complete CFD frames for {name}")
        result["cases"][name] = {
            "split": split,
            "truth_pressure_mean_at_7_8": truth[7:9, :, 3].mean(1).tolist(),
            "hold_initial": score_fields(truth[:1].expand_as(truth), case),
        }
    for label, path in checkpoints:
        model = LatentSolver.from_checkpoint(path)
        for name, (_, case) in cases.items():
            volume = rollout(
                model,
                case,
                {"volume": case["volume_xyz"], "wall": case["wall_xyz"][:0]},
                (1, 20),
                2048,
            )["volume"]
            if not torch.isfinite(volume).all():
                raise ValueError(f"Nonfinite rollout from {label} in {name}")
            result["cases"][name][label] = score_fields(volume, case)
    result["checkpoints"] = {
        name: {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        for name, path in checkpoints
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--checkpoint",
        nargs=2,
        action="append",
        metavar=("LABEL", "PATH"),
        required=True,
    )
    parser.add_argument(
        "--splits", nargs="+", default=["geometry_holdout", "speed_holdout"]
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoints = [(name, Path(path)) for name, path in args.checkpoint]
    result = evaluate(args.manifest, checkpoints, args.splits)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

"""Compare within-wheel Cd variation and between-wheel ranking on repeated validation draws."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from coefficient_pretrain import SurfaceDraws, load_surfaces, predictions, read_manifest
from latent_solver import LatentSolver
from scipy.stats import rankdata


def correlation(x, y):
    x = x - np.mean(x, axis=-1, keepdims=True)
    y = y - np.mean(y, axis=-1, keepdims=True)
    return np.sum(x * y, axis=-1) / np.sqrt(
        np.sum(x * x, axis=-1) * np.sum(y * y, axis=-1)
    )


def rank_correlation(x, y):
    return correlation(rankdata(x, axis=-1), rankdata(y, axis=-1))


def fluctuations(y, threshold):
    diff = np.stack([np.abs(y[a] - y[b]) for a, b in combinations(range(len(y)), 2)])
    medians = np.median(diff, axis=0)
    wheel_draws = np.random.default_rng(7614).integers(
        len(medians), size=(2000, len(medians))
    )
    bootstrap = np.median(diff.T[wheel_draws], axis=(1, 2))
    return {
        "wheels": len(medians),
        "draw_pairs_per_wheel": len(diff),
        "pooled_median_abs_pair_diff": float(np.median(diff)),
        "pooled_median_wheel_bootstrap_ci95": np.quantile(
            bootstrap, [0.025, 0.975]
        ).tolist(),
        "pooled_p90_abs_pair_diff": float(np.quantile(diff, 0.9)),
        "median_within_wheel_range": float(np.median(np.ptp(y, axis=0))),
        "wheels_with_median_below_threshold": int(np.sum(medians < threshold)),
    }


def rank_eval(y, truth):
    rho = rank_correlation(y, truth)
    return {
        "spearman_by_draw": rho.tolist(),
        "mean_single_draw_spearman": float(rho.mean()),
        "pearson_by_draw": correlation(y, truth).tolist(),
        "spearman_of_average_prediction": float(rank_correlation(y.mean(0), truth)),
        "nominal_predicted_cd_sd": float(np.std(y[0])),
        "truth_cd_sd": float(np.std(truth)),
        "cd_mae_by_draw": np.abs(y - truth).mean(-1).tolist(),
    }


def paired_rank_interval(truth, base, candidate):
    # Resample wheel IDs as paired observations. The six draws on one wheel are correlated.
    ids = np.random.default_rng(7614).integers(0, len(truth), size=(4000, len(truth)))
    delta = rank_correlation(candidate[ids], truth[ids]) - rank_correlation(
        base[ids], truth[ids]
    )
    return np.quantile(delta, [0.025, 0.975]).tolist()


def main():
    """@entry Score three completed matched runs on the same unseen raw surface draws."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--original-probe", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = args.experiment
    plan = json.loads((root / "protocol.json").read_text())
    source, digest = read_manifest(args.manifest, root / "meshes256")
    records = sorted(
        (r for r in source if r["source"] == "drivaerrim" and r["split"] == "val"),
        key=lambda r: r["case_id"],
    )
    if len(records) != 92:
        raise ValueError("Expected all 92 historical Rim validation records")
    ids = [r["case_id"] for r in records]
    truth = np.array([r["targets"][0] for r in records])
    previous = json.loads(args.original_probe.read_text())
    subset = np.array([ids.index(i) for i in previous["case_ids"]])
    if len(subset) != 12 or not np.array_equal(
        truth[subset], np.array(previous["truth"])[:, 0]
    ):
        raise ValueError("Original threshold probe differs")
    threshold = plan["threshold_cd"]
    result = {
        "threshold_cd": threshold,
        "case_ids": ids,
        "original_probe_ids": previous["case_ids"],
        "arms": {},
    }
    outputs = []
    initial_and_order = set()
    for arm in plan["arms"]:
        directory = root / arm
        report = json.loads((directory / "report.json").read_text())
        weights = directory / "best.pt"
        ck = torch.load(weights, weights_only=True, map_location="cpu")
        history = [
            json.loads(line)
            for line in (directory / "history.jsonl").read_text().splitlines()
        ]
        initial_and_order.add(
            (report["initial_state_sha256"], report["training_order_sha256"])
        )
        if (
            report["checkpoint_sha256"]
            != hashlib.sha256(weights.read_bytes()).hexdigest()
            or ck["manifest_sha256"] != digest
        ):
            raise ValueError("Checkpoint provenance mismatch")
        if (
            set(ck["train_ids"])
            != {r["case_id"] for r in source if r["split"] == "train"}
            or len(history) != plan["epochs"]
            or any(
                r["train_records"] != 4121 or r["observed_labels"] != 8216
                for r in history
            )
        ):
            raise ValueError("Unmatched training exposure")
        selected = min(history, key=lambda r: r["validation_standardized_mse"])
        if selected["epoch"] != ck["epoch"]:
            raise ValueError("Validation selection mismatch")
        cache = root / ("meshes1024" if arm == "resample1024" else "meshes256")
        _, cache_digest = read_manifest(args.manifest, cache)
        if cache_digest != digest:
            raise ValueError("Mismatched evaluation catalogue")
        model = LatentSolver(**ck["config"])
        model.restore_weights(ck["state"])
        model.eval()
        pool = load_surfaces(records, cache, model, ck.get("domain_bounds"))
        draws = SurfaceDraws(records, cache, pool, "validation")
        if (
            draws.offsets != plan["evaluation_offsets"]
            or draws.offsets != previous["sampler_seed_offsets"]
        ):
            raise ValueError("Validation seed offsets differ from original protocol")
        meta = json.loads((cache / "source.json").read_text())
        if arm.startswith("resample"):
            if [r["sampling_offset"] for r in history] != meta["seed_offsets"][
                "training"
            ] or set(draws.offsets) & set(meta["seed_offsets"]["training"]):
                raise ValueError("Invalid or overlapping draw schedule")
        elif any(r.get("sampling_offset", 0) != 0 for r in history):
            raise ValueError("Fixed control changed training draws")
        with torch.inference_mode():
            measured = np.stack(
                [
                    predictions(
                        model, draws.select(model, i), torch.arange(len(records)), 32
                    ).numpy()
                    for i in range(len(draws.offsets))
                ]
            )
        nominal = {
            r["case_id"]: float(r["cd_pred"])
            for r in csv.DictReader((directory / "predictions.csv").open())
            if r["split"] == "val" and r["source"] == "drivaerrim"
        }
        np.testing.assert_allclose(
            measured[0, :, 0], [nominal[i] for i in ids], atol=2e-6, rtol=1e-5
        )
        cd = measured[:, :, 0].astype(float)
        stats = {
            "selected_epoch": ck["epoch"],
            "points": meta["samples"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "original_probe": fluctuations(cd[:, subset], threshold),
            "all_wheels": fluctuations(cd, threshold),
            "ranking": rank_eval(cd, truth),
        }
        if outputs:
            stats["nominal_spearman_difference_ci95_vs_fixed"] = paired_rank_interval(
                truth, outputs[0][1][0, :, 0], cd[0]
            )
        outputs.append((arm, measured))
        result["arms"][arm] = stats
    if len(initial_and_order) != 1:
        raise ValueError(
            "The three runs have different initial weights or training orders"
        )
    result["initial_state_sha256"], result["training_order_sha256"] = (
        initial_and_order.pop()
    )
    with (root / "rim-predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "arm",
                "seed_offset",
                "case_id",
                "cd_truth",
                "cl_truth",
                "cd_pred",
                "cl_pred",
                "in_original_probe",
            ]
        )
        for arm, data in outputs:
            for delta, draw in zip(plan["evaluation_offsets"], data, strict=True):
                for i, (r, pred) in enumerate(zip(records, draw, strict=True)):
                    writer.writerow(
                        [
                            arm,
                            delta,
                            r["case_id"],
                            *r["targets"],
                            *pred.tolist(),
                            int(i in subset),
                        ]
                    )
    (root / "comparison.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    for key, stats in result["arms"].items():
        print(key, stats["original_probe"], stats["ranking"], flush=True)


if __name__ == "__main__":
    main()

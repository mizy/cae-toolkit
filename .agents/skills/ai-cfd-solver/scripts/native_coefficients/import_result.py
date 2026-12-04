"""Convert finished native outputs into the solver's existing checkpoint and static report formats."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_cfd import save_checkpoint
from coefficient_pretrain import metrics
from latent_solver import LatentSolver


def read(path):
    return json.loads(path.read_bytes())


def collect(args):
    """@entry Import weights and score already-produced native predictions; no training or inference."""
    torch.set_num_threads(1)
    raw = args.manifest.read_bytes()
    meta = read(args.bundle / "export.json")
    if hashlib.sha256(raw).hexdigest() != meta["manifest_sha256"]:
        raise ValueError("Manifest differs from native dataset")
    records = [r for r in json.loads(raw)["cases"] if r["split"] in ("train", "val")]
    if [r["case_id"] for r in records] != read(args.bundle / "rows.json"):
        raise ValueError("Native row mapping differs from manifest")
    origin = torch.load(args.resume, map_location="cpu", weights_only=True)
    if (
        hashlib.sha256(args.resume.read_bytes()).hexdigest()
        != meta["source_checkpoint_sha256"]
    ):
        raise ValueError("Starting checkpoint hash differs from the native input")
    job = origin["job"]
    best = dict(origin["best_checkpoint"])
    history = list(origin["history"])
    if (
        len(history) != meta["start_epoch"]
        or meta["seed"] != job["seed"]
        or job["manifest"] != meta["manifest_sha256"]
    ):
        raise ValueError("Starting checkpoint differs from native export")
    ntrain = len(best["train_ids"])
    expected_labels = sum(
        sum(t is not None and np.isfinite(t) for t in r["targets"])
        for r in records
        if r["split"] == "train"
    )
    for e in range(len(history) + 1, job["epochs"] + 1):
        r = read(args.run / f"epoch-{e:03d}" / "metrics.json")
        if r["epoch"] != e or r["observed_labels"] != expected_labels:
            raise ValueError("Incomplete native training exposure")
        history.append(
            {
                **r,
                "train_records": ntrain,
                "sampling_offset": best["mesh_cache"]["seed_offsets"]["training"][
                    e - 1
                ],
            }
        )
    selected, script = (args.run / "selected.txt").read_text().splitlines()
    e = int(selected)
    if min(history, key=lambda r: r["validation_standardized_mse"])["epoch"] != e:
        raise ValueError("Validation-selected weights differ")
    # Resolve the selected artifact independently of the working directory of the native process.
    model_path = (
        args.bundle / "initial-best.pt"
        if e <= meta["start_epoch"]
        else args.run / f"epoch-{e:03d}" / "model.pt"
    )
    if Path(script).name != model_path.name:
        raise ValueError("Invalid selected module manifest")
    module = torch.jit.load(str(model_path), map_location="cpu")
    state = dict(module.model.state_dict())
    checker = LatentSolver(**best["config"])
    checker.restore_weights(state)
    best.update(
        state=state,
        epoch=e,
        validation_standardized_mse=history[e - 1]["validation_standardized_mse"],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    weights = args.output / "best.pt"
    save_checkpoint(weights, best)
    (args.output / "history.jsonl").write_text(
        "".join(json.dumps(r, allow_nan=False) + "\n" for r in history)
    )
    report = {
        "seed": meta["seed"],
        "epochs": job["epochs"],
        "selected_epoch": e,
        "device": history[e - 1].get("execution_device", "mps"),
        "architecture": best["config"],
        "runtime": {
            "original_epochs": meta["start_epoch"],
            "native_epochs": job["epochs"] - meta["start_epoch"],
            "native": "C++/LibTorch",
            "native_devices": sorted(
                {
                    r.get("execution_device", "mps")
                    for r in history[meta["start_epoch"] :]
                }
            ),
        },
        "training_order_sha256": meta["training_order_sha256"],
        "manifest_sha256": meta["manifest_sha256"],
        "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "training_resampled": True,
        "optimizer": {
            "name": "AdamW",
            "lr": job["lr"],
            "batch": job["batch"],
            "schedule": "cosine",
        },
        "splits": {},
    }
    with (args.output / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case_id",
                "source",
                "geometry_hash",
                "split",
                "cd_truth",
                "cl_truth",
                "cd_pred",
                "cl_pred",
            ]
        )
        for split in ("train", "val"):
            expected = {i for i, r in enumerate(records) if r["split"] == split}
            with (args.run / f"nominal-{split}.csv").open() as src:
                values = list(csv.DictReader(src))
            ids = [int(r["row"]) for r in values]
            if len(ids) != len(expected) or set(ids) != expected:
                raise ValueError("Native prediction membership differs")
            rows = [records[i] for i in ids]
            truth = torch.tensor(np.array([r["targets"] for r in rows], dtype="f4"))
            pred = torch.tensor(
                [[float(r["cd"]), float(r["cl"])] for r in values], dtype=torch.float32
            )
            if not pred.isfinite().all():
                raise ValueError("Nonfinite native prediction")
            pred[:, ~best["static_supervised"]] = torch.nan
            source = np.array([r["source"] for r in rows])
            report["splits"][split] = {
                "records": len(rows),
                "geometries": len({r["geometry_hash"] for r in rows}),
                "model": metrics(pred, truth),
                "by_source": {
                    s: metrics(pred[source == s], truth[source == s])
                    for s in sorted(set(source))
                },
            }
            for row, y in zip(rows, pred.tolist(), strict=True):
                writer.writerow(
                    [
                        row["case_id"],
                        row["source"],
                        row["geometry_hash"],
                        split,
                        *row["targets"],
                        *[value if np.isfinite(value) else None for value in y],
                    ]
                )
    for key in ("cd", "cl"):
        for stat in ("mae", "rmse"):
            expected = history[e - 1]["validation"][key][stat]
            actual = report["splits"]["val"]["model"][key][stat]
            if expected is None and actual is None:
                continue
            np.testing.assert_allclose(
                actual,
                expected,
                atol=3e-6,
                rtol=5e-5,
            )
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Selected native checkpoint",
        e,
        "for",
        len(records),
        "train/validation records.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "resume", "bundle", "run", "output"):
        parser.add_argument(name, type=Path)
    collect(parser.parse_args())

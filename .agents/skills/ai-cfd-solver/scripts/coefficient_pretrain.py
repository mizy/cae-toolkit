"""Pretrain the latent CFD solver on untimed operating-point loads from 3D surfaces."""

import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from adaptive_geometry import GeometryGrid
from ai_cfd import positive, save_checkpoint
from batched_geometry import encode_batch, layout
from latent_solver import LatentSolver
from torch.nn.utils import clip_grad_norm_


def read_manifest(path, meshes):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    if data["target_names"] != ["cd", "cl"]:
        raise ValueError("Expected Cd and Cl in that order")
    if json.loads((meshes / "source.json").read_text())["manifest_sha256"] != digest:
        raise ValueError("Mesh cache and records have different manifests")
    records = data["cases"]
    if len({r["case_id"] for r in records}) != len(records):
        raise ValueError("Duplicate case ID")
    owners = {}
    for r in records:
        if r["split"] not in {"train", "val", "test"}:
            raise ValueError("Unknown split")
        if owners.setdefault(r["geometry_hash"], r["split"]) != r["split"]:
            raise ValueError("Geometry occurs in multiple splits")
    return records, digest


@lru_cache(maxsize=128)
def read_grid(path, modified_ns):
    # Cache only weight-independent CPU tensors. Replacing an archive invalidates it.
    with np.load(path, allow_pickle=False) as raw:
        grid = GeometryGrid.from_archive(raw)
    if grid is None:
        raise ValueError(f"Adaptive model requires native triangle grid in {path}")
    return grid


@lru_cache(maxsize=256)
def read_layout(path, modified_ns):
    grid = read_grid(path, modified_ns)
    return grid, layout(grid)


def load_surfaces(records, directory, model, domain_bounds=None):
    unique = {}
    geometry = []
    voxel_grids = []
    row_geometry, conditions, references = [], [], []
    for r in records:
        key = r["geometry_hash"]
        if key not in unique:
            with np.load(directory / (key + ".npz"), allow_pickle=False) as raw:
                xyz, normals, areas, bounds = (
                    torch.from_numpy(raw[k])
                    for k in ("xyz", "normals", "areas", "bounds")
                )
                length = float(raw["length_m"])
                body_length = (
                    float(raw["body_length_m"]) if "body_length_m" in raw else length
                )
                if model.geometry_encoder is not None:
                    if "voxel_coarse" not in raw:
                        raise ValueError(
                            f"Adaptive model requires native triangle grid for {key}"
                        )
                    voxel_grids.append(directory / (key + ".npz"))
            if not (
                length > 0
                and body_length > 0
                and areas.gt(0).all()
                and torch.allclose(
                    normals.norm(dim=-1), torch.ones(len(xyz)), atol=1e-4
                )
            ):
                raise ValueError(f"Invalid surface quadrature for {key}")
            if domain_bounds is not None:
                bounds = torch.as_tensor(domain_bounds, dtype=xyz.dtype).reshape(2, 3)
            ids, weights = model.stencil(xyz, bounds)
            samples = model.surface_grid(
                {
                    "boundary_xyz": xyz,
                    "normals": normals,
                    "tags": torch.zeros(len(xyz), dtype=torch.long),
                    "areas": areas,
                    "bounds": bounds,
                }
            )
            unique[key] = len(geometry), length, body_length
            geometry.append((samples, bounds, xyz, normals, areas, ids, weights))
        index, length, body_length = unique[key]
        row_geometry.append(index)
        c = r["conditions"]
        alpha, beta = np.deg2rad([c["alpha_deg"], c["beta_deg"]])
        drag = [
            np.cos(alpha) * np.cos(beta),
            np.sin(beta),
            np.sin(alpha) * np.cos(beta),
        ]
        lift = [-np.sin(alpha), 0.0, np.cos(alpha)]
        # Free-flight cases have no moving wall. Positive-area reference unavailable on 26 built-ins.
        wall_speed = c.get("ground_speed_over_velocity")
        if wall_speed is None and str(r["scene"]) != "2":
            raise ValueError(f"Missing wall condition: {r['case_id']}")
        conditions.append(
            [np.log(c["re_body"] * (length / body_length)), *drag, wall_speed or 0.0]
        )
        area = c.get("reference_area_m2")
        if area is not None and area <= 0:
            raise ValueError("Nonpositive reported reference area")
        references.append([area / length**2 if area is not None else 0.0, *drag, *lift])
    labels = torch.tensor(
        np.array([r.get("targets", [None, None]) for r in records], dtype="f4")
    )
    physical = torch.tensor(np.array(conditions), dtype=torch.float32)
    reference = torch.tensor(np.array(references), dtype=torch.float32)
    if (
        not torch.isfinite(physical).all()
        or not torch.isfinite(reference).all()
        or labels.isinf().any()
    ):
        raise ValueError("Invalid conditions, reference or coefficient label")
    return (
        [torch.stack(arrays) for arrays in zip(*geometry, strict=True)],
        torch.tensor(row_geometry),
        physical,
        reference,
        *((voxel_grids,) if voxel_grids else ()),
        labels,
    )


def predict_batch(model, pool, rows):
    arrays, row_geometry, conditions, references = pool[:4]
    indices = row_geometry[rows]
    device = model.grid.device
    samples, bounds, xyz, normals, areas, ids, weights = [
        array[indices].to(device) for array in arrays
    ]
    codes = None
    if model.geometry_encoder is not None:
        grids = pool[4]
        unique, inverse = indices.unique(return_inverse=True)
        paths = [(grids[i], grids[i].stat().st_mtime_ns) for i in unique.tolist()]
        source_grids = [read_grid(*p) for p in paths]
        ratios = {g.ratio for g in source_grids}
        if device.type != "cpu" and ratios in ({2}, {4}):
            sources, layouts = zip(*(read_layout(*p) for p in paths), strict=True)
            codes = encode_batch(model.geometry_encoder, sources, layouts, inverse)
        else:
            unique_codes = [model.geometry_encoder(g) for g in source_grids]
            codes = tuple(unique_codes[i] for i in inverse.tolist())
        # This catalogue has only body walls. Geometry comes from the source mesh;
        # changing force quadrature must not change the bound geometry representation.
        samples = torch.zeros_like(samples)
    field = model.bind_surface(
        samples,
        bounds,
        conditions[rows].to(device),
        xyz,
        normals,
        areas,
        references[rows].to(device),
        geometry_code=codes,
    )
    return field.coefficients(field.static_state(), (ids, weights))


class SurfaceDraws:
    """Replace both the geometry encoder inputs and load probes with one native mesh draw."""

    def __init__(self, records, directory, nominal, kind):
        meta = json.loads((directory / "source.json").read_text())
        self.offsets = meta["seed_offsets"][kind]
        keys = meta["geometry_keys"][kind]
        expected = {
            r["geometry_hash"]
            for r in records
            if (
                r["split"] == "train"
                if kind == "training"
                else r["split"] == "val" and r["source"] == meta["validation_source"]
            )
        }
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f"{kind} draw bank geometry does not match the catalogue")
        lookup = {
            r["geometry_hash"]: i
            for r, i in zip(records, nominal[1].tolist(), strict=True)
        }
        self.indices = torch.tensor([lookup[key] for key in keys])
        self.bank = np.load(directory / (kind + ".npy"), mmap_mode="c")
        points = nominal[0][2].shape[1]
        if (
            self.bank.shape != (len(self.offsets), len(keys), points, 6)
            or self.bank.dtype != np.float32
        ):
            raise ValueError("Surface draw bank shape or dtype mismatch")
        # The fixed validation pool and its area measures stay intact across epochs.
        arrays = [a if i in (1, 4) else a.clone() for i, a in enumerate(nominal[0])]
        self.pool = (arrays, *nominal[1:])

    @torch.no_grad()
    def select(self, model, draw):
        grid, bounds, xyz, normals, areas, ids, weights = self.pool[0]
        for start in range(0, len(self.indices), 32):
            selected = self.indices[start : start + 32]
            points = torch.from_numpy(self.bank[draw, start : start + 32])
            coords, directions = points.split(3, dim=-1)
            cell, fraction = model.stencil(coords, bounds[selected])
            tags = coords.new_zeros(*coords.shape[:-1], 6)
            tags[..., 0] = (
                1  # All surfaces in this catalogue are load-bearing body patches.
            )
            surface = model.scatter_stencil(
                cell, fraction, torch.cat((directions, tags), dim=-1), areas[selected]
            )
            for target, value in (
                (grid, surface),
                (xyz, coords),
                (normals, directions),
                (ids, cell),
                (weights, fraction),
            ):
                target.index_copy_(0, selected, value)
        return self.pool


def masked_loss(prediction, target, scale):
    mask = torch.isfinite(target)
    if not mask.any():
        raise ValueError("No measured coefficient in this batch")
    return (
        ((prediction[mask] - target[mask]) / scale.expand_as(target)[mask])
        .square()
        .mean()
    )


@torch.inference_mode()
def predictions(model, pool, ids, batch):
    return torch.cat(
        [predict_batch(model, pool, part).cpu() for part in ids.split(batch)]
    )


def metrics(pred, truth):
    result = {}
    for i, k in enumerate(("cd", "cl")):
        mask = torch.isfinite(truth[:, i]) & torch.isfinite(pred[:, i])
        error = pred[mask, i] - truth[mask, i]
        stat = {"count": len(error), "mae": None, "rmse": None}
        if len(error):
            stat.update(
                mae=error.abs().mean().item(), rmse=error.square().mean().sqrt().item()
            )
        result[k] = stat
    return result


def train(args):
    torch.manual_seed(args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "best.pt"
    restart = out / "resume.pt"
    initialize = getattr(args, "command", None) == "initialize-native"
    restartable = initialize or getattr(args, "resume", False)
    if (
        weights.exists() or (out / "history.jsonl").exists() or restart.exists()
    ) and not (restartable and restart.exists() and not initialize):
        raise FileExistsError("Use a fresh training output directory")
    records, digest = read_manifest(args.manifest, args.meshes)
    partitions = (
        ("train", "val")
        if args.validation_only or args.resample
        else ("train", "val", "test")
    )
    records = [r for r in records if r["split"] in partitions]
    cache_meta = json.loads((args.meshes / "source.json").read_text())
    adaptive = (
        "geometry_grid" in cache_meta
        if args.geometry == "auto"
        else args.geometry == "adaptive"
    )
    model = LatentSolver(
        width=args.width,
        side=args.side,
        layers=args.layers,
        heads=args.heads,
        rank=args.rank,
        adaptive_geometry=adaptive,
    )
    pool = load_surfaces(records, args.meshes, model, args.domain_bounds)
    draws = (
        SurfaceDraws(records, args.meshes, pool, "training") if args.resample else None
    )
    if draws and len(draws.offsets) < args.epochs:
        raise ValueError("One distinct training draw per epoch is required")
    labels = pool[-1]
    splits = {
        split: torch.tensor(
            [i for i, r in enumerate(records) if r["split"] == split], dtype=torch.long
        )
        for split in partitions
    }
    train_ids = splits["train"]
    train_ids = train_ids[labels[train_ids].isfinite().any(-1)]
    if not all(len(ids) for ids in (*splits.values(), train_ids)):
        raise ValueError(
            f"Expected nonempty partitions {partitions} and labelled training records"
        )
    scale = torch.stack(
        [
            v[v.isfinite()].std(unbiased=False)
            if v.isfinite().any()
            else v.new_tensor(1.0)
            for v in labels[train_ids].T
        ]
    ).clamp_min(1e-6)
    supervised = labels[train_ids].isfinite().any(0)
    validation_labels = labels[splits["val"]].clone()
    validation_labels[:, ~supervised] = torch.nan
    best = float("inf")
    history = out / "history.jsonl"
    order_hash = hashlib.sha256()
    initial_hash = hashlib.sha256(
        b"".join(t.numpy().tobytes() for t in model.state_dict().values())
    ).hexdigest()
    # The draw banks and interpolation stencils stay on the host. Only the
    # current batch and its gradients occupy the training device.
    device = torch.device(getattr(args, "device", "cpu"))
    host_stencils = model
    order_rng = None
    if adaptive or (draws and device.type != "cpu"):
        # Keep the V2/V3 sample order independent of the extra adaptive weights.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(args.seed)
            host_stencils = LatentSolver(**{**model.config, "adaptive_geometry": False})
            order_rng = torch.Generator().set_state(torch.get_rng_state())
    order_state = getattr(args, "order_state", None)
    if order_state is not None:
        order_rng = torch.Generator().set_state(
            torch.load(order_state, map_location="cpu", weights_only=True)
        )
    if initialize:
        # Export the exact row order along with epoch-zero weights, before any update.
        local_order = out / "order-state.pt"
        if order_state is None:
            torch.save(order_rng.get_state(), local_order)
        elif local_order.resolve() != order_state.resolve():
            local_order.write_bytes(order_state.read_bytes())
        order_state = local_order
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.02
    )
    device_scale = scale.to(device)
    microbatch = min(getattr(args, "microbatch", None) or args.batch, args.batch)
    history_rows = []
    best_checkpoint = None
    metadata = {
        "format": "ai-cfd-static-pretrain-v3"
        if adaptive
        else "ai-cfd-static-pretrain-v2",
        "domain_bounds": args.domain_bounds,
        "config": model.config,
        "seed": args.seed,
        "static_supervised": supervised,
        "train_target_scale": scale,
        "manifest_sha256": digest,
        "train_ids": [records[i]["case_id"] for i in train_ids.tolist()],
        "mesh_cache": cache_meta,
        "training_resampled": args.resample,
    }
    if restartable:
        job = {
            "config": model.config,
            "seed": args.seed,
            "order_state_sha256": hashlib.sha256(order_state.read_bytes()).hexdigest()
            if order_state is not None
            else None,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch": args.batch,
            "domain_bounds": args.domain_bounds,
            "partitions": partitions,
            "resample": args.resample,
            "manifest": digest,
            "cache": hashlib.sha256(
                (args.meshes / "source.json").read_bytes()
            ).hexdigest(),
        }
        if initialize:
            state = model.state_dict()
            save_checkpoint(
                restart,
                {
                    "job": job,
                    "state": state,
                    "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(),
                    "history": [],
                    "best_checkpoint": {
                        **metadata,
                        "epoch": 0,
                        "validation_standardized_mse": best,
                        "state": state,
                    },
                },
            )
            print(
                f"Initialized native training inputs at {restart} (zero optimizer steps)."
            )
            return
        if restart.exists():
            saved = torch.load(restart, map_location="cpu", weights_only=True)
            if saved["job"] != job:
                raise ValueError("Resume checkpoint belongs to a different experiment")
            model.restore_weights(saved["state"])
            optimizer.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["schedule"])
            history_rows = saved["history"]
            best_checkpoint = saved["best_checkpoint"]
            best = best_checkpoint["validation_standardized_mse"]
            save_checkpoint(weights, best_checkpoint)
            history.write_text("".join(json.dumps(row) + "\n" for row in history_rows))
            for _ in history_rows:
                prev = train_ids[torch.randperm(len(train_ids), generator=order_rng)]
                order_hash.update(prev.numpy().tobytes())
    for epoch in range(len(history_rows) + 1, args.epochs + 1):
        model.train()
        train_pool = draws.select(host_stencils, epoch - 1) if draws else pool
        total, count = 0.0, 0
        order = train_ids[torch.randperm(len(train_ids), generator=order_rng)]
        order_hash.update(order.numpy().tobytes())
        for ids in order.split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            observed = labels[ids].isfinite().sum().item()
            for part in ids.split(microbatch):
                n = labels[part].isfinite().sum().item()
                loss = masked_loss(
                    predict_batch(model, train_pool, part),
                    labels[part].to(device),
                    device_scale,
                )
                (loss if n == observed else loss * (n / observed)).backward()
                total += loss.item() * n
            clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            count += observed
        model.eval()
        val = predictions(model, pool, splits["val"], microbatch)
        score = masked_loss(val, validation_labels, scale).item()
        row = {
            "epoch": epoch,
            "train_standardized_mse": total / count,
            "validation_standardized_mse": score,
            "validation": metrics(val, validation_labels),
            "lr": optimizer.param_groups[0]["lr"],
            "train_records": len(order),
            "observed_labels": count,
            "sampling_offset": draws.offsets[epoch - 1] if draws else 0,
        }
        print(json.dumps(row, allow_nan=False), flush=True)
        improved = score < best
        if improved:
            best = score
            best_checkpoint = {
                **metadata,
                "state": {
                    k: v.detach().to("cpu", copy=True)
                    for k, v in model.state_dict().items()
                },
                "epoch": epoch,
                "validation_standardized_mse": score,
            }
        schedule.step()
        if restartable:
            history_rows.append(row)
            save_checkpoint(
                restart,
                {
                    "job": job,
                    "state": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "schedule": schedule.state_dict(),
                    "history": history_rows,
                    "best_checkpoint": best_checkpoint,
                },
            )
        if improved:
            save_checkpoint(weights, best_checkpoint)
        with history.open("a") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    model.restore_weights(ck["state"])
    report = {
        "selected_epoch": ck["epoch"],
        "epochs": args.epochs,
        "device": str(device),
        "seed": args.seed,
        "initial_state_sha256": initial_hash,
        "training_order_sha256": order_hash.hexdigest(),
        "selection": "minimum validation standardized MSE",
        "manifest_sha256": digest,
        "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "architecture": model.config,
        "geometry": "Adaptive source-triangle voxels with load quadrature"
        if adaptive
        else "STL/VTP surface triangle samples, no images",
        "training_resampled": args.resample,
        "supervised": [
            "static_" + s for s, ok in zip(("cd", "cl"), supervised, strict=True) if ok
        ],
        "optimizer": {
            "name": "AdamW",
            "lr": args.lr,
            "batch": args.batch,
            "schedule": "cosine",
        },
        "splits": {},
    }
    sources = np.array([r["source"] for r in records])
    train_sources = sources[train_ids.numpy()]
    means = {
        s: labels[train_ids[train_sources == s]].nanmean(0) for s in set(train_sources)
    }
    with (out / "predictions.csv").open("w", newline="") as f:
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
        for split, ids in splits.items():
            pred = predictions(model, pool, ids, microbatch).masked_fill(
                ~supervised, torch.nan
            )
            truth = labels[ids]
            source = sources[ids.numpy()]
            by_source = {}
            for s in sorted(set(source)):
                idx = source == s
                by_source[s] = metrics(pred[idx], truth[idx])
            global_mean = labels[train_ids].nanmean(0)
            baseline = torch.stack([means.get(s, global_mean) for s in source])
            result = {
                "records": len(ids),
                "geometries": len({records[i]["geometry_hash"] for i in ids.tolist()}),
                "model": metrics(pred, truth),
                "source_train_mean": metrics(baseline, truth),
                "by_source": by_source,
            }
            report["splits"][split] = result
            for i, t, y in zip(
                ids.tolist(), truth.tolist(), pred.tolist(), strict=True
            ):
                r = records[i]
                writer.writerow(
                    [
                        r["case_id"],
                        r["source"],
                        r["geometry_hash"],
                        split,
                        *[v if np.isfinite(v) else "" for v in t + y],
                    ]
                )
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "checkpoint": str(weights),
                "epoch": ck["epoch"],
                partitions[-1]: report["splits"][partitions[-1]]["model"],
            }
        ),
        flush=True,
    )


def main():
    """@entry Fit static coefficients and query one catalogue operating point."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train", aliases=["initialize-native"])
    fit.add_argument(
        "--geometry", choices=("auto", "adaptive", "sampled"), default="auto"
    )
    fit.add_argument("--output", type=Path, required=True)
    for key, value in (
        ("epochs", 30),
        ("batch", 32),
        ("width", 24),
        ("side", 4),
        ("layers", 2),
        ("heads", 4),
        ("rank", 4),
    ):
        fit.add_argument("--" + key, type=positive, default=value)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument(
        "--order-state",
        type=Path,
        help="Initial CPU generator state for replaying a reference record order",
    )
    fit.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    fit.add_argument(
        "--microbatch",
        type=positive,
        help="Limit concurrent records while preserving the optimizer batch and masked-label weighting",
    )
    fit.add_argument(
        "--resume",
        action="store_true",
        help="Save epoch state and resume a matching interrupted run",
    )
    fit.add_argument(
        "--validation-only",
        action="store_true",
        help="Keep test records out of the experiment",
    )
    fit.add_argument(
        "--resample",
        action="store_true",
        help="Use one new native surface draw per training epoch from prepare_surface_draws.py",
    )
    fit.add_argument("--lr", type=float, default=0.002)
    run = sub.add_parser("predict")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--case-id", required=True)
    fit.add_argument(
        "--domain-bounds",
        type=float,
        nargs=6,
        metavar=("XMIN", "YMIN", "ZMIN", "XMAX", "YMAX", "ZMAX"),
        help="Explicit domain bounds in body lengths for this training catalogue",
    )
    for cmd in (fit, run):
        cmd.add_argument("manifest", type=Path)
        cmd.add_argument("--meshes", type=Path, required=True)
        cmd.add_argument("--threads", type=positive, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.command in ("train", "initialize-native"):
        if not np.isfinite(args.lr) or args.lr <= 0:
            ap.error("Expected a finite positive learning rate")
        if args.command == "initialize-native":
            if args.geometry == "sampled":
                ap.error("Native training needs an adaptive mesh cache")
            args.geometry, args.resample, args.device = "adaptive", True, "cpu"
        train(args)
        return
    records, _ = read_manifest(args.manifest, args.meshes)
    selected = [r for r in records if r["case_id"] == args.case_id]
    if not selected:
        ap.error("Unknown case ID")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if ck["format"] not in (
        "ai-cfd-static-pretrain-v1",
        "ai-cfd-static-pretrain-v2",
        "ai-cfd-static-pretrain-v3",
    ):
        ap.error("Expected an operating-point coefficient checkpoint")
    model = LatentSolver(**ck["config"])
    model.restore_weights(ck["state"])
    model.eval()
    pool = load_surfaces(selected, args.meshes, model, ck.get("domain_bounds"))
    with torch.inference_mode():
        values = predict_batch(model, pool, torch.tensor([0]))[0]
    print(
        json.dumps(
            {
                "case_id": args.case_id,
                **{
                    k: v.item() if m else None
                    for k, v, m in zip(
                        ("cd", "cl"), values, ck["static_supervised"], strict=True
                    )
                },
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

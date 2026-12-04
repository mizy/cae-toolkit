"""@entry Train and query an independent high-dimensional latent CFD solver."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from case_data import CHANNELS, create_channel, read_case, write_npz
from latent_solver import LatentSolver, time_weights


def decode(frame, points, kind, batch, patches=None):
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected N x 3 query coordinates")
    if not len(points):
        return frame.z.new_empty((0, 4))
    if isinstance(patches, torch.Tensor):
        if patches.shape != (len(points),) or patches.dtype != torch.long:
            raise ValueError("Expected one integer patch index per wall query")
        names = frame.network.boundary.names
        result = frame.z.new_empty((len(points), 4))
        for index in patches.unique().tolist():
            if not 0 <= index < len(names):
                raise ValueError("Unknown wall query patch index")
            mask = patches == index
            result[mask] = decode(frame, points[mask], kind, batch, names[index])
        return result
    return torch.cat(
        [frame.network.query(frame.z, q, kind, patches) for q in points.split(batch)]
    )


def rollout(
    model, case, points, window, batch, *, wall_patches=None, audit_loads=False
):
    bound = model.bind(case)
    initial = (
        case["initial_uniform"]
        if "initial_uniform" in case
        else (case["initial_xyz"], case["initial_values"])
    )
    frame = bound.start(initial)
    frames = {name: [] for name in CHANNELS}
    if audit_loads:
        frames["integrated_coefficients"] = []
    times = case["times"]
    start, end = window
    if not 0 <= start <= end < len(times):
        raise ValueError("Window must use inclusive valid frame indices")
    if (
        wall_patches is None
        and "wall_patch_ids" in case
        and torch.equal(points["wall"], case["wall_xyz"])
    ):
        wall_patches = case["wall_patch_ids"]
    for index in range(len(times)):
        if index:
            frame = frame.step(
                times[index] - times[index - 1], case["controls"][index - 1]
            )
        for kind, xyz in points.items():
            frames[kind].append(
                decode(
                    frame, xyz, kind, batch, wall_patches if kind == "wall" else None
                )
            )
        frames["coefficients"].append(frame.network.coefficients(frame.z))
        if audit_loads:
            frames["integrated_coefficients"].append(
                frame.network.integrated_loads(frame.z, batch)
            )
    result = {}
    for key, values in frames.items():
        result[key] = torch.stack(values)
        result["mean_" + key] = targets_for_window(
            result[key][start : end + 1], times[start : end + 1]
        )
    return result


def targets_for_window(labels, times):
    weights = time_weights(times)
    return (labels * weights.reshape((-1,) + (1,) * (labels.ndim - 1))).sum(dim=0)


def constraint_loss(result, references, span_mean, span_fluctuation, invariant):
    """Optional soft priors for explicitly selected, compatible training cases."""
    penalty = 0.0
    if span_mean or span_fluctuation:
        truth = references.get("volume")
        if (
            truth is None
            or not torch.isfinite(truth[..., 2]).all()
            or not truth.shape[1]
        ):
            raise ValueError(
                "Spanwise constraints require finite w on uniformly sampled fluid points"
            )
        w = result["volume"][..., 2]
        target = truth[..., 2]
        penalty = span_mean * w.mean(dim=1).square().mean()
        fluctuation_error = (w - w.mean(dim=1, keepdim=True)) - (
            target - target.mean(dim=1, keepdim=True)
        )
        penalty = penalty + span_fluctuation * fluctuation_error.square().mean()
    if invariant:
        errors = []
        for name, index in (("volume", 3), ("wall", 0), ("coefficients", 1)):
            if name not in references:
                continue
            truth = references[name][..., index]
            # Require a complete, time-constant training reference at a point.
            valid = torch.isfinite(truth).all(dim=0)
            if not valid.any():
                continue
            if not torch.allclose(
                truth[:, valid],
                truth[:1, valid].expand_as(truth[:, valid]),
                atol=1e-6,
                rtol=1e-5,
            ):
                raise ValueError(
                    "Invariant penalty requires time-constant Cp/Cl labels"
                )
            field = result[name][..., index]
            errors.append((field[:, valid] - field[:1, valid]).square().mean())
            mean = result["mean_" + name][..., index]
            errors.append((mean[valid] - field[0, valid]).square().mean())
        if not errors:
            raise ValueError("Invariant penalty requires observed Cp or Cl")
        penalty = penalty + invariant * torch.stack(errors).mean()
    return penalty


def case_training_loss(
    model,
    case,
    sample_points,
    supervised=None,
    *,
    span_mean=0.0,
    span_fluctuation=0.0,
    invariant=0.0,
):
    points = {}
    labels = {}
    mean_labels = {}
    wall_patches = None
    for kind in ("volume", "wall"):
        xyz = case[kind + "_xyz"]
        eligible = torch.zeros(len(xyz), dtype=torch.bool)
        if kind in case:
            eligible |= torch.isfinite(case[kind]).any(dim=(0, 2))
        if "mean_" + kind in case:
            eligible |= torch.isfinite(case["mean_" + kind]).any(dim=1)
        choices = eligible.nonzero().flatten()
        ids = choices[torch.randperm(len(choices))[:sample_points]]
        points[kind] = xyz[ids]
        if kind == "wall" and "wall_patch_ids" in case:
            wall_patches = case["wall_patch_ids"][ids]
        if kind in case:
            labels[kind] = case[kind][:, ids]
        if "mean_" + kind in case:
            mean_labels[kind] = case["mean_" + kind][ids]
    if "coefficients" in case:
        labels["coefficients"] = case["coefficients"]
    if "mean_coefficients" in case:
        mean_labels["coefficients"] = case["mean_coefficients"]
    count = len(case["times"])
    # Vary the averaging window while retaining the full autonomous rollout.
    start = torch.randint(max(count - 1, 1), ()).item()
    end = torch.randint(min(start + 1, count - 1), count, ()).item()
    if mean_labels:
        start, end = case["mean_window"]
    result = rollout(
        model, case, points, (start, end), sample_points, wall_patches=wall_patches
    )
    losses = []
    for name, values in labels.items():
        if name not in mean_labels:
            mean_labels[name] = targets_for_window(
                values[start : end + 1], case["times"][start : end + 1]
            )
    references = {**labels, **{"mean_" + k: v for k, v in mean_labels.items()}}
    for key, reference in references.items():
        observed = torch.isfinite(reference)
        if observed.any():
            if supervised is not None:
                supervised[key] |= observed.reshape(-1, observed.shape[-1]).any(dim=0)
            losses.append((result[key][observed] - reference[observed]).square().mean())
    if not losses:
        raise ValueError("No observed labels in the sampled training case")
    return torch.stack(losses).mean() + constraint_loss(
        result, labels, span_mean, span_fluctuation, invariant
    )


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def train(args):
    torch.manual_seed(args.seed)
    cases = [read_case(path) for path in args.cases]
    validation_paths = args.validation or []
    if {p.resolve() for p in args.cases} & {p.resolve() for p in validation_paths}:
        raise ValueError("Training and validation paths overlap")
    validation = [read_case(path) for path in validation_paths]
    available = ["voxel_grid" in case for case in cases]
    adaptive = (
        all(available) if args.geometry == "auto" else args.geometry == "adaptive"
    )
    if args.geometry == "auto" and any(available) and not all(available):
        raise ValueError(
            "Mixed geometry inputs: supply source grids or select --geometry sampled"
        )
    if adaptive and not all("voxel_grid" in case for case in cases + validation):
        raise ValueError(
            "Adaptive training and validation require prepared triangle grids"
        )
    config = {
        k: getattr(args, k)
        for k in ("side", "width", "layers", "heads", "rank")
        if getattr(args, k) is not None
    }
    if args.init_checkpoint:
        initial = torch.load(
            args.init_checkpoint, weights_only=True, map_location="cpu"
        )
        if initial["format"] not in (
            "ai-cfd-static-pretrain-v1",
            "ai-cfd-static-pretrain-v2",
            "ai-cfd-static-pretrain-v3",
        ):
            raise ValueError("Expected a static coefficient pretraining checkpoint")
        if any(initial["config"][k] != v for k, v in config.items() if k != "side"):
            raise ValueError("Explicit architecture differs from pretrained checkpoint")
        config = {**initial["config"], **config}
        if initial["config"].get("adaptive_geometry") and not adaptive:
            raise ValueError("Adaptive transfer requires prepared triangle grids")
    config["invariant_readout"] = args.invariant_readout
    config["adaptive_geometry"] = adaptive
    model = LatentSolver(**config)
    if args.init_checkpoint:
        model.restore_weights(
            initial["state"],
            resize_grid=config["side"] != initial["config"]["side"],
            initialize_geometry=adaptive
            and not initial["config"].get("adaptive_geometry", False),
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = None
    if args.schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )

    def log_evaluation(epoch):
        model.eval()
        with torch.inference_mode():
            record = {
                "epoch": epoch,
                "evaluation": {
                    "train": {
                        str(p): trajectory_metrics(model, c)
                        for p, c in zip(args.cases, cases, strict=True)
                    },
                    "heldout": {
                        str(p): trajectory_metrics(model, c)
                        for p, c in zip(validation_paths, validation, strict=True)
                    },
                },
            }
        model.train()
        print(json.dumps(record, allow_nan=False), flush=True)

    if validation:
        log_evaluation(0)
    supervised = {
        prefix + k: torch.zeros(size, dtype=torch.bool)
        for k, size in CHANNELS.items()
        for prefix in ("", "mean_")
    }
    for epoch in range(1, args.epochs + 1):
        errors = []
        for index in torch.randperm(len(cases)).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss = case_training_loss(
                model,
                cases[index],
                args.samples,
                supervised,
                span_mean=args.span_mean_weight,
                span_fluctuation=args.span_fluctuation_weight,
                invariant=args.invariant_weight,
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            errors.append(loss.item())
        lr_used = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()
        if validation and (epoch % args.eval_every == 0 or epoch == args.epochs):
            log_evaluation(epoch)
        if epoch in (1, args.epochs) or epoch % 25 == 0:
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "training_loss": float(np.mean(errors)),
                        "lr_used": lr_used,
                    }
                ),
                flush=True,
            )
    save_checkpoint(
        args.checkpoint,
        {
            "format": "ai-cfd-model-v3" if adaptive else "ai-cfd-model-v2",
            "config": model.config,
            "state": model.state_dict(),
            "supervised": supervised,
            "seed": args.seed,
            "epochs": args.epochs,
            "training_options": {
                "schedule": args.schedule,
                "lr": args.lr,
                "samples": args.samples,
                "span_mean_weight": args.span_mean_weight,
                "span_fluctuation_weight": args.span_fluctuation_weight,
                "invariant_weight": args.invariant_weight,
            },
            "cases": [str(p) for p in args.cases],
            "init_checkpoint": str(args.init_checkpoint)
            if args.init_checkpoint
            else None,
        },
    )


def channel_rmse(prediction, target):
    delta = (prediction - target).reshape(-1, target.shape[-1])
    scores = []
    for values in delta.unbind(dim=-1):
        measured = values[torch.isfinite(values)]
        scores.append(float(measured.square().mean().sqrt()) if len(measured) else None)
    return scores


def trajectory_metrics(model, case):
    """Score all fixed labeled coordinates and all future frames without touching the training RNG."""
    points = {
        k: case[k + "_xyz"] if k in case else case[k + "_xyz"][:0]
        for k in ("volume", "wall")
    }
    times = case["times"]
    result = rollout(
        model, case, points, (min(1, len(times) - 1), len(times) - 1), 4096
    )
    metrics = {}
    for name in CHANNELS:
        if name not in case or len(times) < 2:
            continue
        truth, pred = case[name], result[name]
        metrics[name] = {
            "rmse": channel_rmse(pred[1:], truth[1:]),
            "hold_initial": channel_rmse(truth[:1], truth[1:]),
            "frame0_rmse": channel_rmse(pred[:1], truth[:1]),
            "change_rmse": channel_rmse(pred[1:] - pred[:1], truth[1:] - truth[:1]),
        }
        if (
            name == "volume"
            and torch.isfinite(truth[1:, :, 2]).all()
            and truth.shape[1]
        ):
            w_true, w_pred = truth[1:, :, 2], pred[1:, :, 2]
            metrics["spanwise"] = {
                "mean_bias_rms": float(
                    (w_pred.mean(1) - w_true.mean(1)).square().mean().sqrt()
                ),
                "centered_error_rms": float(
                    ((w_pred - w_true) - (w_pred - w_true).mean(1, keepdim=True))
                    .square()
                    .mean()
                    .sqrt()
                ),
                "truth_rms": float(w_true.square().mean().sqrt()),
                "prediction_rms": float(w_pred.square().mean().sqrt()),
            }
    return metrics


def predict(args):
    model = LatentSolver.from_checkpoint(args.checkpoint)
    case = read_case(args.case)
    points = {kind: case[kind + "_xyz"] for kind in ("volume", "wall")}
    wall_patches = args.wall_patch
    if args.queries:
        with np.load(args.queries, allow_pickle=False) as queries:
            if "wall_patch_ids" in queries and wall_patches is None:
                wall_patches = torch.as_tensor(queries["wall_patch_ids"])
                if wall_patches.dtype not in (
                    torch.int16,
                    torch.int32,
                    torch.int64,
                    torch.uint8,
                ):
                    raise ValueError("Expected integer wall_patch_ids")
                wall_patches = wall_patches.long()
            points = {
                kind: torch.as_tensor(queries[kind + "_xyz"], dtype=torch.float32)
                for kind in points
            }
    same_wall_points = torch.equal(points["wall"], case["wall_xyz"])
    if wall_patches is None and same_wall_points:
        wall_patches = case.get("wall_patch_ids")
    patch_info = {}
    same_wall_reference = wall_patches is None
    if isinstance(wall_patches, str):
        patch_info["wall_patch"] = wall_patches
        if "wall_patch_ids" in case and wall_patches in case["patch_names"]:
            index = case["patch_names"].index(wall_patches)
            same_wall_reference = bool((case["wall_patch_ids"] == index).all())
    elif wall_patches is not None:
        if "patch_names" not in case:
            raise ValueError(
                "Wall query patch indices require a case with named patches"
            )
        patch_info.update(wall_patch_ids=wall_patches, patch_names=case["patch_names"])
        same_wall_reference = "wall_patch_ids" in case and torch.equal(
            wall_patches, case["wall_patch_ids"]
        )
    start, end = args.window or (0, len(case["times"]) - 1)
    with torch.inference_mode():
        result = rollout(
            model,
            case,
            points,
            (start, end),
            args.batch,
            wall_patches=wall_patches,
            audit_loads=args.audit_loads,
        )
        masks = dict(model.supervised)
        for prefix in ("", "mean_"):
            if args.audit_loads:
                masks[prefix + "integrated_coefficients"] = (
                    masks[prefix + "wall"].all().expand(2)
                )
        for name, values in result.items():
            values[..., ~masks[name]] = float("nan")
    write_npz(
        args.output,
        schema="ai-cfd-prediction-v2",
        averaging="trapezoidal_decoded_outputs",
        times=case["times"],
        window=[start, end],
        volume_xyz=points["volume"],
        wall_xyz=points["wall"],
        **patch_info,
        **result,
    )
    # Reference errors apply only to labels on the exact same query locations.
    errors = {}
    future = {}
    for key in CHANNELS:
        if key == "wall" and not same_wall_reference:
            continue
        if key in points and not torch.equal(points[key], case[key + "_xyz"]):
            continue
        references = {}
        if key in case:
            truth = case[key]
            references[key] = truth
            if len(truth) > 1:
                future[key] = {
                    "rmse": channel_rmse(result[key][1:], truth[1:]),
                    "hold_initial_truth_rmse": channel_rmse(truth[:1], truth[1:]),
                }
            references["mean_" + key] = targets_for_window(
                truth[start : end + 1], case["times"][start : end + 1]
            )
        if case.get("mean_window") == (start, end) and "mean_" + key in case:
            references["mean_" + key] = case["mean_" + key]
        for name, reference in references.items():
            finite = torch.isfinite(reference) & torch.isfinite(result[name])
            if finite.any():
                errors[name] = float(
                    (result[name][finite] - reference[finite]).square().mean().sqrt()
                )
    audit = {}
    if args.audit_loads:
        for prefix in ("", "mean_"):
            integrated = result[prefix + "integrated_coefficients"]
            audit[prefix + "integral_vs_direct_rmse"] = channel_rmse(
                integrated, result[prefix + "coefficients"]
            )
            if (
                prefix
                and case.get("mean_window") == (start, end)
                and "mean_coefficients" in case
            ):
                audit["mean_integral_vs_cfd_rmse"] = channel_rmse(
                    integrated, case["mean_coefficients"]
                )
            elif "coefficients" in case:
                truth = case["coefficients"]
                if prefix:
                    truth = targets_for_window(
                        truth[start : end + 1], case["times"][start : end + 1]
                    )
                audit[prefix + "integral_vs_cfd_rmse"] = channel_rmse(integrated, truth)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "load_audit": audit,
                "frames": len(case["times"]),
                "window": [start, end],
                "nondimensional_rmse": errors,
                "future_frame_components": future,
            }
        )
    )


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def main():
    """@entry CLI for case generation, training and autonomous inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser(
        "channel", help="Generate an analytical transient channel sequence"
    )
    demo.add_argument("output", type=Path)
    demo.add_argument("--height", type=float, default=1.0)
    demo.add_argument("--amplitude", type=float, default=0.45)
    demo.add_argument("--re", type=float, default=24.0)
    fit = sub.add_parser("train")
    fit.add_argument(
        "--geometry", choices=("auto", "adaptive", "sampled"), default="auto"
    )
    fit.add_argument("cases", type=Path, nargs="+")
    fit.add_argument("--checkpoint", type=Path, required=True)
    fit.add_argument(
        "--init-checkpoint",
        type=Path,
        help="Initialize from operating-point coefficient pretraining",
    )
    for name, default in (
        ("epochs", 20),
        ("samples", 128),
        ("side", None),
        ("width", None),
        ("layers", None),
        ("heads", None),
        ("rank", None),
        ("threads", 1),
    ):
        fit.add_argument("--" + name, type=positive, default=default)
    fit.add_argument(
        "--validation",
        type=Path,
        nargs="+",
        help="Held-out cases scored on fixed future snapshots",
    )
    fit.add_argument("--eval-every", type=positive, default=20)
    fit.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    fit.add_argument(
        "--span-mean-weight",
        type=float,
        default=0.0,
        help="Soft near-zero spatial mean for w",
    )
    fit.add_argument(
        "--span-fluctuation-weight",
        type=float,
        default=0.0,
        help="Match centered spatial variations in w",
    )
    fit.add_argument(
        "--invariant-weight",
        type=float,
        default=0.0,
        help="Temporal Cp/Cl consistency on compatible cases",
    )
    fit.add_argument(
        "--invariant-readout",
        action="store_true",
        help="Use initial latent state for Cp/Cl on cases declared invariant",
    )
    fit.add_argument("--lr", type=float, default=0.002)
    fit.add_argument("--seed", type=int, default=42)
    run = sub.add_parser("predict")
    run.add_argument("checkpoint", type=Path)
    run.add_argument("case", type=Path)
    run.add_argument("--queries", type=Path, help="NPZ with volume_xyz and wall_xyz")
    run.add_argument("--wall-patch", help="Named patch for all supplied wall probes")
    run.add_argument(
        "--audit-loads",
        action="store_true",
        help="Integrate decoded pressure and shear on the declared load surface",
    )
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--window", type=int, nargs=2, metavar=("FIRST", "LAST"))
    run.add_argument("--batch", type=positive, default=4096)
    run.add_argument("--threads", type=positive, default=1)
    from mac.steady import configure_cli
    configure_cli(sub)
    receive=sub.add_parser("add-mac-feedback",help="Register an accepted steady field with a persistent geometry split")
    receive.add_argument("data",type=Path)
    receive.add_argument("sample",type=Path)
    receive.add_argument("--split",choices=("train","validation","test"),required=True)
    args = parser.parse_args()
    if args.command=="add-mac-feedback":
        from mac.intake import register
        register(args)
        return
    if args.command in ("fit-mac-steady", "export-mac-steady"):
        from mac.steady import run_command
        run_command(args)
        return
    if args.command == "channel":
        create_channel(args.output, args.height, args.amplitude, args.re)
        return
    torch.set_num_threads(args.threads)
    if args.command == "train":
        if not np.isfinite(args.lr) or args.lr <= 0:
            parser.error("Learning rate must be positive and finite")
        weights = [
            args.span_mean_weight,
            args.span_fluctuation_weight,
            args.invariant_weight,
        ]
        if not np.isfinite(weights).all() or min(weights) < 0:
            parser.error("Constraint weights must be finite and nonnegative")
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()

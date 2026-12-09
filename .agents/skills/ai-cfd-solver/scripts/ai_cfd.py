"""@entry Train and query an independent high-dimensional latent CFD solver."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from case_data import CHANNELS, create_channel, near_wake, read_case, write_npz
from latent_solver import FieldFrame, LatentSolver, time_weights
from torch.utils.checkpoint import checkpoint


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
    model,
    case,
    points,
    window,
    batch,
    *,
    wall_patches=None,
    audit_loads=False,
    checkpoint_steps=False,
    detach_every=None,
    field_decoder=None,
    decoder_seed=42,
):
    bound = model.bind(case)
    initial = (
        case["initial_uniform"]
        if "initial_uniform" in case
        else (case["initial_xyz"], case["initial_values"])
    )
    frame = bound.start(initial)
    physical_chunks = []
    if field_decoder is not None and len(points["volume"]):
        from field_diffusion import BoundFieldDiffusion, seeded_noise_modes

        modes = seeded_noise_modes(decoder_seed).to(frame.z)
        physical_chunks = [
            BoundFieldDiffusion(model, bound, coords, field_decoder)
            for coords in points["volume"].split(batch)
        ]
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
            # Keep the autonomous state while bounding the graph for each group of steps.
            if detach_every and index > 1 and (index - 1) % detach_every == 0:
                frame = FieldFrame(frame.network, frame.z.detach())
            dt = times[index] - times[index - 1]
            controls = case["controls"][index - 1]
            if checkpoint_steps:
                network = frame.network
                controls = torch.as_tensor(
                    controls, device=frame.z.device, dtype=frame.z.dtype
                )
                state = checkpoint(
                    network.step,
                    frame.z,
                    controls,
                    dt,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
                frame = FieldFrame(network, state)
            else:
                frame = frame.step(dt, controls)
        for kind, xyz in points.items():
            if kind == "volume" and physical_chunks:
                frames[kind].append(torch.cat([chunk.decode_state(frame.z, modes) for chunk in physical_chunks]))
                continue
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


def constraint_loss(
    result,
    references,
    span_mean,
    span_fluctuation,
    invariant,
    pressure_shape=0.0,
    pressure_time_weight=0.0,
):
    """Optional soft priors for explicitly selected, compatible training cases."""
    penalty = 0.0
    if pressure_shape or pressure_time_weight:
        predicted = result.get("volume")
        truth = references.get("volume")
        if (
            predicted is None
            or truth is None
            or not torch.isfinite(truth[..., 3]).all()
            or truth.shape[1] < 2
        ):
            raise ValueError(
                "Pressure constraints require finite Cp on at least two sampled fluid points"
            )
        if pressure_shape:
            predicted_centered = predicted[..., 3] - predicted[..., 3].mean(dim=1, keepdim=True)
            truth_centered = truth[..., 3] - truth[..., 3].mean(dim=1, keepdim=True)
            penalty = penalty + pressure_shape * (
                predicted_centered - truth_centered
            ).square().mean()
        if pressure_time_weight:
            if len(truth) < 2:
                raise ValueError("Pressure time constraint requires at least two frames")
            predicted_change = predicted[..., 3].diff(dim=0)
            truth_change = truth[..., 3].diff(dim=0)
            penalty = penalty + pressure_time_weight * (
                predicted_change - truth_change
            ).square().mean()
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
    pressure_shape=0.0,
    pressure_time_weight=0.0,
    checkpoint_steps=False,
    volume_velocity_weight=1.0,
    volume_time_weight=0.0,
    wake_velocity_weight=1.0,
    detach_every=None,
):
    points = {}
    labels = {}
    mean_labels = {}
    wall_patches = None
    for kind in ("volume", "wall"):
        xyz = case[kind + "_xyz"]
        eligible = torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
        if kind in case:
            eligible |= torch.isfinite(case[kind]).any(dim=(0, 2))
        if "mean_" + kind in case:
            eligible |= torch.isfinite(case["mean_" + kind]).any(dim=1)
        choices = eligible.nonzero().flatten()
        ids = choices[
            torch.randperm(len(choices), device=choices.device)[:sample_points]
        ]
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
        model,
        case,
        points,
        (start, end),
        sample_points,
        wall_patches=wall_patches,
        checkpoint_steps=checkpoint_steps,
        detach_every=detach_every,
    )
    volume_weights = None
    if ("volume" in labels or "volume" in mean_labels) and (
        volume_velocity_weight != 1 or wake_velocity_weight != 1
    ):
        xyz = points["volume"]
        velocity_weights = xyz.new_full((len(xyz), 1), volume_velocity_weight)
        if wake_velocity_weight != 1:
            velocity_weights[near_wake(case, xyz)] *= wake_velocity_weight
        volume_weights = torch.cat((velocity_weights.expand(-1, 3), torch.ones_like(velocity_weights)), dim=-1)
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
            error = result[key][observed] - reference[observed]
            if key in ("volume", "mean_volume") and volume_weights is not None:
                weights = volume_weights.expand_as(reference)[observed]
                losses.append((error.square() * weights).sum() / weights.sum())
            else:
                losses.append(error.square().mean())
    if not losses:
        raise ValueError("No observed labels in the sampled training case")
    loss = torch.stack(losses).mean() + constraint_loss(
        result,
        labels,
        span_mean,
        span_fluctuation,
        invariant,
        pressure_shape,
        pressure_time_weight,
    )
    if volume_time_weight and "volume" in labels:
        measured_change = labels["volume"].diff(dim=0)
        valid = torch.isfinite(measured_change)
        if valid.any():
            predicted_change = result["volume"].diff(dim=0)
            loss = loss + volume_time_weight * (
                predicted_change[valid] - measured_change[valid]
            ).square().mean()
    return loss


def move_case(case, device):
    """GeometryEncoder handles the grid; relocate the trajectory tensors here."""
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in case.items()
    }


def save_checkpoint(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def training_prefix(case, steps):
    """Retain the original start and a prefix of its future supervision."""
    if steps is None or steps >= len(case["times"]) - 1:
        return case
    if any("mean_" + key in case for key in CHANNELS):
        raise ValueError("Rollout curriculum needs instantaneous labels without fixed averages")
    prefix = {**case, "times": case["times"][: steps + 1], "controls": case["controls"][:steps]}
    for key in CHANNELS:
        if key in case:
            prefix[key] = case[key][: steps + 1]
    return prefix


def train(args):
    torch.manual_seed(args.seed)
    checkpoint_steps = getattr(args, "checkpoint_steps", False)
    volume_velocity_weight = getattr(args, "volume_velocity_weight", 1.0)
    volume_time_weight = getattr(args, "volume_time_weight", 0.0)
    wake_velocity_weight = getattr(args, "wake_velocity_weight", 1.0)
    pressure_shape_weight = getattr(args, "pressure_shape_weight", 0.0)
    pressure_time_weight = getattr(args, "pressure_time_weight", 0.0)
    detach_every = getattr(args, "detach_every", None)
    curriculum = getattr(args, "rollout_curriculum", None)
    if (
        not np.isfinite([
            volume_velocity_weight,
            volume_time_weight,
            wake_velocity_weight,
            pressure_shape_weight,
            pressure_time_weight,
        ]).all()
        or volume_velocity_weight <= 0
        or volume_time_weight < 0
        or wake_velocity_weight <= 0
        or pressure_shape_weight < 0
        or pressure_time_weight < 0
    ):
        raise ValueError("Expected positive velocity weights and nonnegative auxiliary weights")
    if curriculum and curriculum[0] > curriculum[1]:
        raise ValueError("The initial rollout length must not exceed the final length")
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
            "ai-cfd-model-v1",
            "ai-cfd-model-v2",
            "ai-cfd-model-v3",
        ):
            raise ValueError("Expected a trajectory or coefficient pretraining checkpoint")
        if any(initial["config"][k] != v for k, v in config.items() if k != "side"):
            raise ValueError("Explicit architecture differs from pretrained checkpoint")
        config = {**initial["config"], **config}
        if initial["config"].get("adaptive_geometry") and not adaptive:
            raise ValueError("Adaptive transfer requires prepared triangle grids")
    config["invariant_readout"] = args.invariant_readout
    config["adaptive_geometry"] = adaptive
    if getattr(args, "latent_rms_limit", None) is not None:
        config["latent_rms_limit"] = args.latent_rms_limit
    model = LatentSolver(**config)
    if args.init_checkpoint:
        model.restore_weights(
            initial["state"],
            resize_grid=config["side"] != initial["config"]["side"],
            initialize_geometry=adaptive
            and not initial["config"].get("adaptive_geometry", False),
        )
    requested_device = getattr(args, "device", "cpu")
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested_device == "auto"
        else torch.device(requested_device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    model = model.to(device)
    cases = [move_case(c, device) for c in cases]
    validation = [move_case(c, device) for c in validation]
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
        prefix + k: torch.zeros(size, dtype=torch.bool, device=device)
        for k, size in CHANNELS.items()
        for prefix in ("", "mean_")
    }

    def save_epoch(epoch, path):
        save_checkpoint(
            path,
            {
                "format": "ai-cfd-model-v3" if adaptive else "ai-cfd-model-v2",
                "config": model.config,
                "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "supervised": {k: v.cpu() for k, v in supervised.items()},
                "seed": args.seed,
                "epochs": epoch,
                "training_options": {
                    "schedule": args.schedule,
                    "lr": args.lr,
                    "samples": args.samples,
                    "device": str(device),
                    "span_mean_weight": args.span_mean_weight,
                    "span_fluctuation_weight": args.span_fluctuation_weight,
                    "invariant_weight": args.invariant_weight,
                    "checkpoint_steps": checkpoint_steps,
                    "volume_velocity_weight": volume_velocity_weight,
                    "volume_time_weight": volume_time_weight,
                    "wake_velocity_weight": wake_velocity_weight,
                    "pressure_shape_weight": pressure_shape_weight,
                    "pressure_time_weight": pressure_time_weight,
                    "detach_every": detach_every,
                    "rollout_curriculum": curriculum,
                },
                "cases": [str(p) for p in args.cases],
                "init_checkpoint": str(args.init_checkpoint)
                if args.init_checkpoint
                else None,
            },
        )

    save_every = getattr(args, "save_every", None)
    for epoch in range(1, args.epochs + 1):
        errors = []
        steps = None
        if curriculum:
            ramp = max(1, args.epochs // 2 - 1)
            progress = min(1, (epoch - 1) / ramp) if args.epochs > 1 else 1
            steps = curriculum[0] + round((curriculum[1] - curriculum[0]) * progress)
        for index in torch.randperm(len(cases)).tolist():
            optimizer.zero_grad(set_to_none=True)
            loss = case_training_loss(
                model,
                training_prefix(cases[index], steps),
                args.samples,
                supervised,
                span_mean=args.span_mean_weight,
                span_fluctuation=args.span_fluctuation_weight,
                invariant=args.invariant_weight,
                checkpoint_steps=checkpoint_steps,
                volume_velocity_weight=volume_velocity_weight,
                volume_time_weight=volume_time_weight,
                wake_velocity_weight=wake_velocity_weight,
                pressure_shape=pressure_shape_weight,
                pressure_time_weight=pressure_time_weight,
                detach_every=detach_every,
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
        if save_every and epoch % save_every == 0 and epoch < args.epochs:
            save_epoch(
                epoch, args.checkpoint.with_stem(f"{args.checkpoint.stem}-{epoch}")
            )
        if curriculum or epoch in (1, args.epochs) or epoch % 25 == 0:
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "training_loss": float(np.mean(errors)),
                        "lr_used": lr_used,
                        "rollout_steps": steps,
                    }
                ),
                flush=True,
            )
    save_epoch(args.epochs, args.checkpoint)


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
    from trajectory_webgpu.export import file_digest

    model = LatentSolver.from_checkpoint(args.checkpoint)
    case = read_case(args.case)
    # Only the released C checkpoint has a matching production field decoder.
    scripts = Path(__file__).resolve().parent
    release = json.loads((scripts / "trajectory_webgpu/current.json").read_text())["transient"]
    base_digest = file_digest(args.checkpoint)
    decoder_path = args.field_decoder
    release_decoder = decoder_path is None and base_digest == release["checkpoint_sha256"]
    if release_decoder:
        output = scripts.parents[3] / "outputs/ai-cfd-solver"
        decoder_path = output / release["physicalDecoder"] / "field-decoder.pt"
    decoder = None
    readout_info = {
        "volume_decoder": "observed_flow_coordinate" if model.observed_flow is not None else "coordinate"
    }
    if decoder_path is not None:
        from field_diffusion import ConditionalFieldDiffusion

        digest = file_digest(decoder_path)
        if release_decoder and digest != release["decoder_weights_sha256"]:
            raise ValueError("Unexpected release field decoder checkpoint")
        decoder = ConditionalFieldDiffusion.from_checkpoint(decoder_path)
        if decoder.base_sha256 != base_digest:
            raise ValueError("Physical decoder was trained for another trajectory checkpoint")
        readout_info = {
            "volume_decoder": "single_frame_physical_diffusion",
            "decoder_seed": args.decoder_seed,
            "decoder_weights_sha256": digest,
        }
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
            field_decoder=decoder,
            decoder_seed=args.decoder_seed,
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
        **readout_info,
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
        help="Initialize from a trajectory or operating-point coefficient checkpoint",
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
    fit.add_argument(
        "--save-every",
        type=positive,
        help="Save intermediate weights for offline evaluation",
    )
    fit.add_argument(
        "--checkpoint-steps",
        action="store_true",
        help="Recompute each physical step during backward to reduce activation memory",
    )
    fit.add_argument("--schedule", choices=("constant", "cosine"), default="constant")
    fit.add_argument(
        "--volume-velocity-weight", type=float, default=1.0,
        help="Relative weight of volume velocity samples in the field loss",
    )
    fit.add_argument(
        "--volume-time-weight", type=float, default=0.0,
        help="Weight for errors in volume changes between consecutive frames",
    )
    fit.add_argument(
        "--wake-velocity-weight", type=float, default=1.0,
        help="Additional weight for velocity errors within two body lengths behind the obstacle",
    )
    fit.add_argument(
        "--pressure-shape-weight", type=float, default=0.0,
        help="Weight for centered instantaneous Cp errors over sampled fluid points",
    )
    fit.add_argument(
        "--pressure-time-weight", type=float, default=0.0,
        help="Weight for errors in Cp changes between consecutive frames",
    )
    fit.add_argument(
        "--rollout-curriculum", type=positive, nargs=2, metavar=("FIRST", "LAST"),
        help="Extend the training prefix to LAST steps over the first half of the run",
    )
    fit.add_argument(
        "--detach-every", type=positive,
        help="Cut recurrent gradients every N steps while feeding back the predicted state",
    )
    fit.add_argument(
        "--latent-rms-limit", type=float,
        help="Cap the next latent state's RMS at a limit calibrated on training trajectories",
    )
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
    fit.add_argument("--device", choices=("cpu", "cuda", "mps", "auto"), default="cpu")
    run = sub.add_parser("predict")
    run.add_argument("checkpoint", type=Path)
    run.add_argument("case", type=Path)
    run.add_argument("--field-decoder", type=Path, help="Single-frame physical decoder for this exact checkpoint")
    run.add_argument("--decoder-seed", type=int, default=42, help="Seed of the spatial noise shared by queries and frames")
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

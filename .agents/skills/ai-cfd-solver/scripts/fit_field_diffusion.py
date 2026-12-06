"""Train the single-frame physical decoder on free rollouts of a frozen model."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from ai_cfd import move_case
from case_data import near_wake, read_case
from field_diffusion import (
    FORMAT,
    SAMPLER,
    BoundFieldDiffusion,
    ConditionalFieldDiffusion,
)
from latent_solver import LatentSolver
from trajectory_webgpu.export import file_digest


@dataclass(frozen=True)
class TrainingFields:
    condition: torch.Tensor
    anchor: torch.Tensor
    target: torch.Tensor
    basis: torch.Tensor
    weight: torch.Tensor
    fit_points: torch.Tensor
    check_points: torch.Tensor


@torch.no_grad()
def collect(model, denoiser, paths, device, seed):
    """Cache same-frame conditions from the model's uncorrected free rollouts."""
    cached = []
    split = torch.Generator().manual_seed(seed)
    for path in paths:
        case = move_case(read_case(path), device)
        xyz = case["volume_xyz"]
        if (
            len(xyz) < 8
            or len(case["times"]) < 2
            or "volume" not in case
            or not torch.isfinite(case["volume"]).all()
        ):
            raise ValueError(
                f"{path}: require complete instantaneous four-channel fields"
            )
        bound = model.bind(case)
        decoder = BoundFieldDiffusion(model, bound, xyz, denoiser)
        initial = case.get("initial_uniform")
        if initial is None:
            initial = (case["initial_xyz"], case["initial_values"])
        frame = bound.start(initial)
        states = [frame.z]
        for dt, controls in zip(case["times"].diff(), case["controls"], strict=True):
            frame = frame.step(dt, controls)
            states.append(frame.z)
        local = decoder.decoder.dense @ torch.stack(states)
        condition, anchor = decoder.conditions(local)
        if not (torch.isfinite(anchor).all() and torch.isfinite(condition).all()):
            raise ValueError(f"{path}: nonfinite frozen rollout readout")
        points = torch.randperm(len(xyz), generator=split).to(device)
        check_count = len(points) // 8
        fit_points, check_points = points[check_count:], points[:check_count]
        cached.append(
            (
                condition.half(),
                anchor,
                case["volume"],
                decoder.noise_basis,
                1.0 + 3.0 * near_wake(case, xyz),
                fit_points,
                check_points,
            )
        )
        print(
            json.dumps(
                {
                    "prepared": str(path),
                    "frames": len(states),
                    "fit_points": len(fit_points),
                    "check_points": len(check_points),
                }
            ),
            flush=True,
        )
    shapes = {(len(condition), condition.shape[1]) for condition, *_ in cached}
    if len(shapes) != 1:
        raise ValueError(
            "Training trajectories must use matching frame and probe counts"
        )
    return TrainingFields(*(torch.stack(parts) for parts in zip(*cached, strict=True)))


@torch.no_grad()
def check(denoiser, data):
    """Score the published paired sampler on disjoint fit-trajectory probes."""
    device = data.target.device
    rng = torch.Generator(device=device).manual_seed(781)
    frames = torch.cat(
        (
            torch.arange(min(3, data.target.shape[1]), device=device),
            torch.linspace(
                min(3, data.target.shape[1] - 1),
                data.target.shape[1] - 1,
                min(data.target.shape[1], 15),
                device=device,
            )
            .round()
            .long(),
        )
    ).unique()
    baseline, sampled = [], []
    for case, points in enumerate(data.check_points):
        index = (case, frames[:, None], points[None, :])
        condition = data.condition[index].float()
        target, anchor = data.target[index], data.anchor[index]
        weight = data.weight[case, points][None, :, None]
        baseline.append(((anchor - target).square() * weight).mean((0, 1)))
        noises = torch.randn(2, data.basis.shape[-1], 4, device=device, generator=rng)
        noise = (data.basis[case, points] @ noises)[:, None]
        prediction = denoiser.sample(condition, anchor, noise)
        sampled.append(((prediction - target).square() * weight).mean((0, 1, 2)))
    before, after = (torch.stack(values).mean(0) for values in (baseline, sampled))
    score = after.div(before.clamp_min(1e-10)).mean().sqrt()
    return {
        "reserved_probe_relative_rmse": score.item(),
        "reserved_probe_baseline_weighted_rmse": before.sqrt().tolist(),
        "reserved_probe_diffusion_weighted_rmse": after.sqrt().tolist(),
    }


def fit(args):
    """@entry Fit and select a decoder with explicit training-only inputs."""
    if not min(args.updates, args.batch, args.samples, args.check_every) > 0:
        raise ValueError(
            "Update, batch, sample and checkpoint intervals must be positive"
        )
    if len({path.resolve() for path in args.cases}) != len(args.cases):
        raise ValueError("Training cases must be distinct")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    digest = file_digest(args.base)
    if digest != args.base_sha256:
        raise ValueError(
            "Base checkpoint SHA-256 differs from the requested frozen model"
        )
    model = LatentSolver.from_checkpoint(args.base).to(device).requires_grad_(False)
    if not model.supervised["volume"].all():
        raise ValueError("The frozen baseline must supervise all four volume outputs")
    denoiser = ConditionalFieldDiffusion(model.config["width"], args.hidden).to(device)
    provenance = {
        "format": FORMAT,
        "base_sha256": digest,
        "training_inputs": {str(path): file_digest(path) for path in args.cases},
        "seed": args.seed,
        "config": denoiser.config,
        "reserved_probe_sampler": SAMPLER,
    }
    print(json.dumps(provenance), flush=True)
    data = collect(model, denoiser, args.cases, device, args.seed)
    fit_error = []
    for case, points in enumerate(data.fit_points):
        error = data.target[case, :, points] - data.anchor[case, :, points]
        fit_error.append(error.square().mean((0, 1)))
    scale = torch.stack(fit_error).mean(0).sqrt()
    denoiser.residual_scale.copy_(
        scale.clamp_min(scale.new_tensor([0.05, 0.035, 0.02, 0.10]))
    )
    print(json.dumps({"residual_scale": denoiser.residual_scale.tolist()}), flush=True)

    optimizer = torch.optim.AdamW(denoiser.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.updates, eta_min=args.lr * 0.05
    )
    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    loss_sum = torch.zeros((), device=device)
    updates_since_check = 0
    for update in range(1, args.updates + 1):
        cases = torch.randint(len(args.cases), (args.batch,), device=device)
        frames = torch.randint(data.target.shape[1], (args.batch,), device=device)
        points = torch.randint(
            data.fit_points.shape[-1], (args.batch, args.samples), device=device
        )
        points = data.fit_points[cases[:, None], points]
        index = (cases[:, None], frames[:, None], points)
        condition = data.condition[index].float()
        anchor = data.anchor[index]
        residual = (data.target[index] - anchor) / denoiser.residual_scale
        coefficients = torch.randn(args.batch, data.basis.shape[-1], 4, device=device)
        noise = data.basis[cases[:, None], points] @ coefficients
        level = torch.randint(
            len(denoiser.schedule) - 1, (args.batch, 1), device=device
        )
        time = denoiser.schedule[level]
        alpha, sigma = time.split(1, dim=-1)
        noisy = alpha * residual + sigma * noise
        velocity = alpha * noise - sigma * residual
        predicted = denoiser(denoiser.encode(condition, anchor), noisy, time)
        weight = data.weight[cases[:, None], points, None]
        loss = ((predicted - velocity).square() * weight).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(denoiser.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()
        loss_sum += loss.detach()
        updates_since_check += 1
        if update % args.check_every == 0 or update == args.updates:
            metrics = check(denoiser, data)
            score = metrics["reserved_probe_relative_rmse"]
            print(
                json.dumps(
                    {
                        "update": update,
                        "training_loss": (loss_sum / updates_since_check).item(),
                        "selected": score < best,
                        **metrics,
                    }
                ),
                flush=True,
            )
            loss_sum.zero_()
            updates_since_check = 0
            if score < best:
                best = score
                temporary = args.output.with_suffix(".tmp")
                torch.save(
                    {
                        **provenance,
                        "state": denoiser.state_dict(),
                        "update": update,
                        "selection": metrics,
                    },
                    temporary,
                )
                temporary.replace(args.output)
    if not math.isfinite(best):
        raise RuntimeError("Training did not produce a finite selected checkpoint")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--base-sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--samples", type=int, default=768)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--check-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.0007)
    parser.add_argument("--seed", type=int, default=42)
    fit(parser.parse_args())

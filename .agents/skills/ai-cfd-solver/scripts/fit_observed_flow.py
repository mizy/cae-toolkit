"""Fit coordinate reconstruction and latent dynamics on the same observed trajectory."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ai_cfd import move_case, save_checkpoint
from case_data import read_case
from cylinder_wake.fit_modes import pick_centers
from latent_solver import LatentSolver
from observed_flow import ObservedFlow, observation_scope


@torch.no_grad()
def encode_training_states(model, case, rank, centers):
    bound = model.bind(case)
    states = torch.stack(
        [bound.initialize(case["volume_xyz"], row) for row in case["volume"]]
    )
    rows = states.flatten(1).double()
    center = rows.mean(0)
    centered = rows - center
    eigenvalues, vectors = torch.linalg.eigh(centered @ centered.T)
    selected = eigenvalues[-rank:]
    if selected.min() <= 1e-10 * selected.max():
        raise ValueError("Requested rank exceeds independent temporal variation")
    basis = (vectors[:, -rank:].T @ centered) / selected.sqrt()[:, None]
    interval = case["times"].diff().mean()
    controls = case["controls"]
    if not torch.allclose(
        controls, controls[0].expand_as(controls), atol=1e-6, rtol=1e-5
    ):
        raise ValueError("Fit a constant-control observation window")
    observed = ObservedFlow(*states.shape[1:], rank, centers).to(states.device)
    observed.center.copy_(center)
    observed.basis.copy_(basis)
    observed.mode_scale.copy_((selected / len(states)).sqrt())
    observed.interval.copy_(interval)
    observed.control.copy_(controls[0])
    return bound, observed, observed.modes(states)


def wake_stencils(xyz, body):
    """Return centered, fluid-only XY derivative stencils in the near wake."""
    axes = [torch.unique(coordinate.cpu(), sorted=True) for coordinate in xyz.T]
    shape = [len(axis) for axis in axes]
    ijk = torch.stack(
        [
            torch.searchsorted(axis, xyz[:, j].cpu().contiguous())
            for j, axis in enumerate(axes)
        ],
        dim=1,
    )
    reference = torch.full(shape, -1, dtype=torch.long)
    reference[tuple(ijk.T)] = torch.arange(len(xyz))
    padded = torch.nn.functional.pad(reference, (0, 0, 1, 1, 1, 1), value=-1)
    i, j, k = ijk.T
    stencil = torch.stack(
        (
            padded[i, j + 1, k],
            padded[i + 2, j + 1, k],
            padded[i + 1, j, k],
            padded[i + 1, j + 2, k],
        ),
        dim=1,
    )
    low, high = body.amin(0), body.amax(0)
    diameter = high[0] - low[0]
    mask = (xyz[:, 0] >= high[0]) & (xyz[:, 0] <= high[0] + 5.5 * diameter)
    mask &= (xyz[:, 1] - (low[1] + high[1]) / 2).abs() <= 1.2 * diameter
    stencil = stencil[mask.cpu() & (stencil >= 0).all(1)]
    if len(stencil) < 8:
        raise ValueError("Wake-gradient training requires a structured wet-cell volume")
    factors = []
    for axis in axes[:2]:
        intervals = axis.diff()
        if not torch.allclose(
            intervals, intervals.mean().expand_as(intervals), atol=2e-6, rtol=1e-5
        ):
            raise ValueError("Wake-gradient training requires uniform XY spacing")
        factors.append(float(diameter) / (2 * float(intervals.mean())))
    return stencil.to(xyz.device), xyz.new_tensor(factors)


def gradient_xy(values, factors):
    return (values[..., [1, 3], :2] - values[..., [0, 2], :2]) * factors[..., None]


def fit_decoder(
    observed, coordinates, modes, values, iterations, *, wake=None, weight=0.0
):
    observed.output_scale.copy_(values.std(dim=(0, 1)).clamp_min(0.004))
    optimizer = torch.optim.AdamW(
        observed.readout.parameters(), lr=0.0015, weight_decay=1e-5
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, iterations, eta_min=0.00008
    )
    normalized = values / observed.output_scale
    wake_random = torch.Generator().manual_seed(173)
    for step in range(iterations):
        point_ids = torch.randint(len(coordinates), (1536,), device=coordinates.device)
        frame_ids = torch.randint(len(modes), (12,), device=coordinates.device)
        if wake is not None:
            stencils, factors = wake
            rows = torch.randint(len(stencils), (192,), generator=wake_random).to(
                coordinates.device
            )
            neighbors = stencils[rows]
            point_ids = torch.cat((point_ids, neighbors.flatten()))
        target = normalized[frame_ids[:, None], point_ids]
        result = (
            observed.decode(modes[frame_ids], coordinates[point_ids])
            / observed.output_scale
        )
        loss = (result[:, :1536] - target[:, :1536]).square().mean()
        if wake is not None:
            error = (result[:, 1536:] - target[:, 1536:]).unflatten(1, (-1, 4))
            loss = loss + weight * gradient_xy(error, factors).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if (step + 1) % 500 == 0 or step + 1 == iterations:
            print(
                json.dumps(
                    {
                        "stage": "reconstruction",
                        "step": step + 1,
                        "normalized_batch_loss": float(loss.detach()),
                    }
                ),
                flush=True,
            )


def fit_step(observed, modes, intervals, iterations, rollout_steps=16):
    ratios = intervals / observed.interval
    center = pick_centers(modes[:-1], len(observed.centers))
    observed.centers.copy_(center)
    distance = torch.cdist(center, center)
    distance.fill_diagonal_(torch.inf)
    observed.kernel_width.copy_((1.8 * distance.amin(-1).median()).clamp_min(0.15))
    observed.mode_limit.copy_(1.2 * torch.linalg.vector_norm(modes, dim=-1).max())
    # Perturb both sensor noise and the errors a previous predicted state may contain.
    inputs = modes[:-1].expand(7, -1, -1).clone()
    inputs[1:] += 0.035 * torch.randn_like(inputs[1:])
    features = observed.step_features(inputs.flatten(0, 1))
    predictors = torch.cat((features, torch.ones_like(features[:, :1])), dim=1).double()
    targets = ((modes[1:] - inputs) / ratios[None, :, None]).flatten(0, 1).double()
    regularization = 0.003 * torch.eye(
        predictors.shape[1], device=modes.device, dtype=predictors.dtype
    )
    coefficients = torch.linalg.solve(
        predictors.T @ predictors + regularization, predictors.T @ targets
    )
    with torch.no_grad():
        observed.update.weight.copy_(coefficients[:-1].T)
        observed.update.bias.copy_(coefficients[-1])
    optimizer = torch.optim.AdamW(
        observed.update.parameters(), lr=0.0003, weight_decay=0
    )
    horizon = min(rollout_steps, (len(modes) - 1) // 2)
    starts = torch.arange(len(modes) - horizon, device=modes.device)

    def objective():
        single = (
            (observed.next_modes(modes[:-1], intervals[:, None]) - modes[1:])
            .square()
            .mean()
        )
        estimates = modes[starts]
        errors = []
        for offset in range(horizon):
            index = starts + offset
            estimates = observed.next_modes(estimates, intervals[index, None])
            errors.append((estimates - modes[index + 1]).square().mean())
        multi = torch.stack(errors).mean()
        return single + 0.15 * multi, single, multi

    best_loss = float("inf")
    best = None
    for step in range(iterations + 1):
        loss, single, multi = objective()
        score = float(loss.detach())
        if score < best_loss:
            best_loss = score
            best = {
                key: value.detach().clone()
                for key, value in observed.update.state_dict().items()
            }
        if step in (0, iterations):
            print(
                json.dumps(
                    {
                        "stage": "dynamics",
                        "step": step,
                        "horizon": horizon,
                        "one_step_loss": float(single.detach()),
                        "rollout_loss": float(multi.detach()),
                        "best_loss": best_loss,
                    }
                ),
                flush=True,
            )
        if step < iterations:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    observed.update.load_state_dict(best)


def main():
    """@entry Train with an observation archive and synchronized volume labels."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("fields", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--centers", type=int, default=64)
    parser.add_argument("--wake-gradient-weight", type=float, default=0)
    parser.add_argument("--rollout-steps", type=int, default=16)
    parser.add_argument("--decoder-steps", type=int, default=3500)
    parser.add_argument("--step-steps", type=int, default=160)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(73)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    case = move_case(read_case(args.observations), device)
    if (
        "volume" not in case
        or not torch.isfinite(case["volume"]).all()
        or not 1 <= args.rank < len(case["times"]) - 1
        or not 2 <= args.centers < len(case["times"])
        or args.decoder_steps < 1
        or args.step_steps < 0
        or not np.isfinite(args.wake_gradient_weight)
        or args.wake_gradient_weight < 0
        or args.rollout_steps < 1
    ):
        raise ValueError(
            "Expected finite observations and a rank below the number of intervals"
        )
    with np.load(args.fields, allow_pickle=False) as raw:
        values, xyz, times = (
            torch.as_tensor(raw[key], dtype=torch.float32, device=device)
            for key in ("volume", "volume_xyz", "times")
        )
    torch.testing.assert_close(times, case["times"], rtol=1e-6, atol=1e-6)
    if values.shape != (len(times), len(xyz), 4) or not torch.isfinite(values).all():
        raise ValueError("Expected aligned finite [time, point, 4] field labels")
    model = LatentSolver.from_checkpoint(args.base).to(device).requires_grad_(False)
    if model.observed_flow is not None:
        raise ValueError(
            "Use the original encoder checkpoint when fitting from observations"
        )
    bound, observed, modes = encode_training_states(
        model, case, args.rank, args.centers
    )
    with torch.no_grad():
        coordinates = observed.coordinate_features(
            xyz, bound.bounds, bound.boundary.at(xyz)
        )
    wake = wake_stencils(xyz, bound.load_xyz) if args.wake_gradient_weight else None
    fit_decoder(
        observed,
        coordinates,
        modes,
        values,
        args.decoder_steps,
        wake=wake,
        weight=args.wake_gradient_weight,
    )
    fit_step(observed, modes, times.diff(), args.step_steps, args.rollout_steps)
    model.observed_flow = observed
    model.config.pop("latent_rms_limit", None)
    model.config["observed_flow"] = {
        "rank": args.rank,
        "centers": args.centers,
        "scope": observation_scope(case),
    }
    model.supervised = {
        key: torch.full_like(mask, key in ("volume", "mean_volume"))
        for key, mask in model.supervised.items()
    }
    payload = {
        "format": "ai-cfd-model-v3",
        "config": model.config,
        "state": {key: value.cpu() for key, value in model.state_dict().items()},
        "supervised": model.supervised,
        "training": {
            "device": str(device),
            "frames": len(times),
            "wake_gradient_weight": args.wake_gradient_weight,
            "rollout_steps": args.rollout_steps,
            "times_model": [float(times[0]), float(times[-1])],
            "base_sha256": hashlib.sha256(args.base.read_bytes()).hexdigest(),
            "observations_sha256": hashlib.sha256(
                args.observations.read_bytes()
            ).hexdigest(),
            "fields_sha256": hashlib.sha256(args.fields.read_bytes()).hexdigest(),
        },
    }
    save_checkpoint(args.output, payload)


if __name__ == "__main__":
    main()

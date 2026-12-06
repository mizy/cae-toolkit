"""@entry Fit the existing conditional diffusion residual on free-run cylinder modes."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_cfd import move_case
from case_data import read_case
from cylinder_wake.model import (
    FORMAT as MODAL_FORMAT,
)
from cylinder_wake.model import (
    ModalDiffusion,
    ModalStep,
    geometry_fingerprint,
)
from field_diffusion import FORMAT, ConditionalFieldDiffusion, seeded_noise_modes
from trajectory_webgpu.export import file_digest


@torch.no_grad()
def caches(modal, model, paths):
    prepared = []
    for speed, path in zip((0.8, 1.2), paths, strict=True):
        case = move_case(read_case(path), "cuda")
        torch.testing.assert_close(case["volume_xyz"], modal["xyz"])
        if abs(float(case["conditions"][1]) - speed) > 1e-6 or case["volume"].shape != (
            121,
            7548,
            4,
        ):
            raise ValueError(f"Unexpected cylinder labels for {speed} m/s")
        state = torch.zeros(1, model.config["width"], device="cuda")
        trajectory = [state]
        step = ModalStep(modal, speed).cuda()
        controls = torch.cat((case["controls"], case["times"].diff()[:, None]), dim=-1)
        for control in controls:
            state = step(state, control)
            trajectory.append(state)
        bound = ModalDiffusion(modal, case, model)
        state = torch.cat(trajectory)
        probes = torch.cdist(
            case["volume_xyz"],
            state.new_tensor([[0.55, 0.19, 0.045], [0.65, 0.19, 0.045]]) / 0.14,
        ).argmin(0)
        prepared.append((state, bound, case["volume"], probes))
    return prepared


@torch.no_grad()
def measure(data, model):
    report = []
    seed = seeded_noise_modes(42).cuda()
    for state, bound, truth, probes in data:
        selected = torch.arange(1, len(bound.geometry), 11, device="cuda")
        selected = torch.cat((selected, probes))
        states = state[:, None, :].expand(-1, len(selected), -1)
        features, anchor = bound.condition(states, selected)
        predicted = model.sample(features, anchor, bound.noise_basis[selected] @ seed)
        scale = truth.new_tensor([0.23, 0.085, 0.036, 0.20])
        error = predicted - truth[:, selected]
        probe_error = error[60:, -2:, 1]
        score = (error[1:] / scale).square().mean() + 0.6 * (
            probe_error / 0.085
        ).square().mean()
        report.append(score.item())
    return report


def fit(args):
    torch.manual_seed(73)
    modal = torch.load(args.modal, weights_only=True, map_location="cuda")
    if modal["format"] != MODAL_FORMAT or any(
        geometry_fingerprint(path) != modal["geometry_sha256"]
        for path in args.train_cases
    ):
        raise ValueError("The modal checkpoint must match both training geometries")
    width = len(modal["basis"]) + 1
    model = ConditionalFieldDiffusion(width).cuda()
    data = caches(modal, model, args.train_cases)
    with torch.no_grad():
        error = []
        for state, bound, truth, _ in data:
            z = state[:, None, :].expand(-1, len(bound.geometry), -1)
            _, anchor = bound.condition(z)
            full = (anchor - truth).float().square().mean((0, 1)).sqrt()
            error.append(full)
        averaged = torch.stack(error).mean(0).clamp_min(0.0004)
        # Modest residual bounds preserve the amplitude of the learned dynamics.
        model.residual_scale.copy_(averaged.clamp_max(0.06))
    baseline = measure(data, model)
    print(
        json.dumps(
            {
                "stage": "baseline",
                "score": baseline,
                "scale": model.residual_scale.tolist(),
            }
        ),
        flush=True,
    )
    best = sum(baseline)
    selected_checkpoint = None
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0007, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.updates, eta_min=0.00010
    )
    for t in range(1, args.updates + 1):
        state, bound, truth, probes = data[t % 2]
        start = torch.randint(0, 118, (5, 1), device="cuda")
        late = torch.randint(60, 118, (5, 1), device="cuda")
        times = torch.cat((start, late)) + torch.arange(0, 4, 3, device="cuda")
        points = torch.randint(0, len(bound.geometry), (10, 300), device="cuda")
        selected = torch.cat((points, probes.expand(10, -1)), dim=1)
        modes = state[times][..., None, :].expand(-1, -1, len(selected[0]), -1)
        selected = selected[:, None, :]
        with torch.no_grad():
            features, estimate = bound.condition(modes, selected)
        field = truth[times[..., None], selected]
        noise = bound.noise_basis[selected] @ torch.randn((10, 1, 16, 4), device="cuda")
        level = torch.randint(len(model.schedule) - 1, (10, 1, 1), device="cuda")
        alpha, sigma = model.schedule[level].split(1, -1)
        residual = (field - estimate) / model.residual_scale
        eps = noise.expand_as(residual)
        noisy = alpha * residual + sigma * eps
        true_v = alpha * eps - sigma * residual
        predicted = model(
            model.encode(features, estimate), noisy, model.schedule[level]
        )
        decoded = model.sample(features, estimate, eps)
        normalize = field.new_tensor([0.11, 0.04, 0.025, 0.085])
        diff = (decoded - field) / normalize
        loss = (
            (predicted - true_v).square().mean()
            + diff.square().mean()
            + 0.25 * (diff[:, 1] - diff[:, 0]).square().mean()
        )
        loss = loss + 0.3 * diff[..., -2:, 1].square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if t % 200 == 0 or t == args.updates:
            score = measure(data, model)
            print(
                json.dumps(
                    {
                        "stage": "diffusion",
                        "update": t,
                        "score": score,
                        "loss": loss.item(),
                    }
                ),
                flush=True,
            )
            if sum(score) < best:
                best = sum(score)
                selected_checkpoint = {
                    "format": FORMAT,
                    "base_sha256": file_digest(args.modal),
                    "config": model.config,
                    "state": {
                        k: value.detach().cpu().clone()
                        for k, value in model.state_dict().items()
                    },
                    "updates": t,
                    "selection": score,
                }
    if selected_checkpoint is None:
        raise RuntimeError("Diffusion did not improve the frozen coordinate readout")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(selected_checkpoint, args.output / "modal-diffusion.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modal", type=Path)
    parser.add_argument("train_cases", metavar="TRAIN_NPZ", type=Path, nargs=2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", default=1200, type=int)
    fit(parser.parse_args())

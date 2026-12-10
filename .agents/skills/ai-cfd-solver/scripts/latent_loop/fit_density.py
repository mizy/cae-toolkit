"""@entry Fit a shared geometry-conditioned density before training the warped field."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from latent_loop.network import LatentLoop
from latent_loop.train import Case, load, save
from latent_loop.warp import BACKGROUND, ORDER, fluid_mass
from latent_loop.warp_cases import density_grid, density_target


def upgrade(base, shape, order, device):
    if base.warp_background:
        if base.warp_background != tuple(shape) or base.warp_order != tuple(order):
            raise ValueError("Cannot refit with a different binding profile")
        return base
    model = LatentLoop(**{**base.config(), "warp_background": shape, "warp_order": order})
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    allowed = ("density.", "initial_warp.", "teacher_warp.", "predict_warp.",
               "diffusion_warp.", "coordinate_warp.")
    if unexpected or any(not key.startswith(allowed) and ".warp_bias." not in key for key in missing):
        raise ValueError(f"Unexpected architecture mismatch: {missing}, {unexpected}")
    return model.to(device)


def fit(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    base = load(args.base, "cpu")
    model = upgrade(base, args.background, args.order, device)
    model.eval().requires_grad_(False)
    model.density.requires_grad_(True)
    files = sorted(args.data.glob("train-*.npz"))
    if len(files) == 0:
        raise ValueError("Density training needs registered train-*.npz cases")
    for file in args.holdout:
        if file.name.startswith("train-") or file.resolve() in {item.resolve() for item in files}:
            raise ValueError("Density holdout overlaps training")

    @lru_cache(maxsize=8)
    def read(file):
        case = Case(file, device, compact=True)
        xyz, ids, weights, distance = density_grid(case, model)
        wet = distance >= 0
        with torch.no_grad():
            code, condition = model.encode_conditions(case.static)
        return (xyz, ids, weights, distance), wet, density_target(case, model.warp_background, xyz, wet), code, condition

    def logits(record, indices):
        arrays, _, _, code, condition = record
        data = (torch.as_tensor(values[indices], device=device) for values in arrays)
        return model.density_logits(code, condition, *data)

    optimizer = torch.optim.AdamW(model.density.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps, eta_min=1e-4)
    losses = []
    order = rng.permutation(len(files))
    for step in range(args.steps):
        if step and step % len(files) == 0:
            order = rng.permutation(len(files))
        record = read(files[order[step % len(files)]])
        indices = rng.choice(np.flatnonzero(record[1]), min(args.points, record[1].sum()), replace=False)
        target = torch.as_tensor(record[2][indices], device=device)
        predicted = logits(record, indices)
        loss = F.smooth_l1_loss(predicted - predicted.mean(), target - target.mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach()))
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == args.steps:
            print(json.dumps({"step": step + 1, "recent_loss": float(np.mean(losses[-25:]))}), flush=True)

    report = []
    with torch.no_grad():
        for file in args.holdout:
            record = read(file)
            wet, target = record[1:3]
            parts = [logits(record, slice(start, start + 4096)).cpu().numpy()
                     for start in range(0, len(wet), 4096)]
            predicted = fluid_mass(np.concatenate(parts), wet)[wet]
            expected = fluid_mass(target, wet)[wet]
            uniform = np.full(len(expected), 1 / len(expected))
            score = {name: float((expected * np.log(expected / values)).sum())
                     for name, values in (("learned_kl", predicted), ("uniform_kl", uniform))}
            report.append({"case": file.stem, **score})
            print(json.dumps(report[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(model, args.output, args.steps, args.seed)
    args.output.with_suffix(".density.json").write_text(json.dumps({
        "steps": args.steps, "train_cases": min(len(files), args.steps), "device": str(device),
        "background": args.background, "order": args.order, "holdout": report,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--background", nargs=3, type=int, default=BACKGROUND)
    parser.add_argument("--order", nargs=3, type=int, default=ORDER)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--holdout", nargs="*", default=[], type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.points < 2:
        parser.error("At least one step and two density samples are required")
    fit(args)


if __name__ == "__main__":
    main()

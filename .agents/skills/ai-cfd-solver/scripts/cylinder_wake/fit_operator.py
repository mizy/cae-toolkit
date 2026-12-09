"""@entry Fit the previous-state operator with four training speeds on the frozen 5 mm codec."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from cylinder_wake.fit_modes import pick_centers
from cylinder_wake.model import features


def read_data(folder):
    z, bc, probes = [], [], []
    for speed in (0.8, 0.9, 1.1, 1.2):
        with np.load(folder / f"modes-{speed:.1f}.npz") as a:
            if not np.isclose(a["speed"], speed):
                raise ValueError("Unexpected fit condition")
            tensor = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.float64)
            z.append(tensor(a["state"]))
            current = tensor(a["controls"])
            bc.append(
                torch.stack(
                    (
                        torch.full_like(current, (speed - 0.8) * 5),
                        (current - speed) * 2,
                    ),
                    dim=-1,
                )
            )
            probes.append(tensor(a["probe"]))
            basis = tensor(a["basis_probe"])
    return torch.stack(z), torch.stack(bc), torch.stack(probes), basis


def fit(args):
    all_z, controls, probe, basis = read_data(args.input)
    truth = probe[:, 60:]
    speeds = truth.new_tensor([0.8, 0.9, 1.1, 1.2])
    fluctuations = truth - truth.mean(1, keepdim=True)
    modes = all_z[:, :-1].flatten(0, 1)
    target = all_z[:, 1:].flatten(0, 1)
    covariates = controls.flatten(0, 1)
    coords = torch.cat((modes, covariates), dim=-1)
    best = float("inf")
    selected_weights = None
    for count in (64, 96, 128, 160, 192):
        centers = pick_centers(coords, count)
        distances = torch.cdist(centers, centers)
        distances.fill_diagonal_(torch.inf)
        neighbor = distances.amin(-1).median()
        for width in neighbor * neighbor.new_tensor([0.75, 1.25, 1.8, 2.5]):
            for jitter in (0.006, 0.018, 0.04):
                gen = torch.Generator(device="cuda").manual_seed(73)
                repeated = (
                    modes
                    + torch.randn(
                        (8, *modes.shape),
                        generator=gen,
                        device="cuda",
                        dtype=modes.dtype,
                    )
                    * jitter
                ).flatten(0, 1)
                state = torch.cat((modes, repeated))
                x = features(state, covariates.repeat(9, 1), centers, width)
                y = target.repeat(9, 1) - state
                u = x.T @ x
                rhs = x.T @ y
                reg = torch.eye(u.shape[0], device="cuda", dtype=x.dtype)
                for ridge in (1e-6, 1e-4, 0.004):
                    W = torch.linalg.solve(u + ridge * reg, rhs)
                    state = torch.zeros_like(all_z[:, 0])
                    sequence = [state]
                    for c in controls.unbind(1):
                        state = state + features(state, c, centers, width) @ W
                        sequence.append(state)
                    estimate = torch.stack(sequence, dim=1)
                    if not estimate.isfinite().all():
                        continue
                    p = (estimate[:, 60:] @ basis) * speeds[:, None, None]
                    fluct = p - p.mean(1, keepdim=True)
                    ratio = (
                        fluct.square().mean(1) / fluctuations.square().mean(1)
                    ).sqrt()
                    corr = (fluct * fluctuations).mean(1) / (
                        fluct.square().mean(1) * fluctuations.square().mean(1)
                    ).sqrt().clamp_min(1e-12)
                    score = (
                        (p - truth).square().mean() / 0.10**2
                        + 0.4 * (1 - corr).mean()
                        + 0.3 * (1 - ratio).square().mean()
                    )
                    score = score + 0.15 * (estimate - all_z).square().mean()
                    if float(score) < best:
                        best = float(score)
                        selected_weights = {
                            "centers": centers.cpu().float(),
                            "weights": W.cpu().float(),
                            "width": width.cpu().float(),
                        }
                        selection = {
                            "score": best,
                            "centers": count,
                            "width": float(width),
                            "ridge": ridge,
                            "jitter": jitter,
                            "corr": corr.tolist(),
                            "ratios": ratio.tolist(),
                        }
                        print(json.dumps(selection), flush=True)
    if selected_weights is None:
        raise RuntimeError("No finite candidate")
    torch.save(
        {
            **selected_weights,
            "selection": selection,
            "train_speeds": [0.8, 0.9, 1.1, 1.2],
        },
        args.output,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    fit(p.parse_args())

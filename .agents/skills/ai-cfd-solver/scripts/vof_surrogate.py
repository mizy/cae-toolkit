"""Water–air trajectory surrogate with a joint velocity, pressure and phase state."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from cylinder_wake.fit_modes import pick_centers
from cylinder_wake.model import features
from torch import nn

CHANNELS = ("u_m_s", "v_m_s", "w_m_s", "pressure_pa", "water_fraction")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class VofStep(nn.Module):
    """Advance the normalized field modes while retaining the initial case conditioning."""

    def __init__(self, weights):
        super().__init__()
        for key in ("centers", "kernel_width", "operator", "dt", "limit"):
            self.register_buffer(key, weights[key].float())

    def forward(self, state, control):
        modes, setting = state[..., 2:], state[..., 1:2]
        forcing = torch.cat((setting, setting.square()), dim=-1)
        rate = features(modes, forcing, self.centers, self.kernel_width) @ self.operator
        next_modes = modes + (control[-1] / self.dt) * rate
        norm = next_modes.square().sum(dim=-1, keepdim=True).sqrt()
        bounded = next_modes * (self.limit / norm.clamp_min(self.limit))
        return torch.cat((torch.ones_like(setting), setting, bounded), dim=-1)


def encode(weights, field, setting):
    normalized = (field - weights["mean"]) / weights["scale"]
    modes = (normalized.flatten(-2) @ weights["basis"].T) / weights["amplitude"]
    fixed = torch.full_like(modes[..., :1], setting)
    return torch.cat((torch.ones_like(fixed), fixed, modes), dim=-1)


def decoder_basis(weights):
    modes = weights["basis"].unflatten(-1, weights["mean"].shape)
    physical = modes * weights["amplitude"][:, None, None] * weights["scale"]
    return torch.cat(
        (weights["mean"][None], torch.zeros_like(weights["mean"][None]), physical)
    )


@torch.inference_mode()
def fit(data, settings, dt, rank):
    """Learn a field basis and select a stable one-frame update on training runs."""
    samples = data.flatten(0, 1)
    mean = samples.mean(0)
    scale = samples.std((0, 1)).clamp_min(
        samples.new_tensor([0.02, 0.02, 0.02, 10.0, 0.05])
    )
    rows = ((samples - mean) / scale).flatten(1)
    eig, vec = torch.linalg.eigh((rows @ rows.T).double())
    eig = eig[-rank:].to(rows)
    basis = (vec[:, -rank:].to(rows).T @ rows) / eig.sqrt()[:, None]
    amplitude = (eig / len(rows)).sqrt()
    states = (rows @ basis.T / amplitude).unflatten(0, data.shape[:2])
    condition = settings[:, None, None].expand(-1, states.shape[1] - 1, 1)
    source, target = states[:, :-1].flatten(0, 1), states[:, 1:].flatten(0, 1)
    controls = torch.cat((condition, condition.square()), dim=-1).flatten(0, 1)
    gen = torch.Generator(device=data.device).manual_seed(73)
    noise = torch.randn((6, *source.shape), generator=gen, device=data.device)
    count = min(60, len(source))
    centers = pick_centers(torch.cat((source, controls), dim=-1), count)
    neighbor = torch.cdist(centers, centers)
    neighbor.fill_diagonal_(torch.inf)
    typical = neighbor.amin(1).median()
    limit = 1.45 * torch.linalg.vector_norm(states, dim=-1).max()
    dt_tensor = data.new_tensor(dt)
    step_control = torch.cat((data.new_zeros(5), dt_tensor.reshape(1)))
    initial = torch.cat(
        (torch.ones_like(settings[:, None]), settings[:, None], states[:, 0]), dim=-1
    )
    best = None
    for width in typical * data.new_tensor([1.3, 2.0, 3.0]):
        for jitter in (0.015, 0.06, 0.12):
            inputs = torch.cat((source[None], source + jitter * noise)).flatten(0, 1)
            rhs = target.repeat(7, 1) - inputs
            design = features(inputs, controls.repeat(7, 1), centers, width).double()
            gram = design.T @ design
            eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
            for ridge in (1e-5, 0.002, 0.02):
                operator = torch.linalg.solve(
                    gram + ridge * eye, design.T @ rhs.double()
                ).float()
                candidate = {
                    "centers": centers,
                    "kernel_width": width,
                    "operator": operator,
                    "dt": dt_tensor,
                    "limit": limit,
                }
                stepper = VofStep(candidate)
                current = initial
                forecasts = []
                for _ in range(states.shape[1] - 1):
                    current = stepper(current, step_control)
                    forecasts.append(current[:, 2:])
                rollout_error = (
                    (torch.stack(forecasts, dim=1) - states[:, 1:]).square().mean()
                )
                # Check an interpolated state even though its CFD trajectory is held out.
                central = initial.mean(0)
                intermediate = []
                for _ in range(states.shape[1] - 1):
                    central = stepper(central, step_control)
                    intermediate.append(central[2:])
                mid_error = (
                    (torch.stack(intermediate) - states[:, 1:].mean(0)).square().mean()
                )
                error = float(rollout_error + 0.25 * mid_error)
                if np.isfinite(error) and (best is None or error < best[0]):
                    best = error, candidate
    if best is None:
        raise ValueError("No finite trajectory operator found")
    return {
        **best[1],
        "mean": mean,
        "scale": scale,
        "basis": basis,
        "amplitude": amplitude,
        "train_selection_loss": best[0],
    }


def main():
    """@entry Fit only the trajectories in the supplied training archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=22)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with np.load(args.training, allow_pickle=False) as archive:
        data = torch.tensor(archive["fields"], device=args.device)
        settings = torch.tensor(archive["settings"], device=args.device)
        dt = float(archive["dt"])
        grid = archive["grid"].tolist()
        wet = torch.tensor(archive["wet"].astype(np.int32))
    if (
        data.ndim != 4
        or data.shape[-1] != len(CHANNELS)
        or len(data) != len(settings)
        or not torch.isfinite(data).all()
        or not torch.isfinite(settings).all()
        or not np.isfinite(dt)
        or dt <= 0
        or not 1 <= args.rank < np.prod(data.shape[:2])
    ):
        raise ValueError("Invalid aligned water–air training trajectory archive")
    model = fit(data, settings, dt, args.rank)
    model = {
        key: value.cpu() if isinstance(value, torch.Tensor) else value
        for key, value in model.items()
    }
    model.update(
        format="ai-cfd-vof-v1",
        channels=list(CHANNELS),
        grid=grid,
        wet=wet,
        train_settings=settings.cpu().tolist(),
        training_sha256=digest(args.training),
    )
    torch.save(model, args.output)
    print(
        json.dumps(
            {
                "selection_loss": model["train_selection_loss"],
                "device": args.device,
                "shape": list(data.shape),
                "rank": args.rank,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

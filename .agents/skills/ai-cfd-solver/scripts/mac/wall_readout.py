"""Steady near-wall velocity decoding in Cartesian or wall-normal coordinates."""

from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def project_velocity(residual, axis):
    """Combine a signed component along a unit axis with its perpendicular plane."""
    planar = residual[..., 1:]
    return planar + (residual[..., :1] - (planar * axis).sum(dim=-1, keepdim=True)) * axis


def wall_envelope(distance):
    """Fade the velocity correction between 0.15 and 0.20 body lengths."""
    t = ((distance - .15) / .05).clamp(0, 1)
    return 1 - t.square() * (3 - 2 * t)


def fourier_features(coordinate, omega):
    phase = coordinate[..., None] * omega
    return torch.cat((phase.sin(), phase.cos()), dim=-1).flatten(start_dim=-2)


class WallVelocityReadout(nn.Module):
    """Add a learned velocity correction to an existing steady field prediction."""

    def __init__(self, width=96, wall_frame=True, latent_width=0):
        super().__init__()
        self.wall_frame = wall_frame
        self.latent_width = latent_width
        self.register_buffer('space_omega', math.tau * torch.tensor([1., 2., 4., 8., 16.]), persistent=False)
        self.register_buffer('depth_omega', math.tau * torch.tensor([4., 8., 16., 32.]), persistent=False)
        inputs = 30 + 8 + 3 + 4 + 3 + 3 + 5 + latent_width
        self.residual = nn.Sequential(
            nn.Linear(inputs, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 4),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, base, xyz, wall, condition, body, latent=None):
        """@entry Decode velocities and preserve Cp using body-relative query features.

        xyz and the first four wall features use the solver's length scale.
        body is the three-coordinate body center followed by its maximum dimension.
        condition is log(Re), unit inflow direction and one operating scalar.
        """
        scale = body[..., 3:4]
        position = (xyz - body[..., :3]) / scale
        offset = wall[..., :3] / scale
        depth = wall[..., 3:4] / scale
        normal = wall[..., 4:7]
        features = (
            fourier_features(position, self.space_omega),
            fourier_features(depth, self.depth_omega),
            position, base, offset, normal,
            (condition * condition.new_tensor([.125, 1., 1., 1., 1.])).expand_as(
                wall[..., :5]
            ),
        )
        if self.latent_width:
            if latent is None or latent.shape[-1] != self.latent_width:
                raise ValueError("Missing local latent feature for the wall readout")
            features += (F.layer_norm(latent, (self.latent_width,)),)
        axis = normal if self.wall_frame else condition[..., 1:4]
        residual = project_velocity(self.residual(torch.cat(features, dim=-1)), axis)
        gated = wall[..., 7:8] * wall_envelope(depth) * residual
        return torch.cat((base[..., :3] + gated, base[..., 3:4]), dim=-1)


class LocalWallVelocityReadout(nn.Module):
    """Read a learned spatial residual for one certified geometry and base model."""

    def __init__(self, centres, coefficients, body_scale, width):
        super().__init__()
        if (
            centres.ndim != 2 or centres.shape[1] != 6 or len(centres) == 0
            or coefficients.shape != (len(centres), 4)
            or not torch.isfinite(centres).all() or not torch.isfinite(coefficients).all()
            or not math.isfinite(body_scale) or body_scale <= 0
            or not math.isfinite(width) or width <= 0
        ):
            raise ValueError("Invalid fitted wall residual")
        anchor = centres.mean(0)
        self.register_buffer("anchor", anchor)
        self.register_buffer("centres", centres - anchor)
        self.register_buffer("coefficients", coefficients)
        self.body_scale = body_scale
        self.inverse_bandwidth = 0.5 / width**2

    def forward(self, base, xyz, wall):
        """@entry Apply the local coefficients to direct steady velocity queries."""
        normal = wall[..., 4:7]
        x = torch.cat((xyz / self.body_scale, .045 * normal), dim=-1) - self.anchor
        squared = (
            x.square().sum(-1, keepdim=True)
            + self.centres.square().sum(-1)
            - 2 * (x @ self.centres.T)
        ).clamp_min(0)
        features = torch.exp(-squared * self.inverse_bandwidth)
        features = features / features.sum(-1, keepdim=True).clamp_min(1)
        flat = features @ self.coefficients
        gate = wall[..., 7:8] * wall_envelope(wall[..., 3:4] / self.body_scale)
        velocity = base[..., :3] + gate * project_velocity(flat, normal)
        return torch.cat((velocity, base[..., 3:4]), dim=-1)


def load_local_wall_readout(path, *, case_sha256, base_sha256):
    """Bind per-geometry coefficients to the exact geometry and base weights."""
    with np.load(Path(path), allow_pickle=False) as data:
        if (
            data["format"].item() != "ai-cfd-steady-wall-readout-v1"
            or data["case_sha256"].item() != case_sha256
            or data["base_sha256"].item() != base_sha256
        ):
            raise ValueError("Wall residual does not belong to this case and baseline")
        return LocalWallVelocityReadout(
            torch.from_numpy(data["centres"].astype("f4")),
            torch.from_numpy(data["coefficients"].astype("f4")),
            float(data["body_scale"]),
            float(data["width"]),
        ).eval()


class BoundWallVelocityReadout(nn.Module):
    """Compose the shared and fitted wall readouts for a known steady case."""

    def __init__(self, shared, local):
        super().__init__()
        self.shared = shared
        self.local = local

    def forward(self, base, xyz, wall, condition, body):
        """@entry Correct a batch of steady velocity and pressure predictions."""
        corrected = self.shared(base, xyz, wall, condition, body)
        return self.local(corrected, xyz, wall)


def load_wall_velocity_stack(package, shared_checkpoint, *, case_sha256, baseline_sha256):
    """@entry Load the paired wall heads and verify their steady case and base weights."""
    root = Path(package)
    meta = json.loads((root / "model.json").read_text())
    if (
        meta.get("format") != "ai-cfd-steady-wall-stack-v1"
        or meta.get("case_sha256") != case_sha256
        or meta.get("baseline_sha256") != baseline_sha256
    ):
        raise ValueError("Wall stack does not belong to this case and baseline")
    with Path(shared_checkpoint).open("rb") as stream:
        head_sha256 = file_digest(stream, "sha256").hexdigest()
    local_path = root / "wall-stack.npz"
    with local_path.open("rb") as stream:
        local_sha256 = file_digest(stream, "sha256").hexdigest()
    if (
        head_sha256 != meta["shared_head_sha256"]
        or local_sha256 != meta["local_weights_sha256"]
    ):
        raise ValueError("Wall stack weights do not match their manifest")
    weights = torch.load(shared_checkpoint, map_location="cpu", weights_only=True)
    shared = WallVelocityReadout(width=weights["width"], wall_frame=weights["wall_frame"])
    shared.load_state_dict(weights["state"])
    combined = sha256((baseline_sha256 + head_sha256).encode()).hexdigest()
    local = load_local_wall_readout(local_path, case_sha256=case_sha256, base_sha256=combined)
    return BoundWallVelocityReadout(shared, local).eval()

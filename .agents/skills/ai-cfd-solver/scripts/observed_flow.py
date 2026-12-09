"""Coordinate readout and one-step dynamics fitted to observed latent states."""

import hashlib
import math

import torch
from torch import nn


def observation_scope(case):
    """Identify the fixed geometry, boundary types and operating condition."""
    digest = hashlib.sha256()
    for key in (
        "bounds",
        "conditions",
        "reference",
        "boundary_xyz",
        "normals",
        "areas",
        "tags",
    ):
        array = case[key].detach().cpu().contiguous().numpy()
        digest.update(f"{key}:{array.shape}:{array.dtype.str}".encode())
        digest.update(array.tobytes())
    grid = case.get("voxel_grid")
    if grid is not None:
        for name, value in vars(grid).items():
            digest.update(name.encode())
            if isinstance(value, torch.Tensor):
                array = value.detach().cpu().contiguous().numpy()
                digest.update(f"{array.shape}:{array.dtype.str}".encode())
                digest.update(array.tobytes())
            else:
                digest.update(repr(value).encode())
    return digest.hexdigest()


class ObservedFlow(nn.Module):
    """Keep a full spatial latent state on a subspace learned from observations."""

    def __init__(self, sites, width, rank, centers, decoder_width=128):
        super().__init__()
        self.register_buffer("center", torch.zeros(sites * width))
        self.register_buffer("basis", torch.zeros(rank, sites * width))
        self.register_buffer("mode_scale", torch.ones(rank))
        self.register_buffer("control", torch.zeros(5))
        self.register_buffer("interval", torch.ones(()))
        self.register_buffer("output_scale", torch.ones(4))
        self.register_buffer(
            "bands", math.pi * torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0])
        )
        self.register_buffer("centers", torch.zeros(centers, rank))
        self.register_buffer("kernel_width", torch.ones(()))
        self.register_buffer("mode_limit", torch.ones(()))
        self.update = nn.Linear(rank + centers, rank)
        terms = rank + rank * (rank + 1) // 2 + 1
        self.register_buffer("products", torch.triu_indices(rank, rank))
        self.readout = nn.Sequential(
            nn.Linear(3 + 2 * 3 * len(self.bands) + 13, decoder_width),
            nn.SiLU(),
            nn.Linear(decoder_width, decoder_width),
            nn.SiLU(),
            nn.Linear(decoder_width, decoder_width),
            nn.SiLU(),
            nn.Linear(decoder_width, terms * 4),
        )

    def modes(self, state):
        return ((state.flatten(-2) - self.center) @ self.basis.T) / self.mode_scale

    def state(self, modes, shape):
        return (self.center + (modes * self.mode_scale) @ self.basis).reshape(shape)

    def step_features(self, modes):
        distance = (modes.unsqueeze(-2) - self.centers).square().sum(-1)
        return torch.cat(
            (modes, torch.exp(-distance / (2 * self.kernel_width.square()))), dim=-1
        )

    def unconstrained_next_modes(self, modes, dt):
        return modes + (dt / self.interval) * self.update(self.step_features(modes))

    def next_modes(self, modes, dt):
        estimate = self.unconstrained_next_modes(modes, dt)
        norm = torch.linalg.vector_norm(estimate, dim=-1, keepdim=True)
        return estimate * (self.mode_limit / norm.clamp_min(self.mode_limit))

    def step(self, state, control, dt):
        if not torch.allclose(control, self.control, rtol=1e-5, atol=1e-6):
            raise ValueError(
                "Observed-flow checkpoint requires its trained constant step controls"
            )
        return self.state(self.next_modes(self.modes(state), dt), state.shape)

    def coordinate_features(self, xyz, bounds, detail):
        low, high = bounds.unbind(0)
        unit = (xyz - low) / (high - low)
        phase = (unit[..., :, None] * self.bands).flatten(-2)
        return torch.cat((unit, phase.sin(), phase.cos(), detail), dim=-1)

    def readout_terms(self, modes):
        first, second = self.products
        return torch.cat(
            (
                torch.ones_like(modes[..., :1]),
                modes,
                modes[..., first] * modes[..., second],
            ),
            dim=-1,
        )

    def readout_weights(self, coordinates):
        return self.readout(coordinates).unflatten(-1, (-1, 4)) * self.output_scale

    def decode(self, modes, coordinates):
        return torch.einsum(
            "...r,nrc->...nc", self.readout_terms(modes), self.readout_weights(coordinates)
        )

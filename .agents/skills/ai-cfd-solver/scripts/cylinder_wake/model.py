"""Observed-field POD codec and autonomous kernel operator for the cylinder control."""

from hashlib import sha256

import numpy as np
import torch
from torch import nn

FORMAT = "ai-cfd-cylinder-pod-v1"


def geometry_fingerprint(path):
    """Bind the cylinder weights to the exact geometry, grid and reference scales."""
    digest = sha256()
    with np.load(path, allow_pickle=False) as case:
        for name in (
            "bounds",
            "boundary_xyz",
            "normals",
            "areas",
            "tags",
            "load_mask",
            "reference",
            "volume_xyz",
            "voxel_coarse",
            "voxel_fine",
        ):
            values = np.ascontiguousarray(case[name])
            digest.update(f"{name}:{values.shape}:{values.dtype.str}".encode())
            digest.update(values.tobytes())
    return digest.hexdigest()


def features(state, control, centers, width):
    x = torch.cat((state, control), dim=-1)
    distances = (x.unsqueeze(-2) - centers).square().sum(-1)
    return torch.cat(
        (torch.ones_like(x[..., :1]), x, torch.exp(-distances / (2 * width**2))), dim=-1
    )


class ModalStep(nn.Module):
    """@entry Advance one prediction from its own field modes and inlet controls."""

    def __init__(self, model, speed):
        super().__init__()
        for name in ("centers", "weights", "width", "dt"):
            self.register_buffer(name, model[name].float())
        self.register_buffer("speed", torch.tensor(float(speed)))

    def forward(self, state, control):
        inlet = control[:1]
        x = torch.cat(
            (self.speed.reshape(1) * 5 - 4, (inlet - self.speed) * 2)
        ).reshape(1, 2)
        modes = state[..., :-1]
        increment = features(modes, x, self.centers, self.width) @ self.weights
        modes = modes + increment * (control[-1:] / self.dt)
        accelerating = (inlet * 1000).clamp(0, 1) * (
            (0.97 * self.speed - inlet) * 1000
        ).clamp(0, 1)
        return torch.cat((modes, accelerating.reshape(1, 1)), dim=-1)


class ModalDecode(nn.Module):
    """@entry Decode the normalized modes into u/U, v/U, w/U and Cp."""

    def __init__(self, model, speed):
        super().__init__()
        self.register_buffer("basis", model["basis"].float())
        self.register_buffer(
            "acceleration_pressure", model["acceleration_pressure"].float()
        )
        self.register_buffer("scale", torch.tensor([speed, speed, speed, speed**2]))

    def forward(self, state):
        modes = state[..., :-1]
        field = (modes @ self.basis).reshape(*modes.shape[:-1], -1, 4)
        return (
            field * self.scale
            + state[..., -1:, None] * self.acceleration_pressure * self.scale[0]
        )


class ModalDiffusion(nn.Module):
    """Read the field at bound wet coordinates using the existing residual diffusion sampler."""

    def __init__(self, modal, case, denoiser, selected=None):
        super().__init__()
        from boundary_geometry import BoundaryGeometry
        from field_diffusion import spatial_noise_basis

        self.denoiser = denoiser
        xyz = case["volume_xyz"]
        selected = (
            torch.arange(len(xyz), device=xyz.device) if selected is None else selected
        )
        xyz = xyz[selected]
        self.register_buffer(
            "basis", modal["basis"].reshape(-1, len(case["volume_xyz"]), 4)[:, selected]
        )
        speed = case["conditions"][1]
        low, high = case["bounds"]
        boundary = BoundaryGeometry(case)
        surface = case["boundary_xyz"][case["load_mask"]]
        body_low, body_high = surface.amin(0), surface.amax(0)
        span = (body_high - body_low).clamp_min(0.15)
        self.register_buffer(
            "geometry",
            torch.cat(
                (
                    (xyz - low) / (high - low),
                    (xyz - (body_high + body_low) / 2) / span,
                    boundary.at(xyz),
                    boundary.at(xyz, "body"),
                ),
                dim=-1,
            ),
        )
        self.register_buffer("noise_basis", spatial_noise_basis(xyz, case["bounds"]))
        self.register_buffer(
            "pressure", modal["acceleration_pressure"][selected] * speed
        )
        self.register_buffer(
            "scale", torch.stack((speed, speed, speed, speed.square()))
        )

    def condition(self, states, selected=slice(None)):
        """Form the deterministic physical estimate and geometric conditioning for sampled observations."""
        modes = states[..., :-1]
        basis = self.basis[:, selected].movedim(0, -2)
        anchor = (modes.unsqueeze(-2) @ basis).squeeze(-2) * self.scale
        anchor = anchor + states[..., -1:] * self.pressure[selected]
        return torch.cat(
            (states, self.geometry[selected].expand(*states.shape[:-1], -1)), dim=-1
        ), anchor

    def forward(self, states, noise):
        # The workbench expands the same global state to every wet coordinate.
        # A single matrix multiply reads the full POD volume in this path.
        modes = states[:, 0, :-1]
        anchor = (modes @ self.basis.flatten(1)).reshape(-1, len(self.geometry), 4)
        pressure_on = states[:, :1, -1:]
        anchor = anchor * self.scale + pressure_on * self.pressure
        geometry = self.geometry.unsqueeze(0).expand(states.shape[0], -1, -1)
        condition = torch.cat((states, geometry), dim=-1)
        return self.denoiser.sample(condition, anchor, self.noise_basis @ noise)

"""Decode one bounded latent CFD frame with conditional diffusion in physical fields."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from trajectory_webgpu.export import Decoder

FORMAT = "ai-cfd-field-diffusion-v1"
NOISE_FREQUENCIES = (
    (3, 0, 0),
    (0, 3, 0),
    (0, 0, 1),
    (4, 3, 0),
    (5, -2, 2),
    (8, 6, -1),
    (11, 5, 1),
    (13, -11, 2),
)
NOISE_MODES = 2 * len(NOISE_FREQUENCIES)
ALPHA = (0.0, 0.45, 0.75, 0.93, 1.0)
DENOISE_STEPS = len(ALPHA) - 1
SAMPLER = "antithetic-ddim-mean-v1"
POINT_CONTEXT = 3 + 3 + 13 + 13


def spatial_noise_basis(xyz, bounds):
    """Evaluate a shared Gaussian field basis with unit marginal variance."""
    low, high = bounds
    unit_xyz = (xyz - low) / (high - low)
    phase = 2 * math.pi * (unit_xyz @ xyz.new_tensor(NOISE_FREQUENCIES).T)
    return torch.stack((phase.cos(), phase.sin()), dim=-1).flatten(-2) / math.sqrt(
        len(NOISE_FREQUENCIES)
    )


def seeded_noise_modes(seed):
    """Create the same float32 Gaussian modes as the WebGPU frontend."""
    if type(seed) is not int or not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("Expected an unsigned 32-bit physical decoder seed")
    state = seed
    mask = 0xFFFFFFFF

    def uniform():
        nonlocal state
        state = (state + 0x6D2B79F5) & mask
        mixed = ((state ^ (state >> 15)) * (state | 1)) & mask
        mixed ^= (mixed + (mixed ^ (mixed >> 7)) * (mixed | 61)) & mask
        return (mixed ^ (mixed >> 14)) / (mask + 1)

    values = []
    for _ in range(NOISE_MODES * 2):
        radius = math.sqrt(-2 * math.log(1 - uniform()))
        angle = 2 * math.pi * uniform()
        values.extend((radius * math.cos(angle), radius * math.sin(angle)))
    return torch.tensor(values, dtype=torch.float32).reshape(1, NOISE_MODES, 4)


class ConditionalFieldDiffusion(nn.Module):
    def __init__(self, width, hidden=96):
        super().__init__()
        self.config = {"width": width, "hidden": hidden}
        self.register_buffer(
            "schedule",
            torch.tensor([[alpha, math.sqrt(1 - alpha**2)] for alpha in ALPHA]),
        )
        self.register_buffer("residual_scale", torch.ones(4))
        self.register_buffer("anchor_scale", torch.tensor([1.0, 0.2, 0.08, 1.5]))
        self.condition_proj = nn.Linear(width + POINT_CONTEXT + 4, hidden)
        self.noise_proj = nn.Linear(4, hidden)
        self.time_proj = nn.Linear(2, hidden, bias=False)
        self.mid = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 4)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @classmethod
    def from_checkpoint(cls, path):
        """@entry Load a physical-field decoder and its frozen base fingerprint."""
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if checkpoint["format"] != FORMAT:
            raise ValueError(
                "Expected a single-frame physical-field diffusion checkpoint"
            )
        model = cls(**checkpoint["config"])
        model.load_state_dict(checkpoint["state"])
        model.base_sha256 = checkpoint["base_sha256"]
        return model.eval()

    def encode(self, condition, anchor):
        return self.condition_proj(
            torch.cat((condition, anchor / self.anchor_scale), dim=-1)
        )

    def forward(self, encoded, noisy, time):
        hidden = F.silu(encoded + self.noise_proj(noisy) + self.time_proj(time))
        return self.out(hidden + F.silu(self.mid(hidden)))

    def denoise(self, encoded, noise):
        residual = noise
        for step in range(DENOISE_STEPS):
            time = self.schedule[step]
            alpha, sigma = time.unbind()
            next_alpha, next_sigma = self.schedule[step + 1].unbind()
            v = self(encoded, residual, time)
            clean = alpha * residual - sigma * v
            epsilon = sigma * residual + alpha * v
            residual = next_alpha * clean + next_sigma * epsilon
        return residual

    def sample(self, condition, anchor, noise):
        """@entry Average the four-step fields from one noise draw and its negation."""
        encoded = self.encode(condition, anchor)
        paired_noise = torch.stack((noise, -noise), dim=0)
        residual = self.denoise(encoded, paired_noise).mean(dim=0)
        return anchor + self.residual_scale * residual


class BoundFieldDiffusion(nn.Module):
    """Bind the frozen readout and noise basis to the decoder's query coordinates."""

    def __init__(self, model, bound, xyz, denoiser):
        super().__init__()
        if bound.geometry_code is None or bound.use_invariant_readout:
            raise ValueError(
                "Field diffusion requires adaptive geometry and evolving pressure"
            )
        if model.config["width"] != denoiser.config["width"]:
            raise ValueError("Field decoder and frozen trajectory model widths differ")
        self.decoder = Decoder(model, bound, xyz)
        self.denoiser = denoiser
        low, high = bound.bounds
        body_low, body_high = bound.load_xyz.amin(0), bound.load_xyz.amax(0)
        span = (body_high - body_low).clamp_min(0.15)
        self.register_buffer(
            "point_context",
            torch.cat(
                (
                    (xyz - low) / (high - low),
                    (xyz - (body_low + body_high) / 2) / span,
                    bound.boundary.at(xyz),
                    bound.boundary.at(xyz, "body"),
                ),
                dim=-1,
            ),
        )
        self.register_buffer("noise_basis", spatial_noise_basis(xyz, bound.bounds))

    def conditions(self, states):
        hidden = self.decoder.hidden(states)
        features = self.decoder.feature_output(hidden)
        anchor = F.linear(
            features, self.decoder.output_weight, self.decoder.output_bias
        )
        fixed = self.point_context.expand(*features.shape[:-1], -1)
        return torch.cat((features, fixed), dim=-1), anchor

    def forward(self, states, noise):
        """@entry Decode a single frame from local states and [1,16,4] noise modes."""
        condition, anchor = self.conditions(states)
        return self.denoiser.sample(condition, anchor, self.noise_basis @ noise)

    def decode_state(self, state, noise):
        """@entry Interpolate one native lattice state and decode its physical field."""
        return self((self.decoder.dense @ state).unsqueeze(0), noise)[0]

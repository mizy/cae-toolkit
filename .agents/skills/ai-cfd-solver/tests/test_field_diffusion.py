"""Regression coverage for the single-frame field sampler and spatial draw."""

import hashlib
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from field_diffusion import (
    DENOISE_STEPS,
    POINT_CONTEXT,
    ConditionalFieldDiffusion,
    seeded_noise_modes,
    spatial_noise_basis,
)


def test_seeded_noise_keeps_a_joint_draw_on_reordered_coordinates():
    xyz = torch.tensor([[0.1, 0.2, 0.3], [0.10001, 0.2, 0.3], [0.6, 0.4, 0.8]])
    bounds = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    seed = seeded_noise_modes(42)
    basis = spatial_noise_basis(xyz, bounds)
    noise = basis @ seed
    torch.testing.assert_close(basis.square().sum(-1), torch.ones(len(xyz)))
    torch.testing.assert_close(noise[:, :1], noise[:, 1:2], atol=0.002, rtol=0)
    perm = torch.tensor([1, 2, 0])
    torch.testing.assert_close(
        spatial_noise_basis(xyz[perm], bounds) @ seed, noise[:, perm]
    )
    assert not torch.allclose(noise, basis @ seeded_noise_modes(43))
    assert hashlib.sha256(seed.numpy().astype("<f4").tobytes()).hexdigest() == (
        "c96f28cd07f3fa6a34e62cc062b8e31a5859187b308c46a22f8bdf4e369f329a"
    )
    with pytest.raises(ValueError, match="unsigned 32-bit"):
        seeded_noise_modes(-1)


def test_v_prediction_inverts_physical_residual_diffusion(monkeypatch):
    model = ConditionalFieldDiffusion(width=6, hidden=8)
    model.residual_scale.copy_(torch.tensor([0.15, 0.10, 0.03, 0.45]))
    condition = torch.zeros(1, 2, 6 + POINT_CONTEXT)
    anchor = torch.tensor([[[1.0, 0.4, 0.2, -0.7], [0.4, 0.3, 0.2, 0.1]]])
    target = torch.tensor([[[0.8, 0.1, 0.0, -1.1], [0.5, 0.1, 0.1, 0.2]]])
    clean = (target - anchor) / model.residual_scale
    timesteps = []

    def exact_velocity(_encoded, noisy, time):
        alpha, sigma = time
        timesteps.append(time)
        noise = (noisy - alpha * clean) / sigma
        return alpha * noise - sigma * clean

    monkeypatch.setattr(model, "forward", exact_velocity)
    result = model.sample(condition, anchor, seeded_noise_modes(42)[:, :2])

    torch.testing.assert_close(result, target)
    assert len(timesteps) == DENOISE_STEPS
    torch.testing.assert_close(torch.stack(timesteps), model.schedule[:-1])


def test_point_prediction_averages_both_fields_with_one_condition_encoding(monkeypatch):
    rng = torch.Generator().manual_seed(81)
    model = ConditionalFieldDiffusion(width=6, hidden=8)
    with torch.no_grad():
        model.out.weight.copy_(torch.randn(model.out.weight.shape, generator=rng))
    condition = torch.randn(3, 2, 6 + POINT_CONTEXT, generator=rng)
    anchor = torch.randn(3, 2, 4, generator=rng)
    noise = seeded_noise_modes(42)[:, :2, :].unsqueeze(1)
    original_encode = model.encode
    encoded = original_encode(condition, anchor)
    positive = anchor + model.residual_scale * model.denoise(encoded, noise)
    negative = anchor + model.residual_scale * model.denoise(encoded, -noise)
    encodings = []

    def tracked_encode(condition, anchor):
        encodings.append(True)
        return original_encode(condition, anchor)

    monkeypatch.setattr(model, "encode", tracked_encode)
    sampled = model.sample(condition, anchor, noise)

    assert len(encodings) == 1
    assert not torch.allclose(positive, negative)
    torch.testing.assert_close(sampled, (positive + negative) * 0.5)
    torch.testing.assert_close(sampled, model.sample(condition, anchor, -noise))

"""Regression checks for the independent steady-field diffusion branch."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mac.diffusion_steady import (
    SteadyDiffusionRefiner,
    geometry_context,
    surface_context,
)


def test_steady_correction_preserves_base_state_and_limits_delta():
    torch.manual_seed(9)
    side, width, rank = 4, 8, 2
    basis = torch.randn(rank, side**3 * width)
    basis /= basis.norm(dim=1, keepdim=True)
    surface = torch.randn(7, 10)
    state = torch.randn(side**3, width)
    geometry = torch.randn(side**3, width)
    a = torch.randn(4, width)
    b = torch.randn(4, width)
    condition_size = (
        rank
        + len(geometry_context(geometry, a, b))
        + len(surface_context(surface))
        + 5
        + 3
    )
    refiner = SteadyDiffusionRefiner(basis, condition_size, hidden=16, max_relative=0.2)
    conditions = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])
    upper = torch.tensor([2.4, 1.0, 0.2])
    original = state.clone()
    corrected = refiner.correct(
        state,
        geometry,
        a,
        b,
        surface,
        conditions,
        upper,
        torch.Generator().manual_seed(3),
    )

    torch.testing.assert_close(state, original)
    assert corrected.shape == state.shape
    assert corrected.isfinite().all()
    relative = (corrected - state).square().mean().sqrt() / state.square().mean().sqrt()
    assert relative <= 0.20001

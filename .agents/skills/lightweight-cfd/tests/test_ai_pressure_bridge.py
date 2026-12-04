"""Regression checks for the model/physics interface on small manufactured fields."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ai_pressure_bridge import ai_case, project_velocity, surface


def test_uniform_velocity_preserved_in_empty_channel():
    mask = np.zeros((4, 6), bool)
    psi, error = project_velocity(mask, np.tile([0.35, 0.0, 0.0], (mask.size, 1)), 0.1)
    np.testing.assert_allclose(np.diff(psi, axis=0) / 0.1, 0.35)
    np.testing.assert_allclose(np.diff(psi, axis=1), 0.0, atol=1e-14)
    assert error < 1e-14


def test_inexact_prediction_has_zero_normal_flux_and_divergence():
    mask = np.zeros((9, 13), bool)
    mask[2:5, 2:7] = True
    mask[6:8, 8:10] = True
    rng = np.random.default_rng(42)
    psi, _ = project_velocity(mask, rng.normal(size=((~mask).sum(), 3)), 0.01)
    u, v = np.diff(psi, axis=0) / 0.01, -np.diff(psi, axis=1) / 0.01
    np.testing.assert_allclose(np.diff(u, axis=1) + np.diff(v, axis=0), 0.0, atol=1e-14)
    for side in (u[:, :-1], u[:, 1:], v[:-1], v[1:]):
        assert np.all(side[mask] == 0.0)
    assert np.all(v[[0, -1]] == 0.0)
    xyz, n, tags, areas, loads = surface(mask, 8, 0.1, "no_slip")
    assert np.all(areas > 0) and len(xyz) == len(n) == len(tags)
    np.testing.assert_allclose(
        np.sum(n[loads] * areas[loads, None], axis=0), 0.0, atol=1e-10
    )


def test_forecast_requires_a_true_initial_frame_and_finite_input():
    with pytest.raises(ValueError, match="step zero"):
        ai_case({"run": {"case": {}}, "step": 12}, None, None, [0, 12], 1.0, 1.0)
    with pytest.raises(ValueError, match="finite velocity"):
        project_velocity(np.zeros((1, 1), bool), np.full((1, 3), np.nan), 1.0)

"""ONNX export checks for the steady diffusion correction path."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mac.diffusion_steady import (
    SteadyDiffusionRefiner,
    geometry_context,
    surface_context,
)
from mac.export_steady_diffusion_onnx import CorrectorGraph, export_graph


def test_exported_steady_correction_matches_pytorch(tmp_path):
    torch.manual_seed(19)
    side, width, rank = 2, 3, 2
    basis = torch.randn(rank, side**3 * width)
    basis /= basis.norm(dim=1, keepdim=True)
    surface = torch.randn(side**3, 10)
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
    refiner = SteadyDiffusionRefiner(
        basis,
        condition_size,
        hidden=8,
        max_relative=0.2,
    ).eval()
    inputs = {
        "state": torch.randn(side**3, width),
        "geometry": geometry,
        "a": a,
        "b": b,
        "surface": surface,
        "conditions": torch.tensor([1.4, 1.0, 0.0, 0.0, 0.0]),
        "upper": torch.tensor([2.4, 1.0, 0.2]),
    }
    expected = refiner.correct(
        **inputs,
        generator=torch.Generator().manual_seed(7),
    )
    noise = torch.randn(rank, generator=torch.Generator().manual_seed(7))
    traced = CorrectorGraph(refiner).eval()(**inputs, initial_noise=noise)
    torch.testing.assert_close(traced, expected)

    output = tmp_path / "corrector.onnx"

    details = export_graph(refiner, side, width, output, seed=11)

    assert output.is_file()
    assert details["verification"]["allclose_atol_1e-5_rtol_1e-5"]
    assert details["verification"]["max_abs_error"] <= 1e-5
    assert len(details["input_noise_values"]) == rank

"""Check the browser decoder's case binding and same-noise CPU parity."""

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from case_data import create_channel, write_npz
from field_diffusion import FORMAT as WEIGHTS_FORMAT
from field_diffusion import ConditionalFieldDiffusion
from latent_solver import LatentSolver
from trajectory_webgpu.export import export, file_digest
from trajectory_webgpu.export_field_diffusion import (
    FORMAT,
    NOISE_FORMAT,
    export_checkpoint,
)


def test_onnx_diffusion_export_binds_cases_and_preserves_base_bundles(tmp_path):
    torch.manual_seed(31)
    width = 12
    model = LatentSolver(width=width, side=4, layers=1, heads=3, adaptive_geometry=True)
    base = tmp_path / "base.pt"
    torch.save(
        {
            "format": "ai-cfd-model-v3",
            "config": model.config,
            "state": model.state_dict(),
            "supervised": {"volume": torch.ones(4, dtype=torch.bool)},
        },
        base,
    )
    denoiser = ConditionalFieldDiffusion(width=width, hidden=8)
    with torch.no_grad():
        denoiser.out.weight.normal_(std=0.1)
    weights = tmp_path / "diffusion.pt"
    torch.save(
        {
            "format": WEIGHTS_FORMAT,
            "config": denoiser.config,
            "state": denoiser.state_dict(),
            "base_sha256": file_digest(base),
        },
        weights,
    )

    bindings = []
    for name, points in (("whole", 12), ("subset", 10)):
        case = tmp_path / (name + ".npz")
        create_channel(case)
        with np.load(case) as archive:
            arrays = dict(archive)
        arrays.update(
            voxel_origin=np.zeros(3),
            voxel_shape=np.full(3, 2),
            voxel_pitch=0.5,
            voxel_ratio=2,
            voxel_tolerance=0.1,
            voxel_coarse=np.linspace(0, 1, 8 * 13).reshape(8, 13),
            voxel_parents=np.array([1, 5]),
            voxel_fine=np.linspace(1, 0, 2 * 8 * 13).reshape(2, 8, 13),
            volume_xyz=arrays["volume_xyz"][::-4][:points],
            volume=arrays["volume"][:, ::-4][:, :points],
        )
        write_npz(case, **arrays)
        bundle = tmp_path / name
        export(base, case, bundle, viewer_only=True)
        bindings.append((case, bundle))

    output = tmp_path / "physical"
    original = {
        path: file_digest(path) for _, bundle in bindings for path in bundle.iterdir()
    }
    reports = export_checkpoint(base, weights, output, bindings, seed=11)
    assert {
        path: file_digest(path) for _, bundle in bindings for path in bundle.iterdir()
    } == original
    assert reports["whole"]["sha256"] != reports["subset"]["sha256"]
    for case, bundle in bindings:
        overlay = output / bundle.name
        report = json.loads((overlay / "decoder.json").read_text())
        graph = overlay / report["model"]
        assert report == reports[bundle.name]
        assert report["format"] == FORMAT
        assert report["sha256"] == file_digest(graph)
        assert report["weights_sha256"] == file_digest(weights)
        assert report["case_sha256"] == file_digest(case)
        assert report["checkpoint_sha256"] == file_digest(base)
        assert report["noise"] == NOISE_FORMAT
        assert report["noise_shape"] == [1, 16, 4]
        assert report["sampler"] == "antithetic-ddim-mean-v1"
        assert report["noise_draws"] == 2
        assert report["denoise_steps_per_draw"] == 4
        assert report["physical_frames_per_decode"] == 1
        assert report["verification"]["frames"] == [0, 1, 5]
        assert report["verification"]["seeds"] == [11, 12]
        assert report["verification"]["max_abs_error"] < 2e-5
        assert report["verification"]["max_abs_field_difference_between_seeds"] > 0
        assert (
            report["verification"]["max_abs_field_difference_with_negated_noise"] < 2e-5
        )
        net = onnx.load(graph).graph
        assert [item.name for item in net.input] == ["states", "noise"]
        assert [item.name for item in net.output] == ["volume"]
        assert [dim.dim_value for dim in net.input[0].type.tensor_type.shape.dim] == [
            1,
            report["points"],
            width,
        ]
        assert [dim.dim_value for dim in net.input[1].type.tensor_type.shape.dim] == [
            1,
            16,
            4,
        ]

    whole_case, whole_bundle = bindings[0]
    subset_bundle = bindings[1][1]
    with pytest.raises(ValueError, match="Case or checkpoint does not match"):
        export_checkpoint(base, weights, output, [(whole_case, subset_bundle)])
    with pytest.raises(ValueError, match="separate, unique overlay directories"):
        export_checkpoint(base, weights, tmp_path, [(whole_case, whole_bundle)])
    assert file_digest(output / "whole" / "decoder.onnx") == reports["whole"]["sha256"]

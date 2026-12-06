"""Ensure a bound trajectory export retains the full autoregressive field."""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from case_data import create_channel, write_npz
from latent_solver import LatentSolver
from trajectory_webgpu.export import export


@pytest.mark.parametrize("latent_limit", [None, 0.15])
def test_adaptive_trajectory_export_keeps_step_controls_and_volume_queries(tmp_path, latent_limit):
    torch.manual_seed(31)
    case_path = tmp_path / "case.npz"
    create_channel(case_path)
    with np.load(case_path) as archive:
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
        controls=arrays["controls"].copy(),
    )
    arrays["controls"][:, 0] = np.linspace(0.2, 1, len(arrays["controls"]))
    arrays.pop("time_invariant_cp_cl", None)
    write_npz(case_path, **arrays)
    model = LatentSolver(
        width=12, side=4, layers=2, heads=3, rank=4, adaptive_geometry=True,
        latent_rms_limit=latent_limit,
    )
    weights = tmp_path / "model.pt"
    torch.save(
        {
            "format": "ai-cfd-model-v3",
            "config": model.config,
            "state": model.state_dict(),
            "supervised": {"volume": torch.ones(4, dtype=torch.bool)},
        },
        weights,
    )
    output = tmp_path / "bundle"
    export(weights, case_path, output)
    info = json.loads((output / "manifest.json").read_text())
    assert "decoder_single.onnx" not in info["sha256"]
    assert not (output / "decoder_single.onnx").exists()
    frames, sites, width, points = (
        info[key] for key in ("frames", "sites", "width", "points")
    )
    recorded = np.fromfile(output / "input.f32", "<f4")
    initial = recorded[: sites * width].reshape(sites, width)
    controls = recorded[sites * width :].reshape(frames - 1, 6)
    np.testing.assert_allclose(controls[:, 0], arrays["controls"][:, 0])
    reference = np.fromfile(output / "reference.f32", "<f4").reshape(frames, points, 4)
    indices = np.fromfile(output / "indices.i32", "<i4").reshape(points, -1)
    fractions = np.fromfile(output / "fractions.f32", "<f4").reshape(indices.shape)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1

    def session(name):
        return ort.InferenceSession(
            str(output / name), settings, providers=["CPUExecutionProvider"]
        )

    for name in ("step.onnx", "step_compact.onnx", "step_fused.onnx"):
        step = session(name)
        states = [initial]
        for control in controls:
            (state,) = step.run(None, {"state": states[-1], "control": control})
            if latent_limit:
                assert np.sqrt(np.mean(state**2)) <= latent_limit + 1e-6
            states.append(state)
        states = np.stack(states)
        local = (states[:, indices] * fractions[None, ..., None]).sum(axis=2)
        for decoder, data in (
            ("decoder_all.onnx", states),
            ("decoder_local_all.onnx", local),
            ("decoder_folded.onnx", local),
        ):
            (field,) = session(decoder).run(None, {"states": data})
            np.testing.assert_allclose(field, reference, rtol=1e-4, atol=1e-5)

        if name == "step.onnx":
            single = session("decoder.onnx")
            for frame in (0, 1, frames - 1):
                (field,) = single.run(None, {"states": states[frame : frame + 1]})
                np.testing.assert_allclose(
                    field[0], reference[frame], rtol=1e-4, atol=1e-5
                )

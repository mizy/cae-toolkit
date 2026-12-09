"""Bind a trained VOF surrogate to a declared initial field and preview interval."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trajectory_webgpu.export import save_graph
from vof_surrogate import CHANNELS, VofStep, decoder_basis, digest, encode


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


@torch.inference_mode()
def export_vof(checkpoint, initial_path, bundle, readouts):
    """@entry Export only the starting condition, transition and coordinate readout."""
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if weights["format"] != "ai-cfd-vof-v1" or weights["channels"] != list(CHANNELS):
        raise ValueError("Expected a water–air field checkpoint")
    with np.load(initial_path, allow_pickle=False) as archive:
        grid, wet, times, size, field = [
            archive[key] for key in ("grid", "wet", "times", "size", "initial")
        ]
        setting = float(archive["setting"])
        name, label = str(archive["name"]), str(archive["initial_label"])
        gas = bool(archive["show_gas_pockets"])
    np.testing.assert_array_equal(weights["grid"], grid)
    np.testing.assert_array_equal(weights["wet"], wet)
    if (
        field.shape != (len(wet), len(CHANNELS))
        or not np.isfinite(field).all()
        or len(times) < 2
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
        or not min(weights["train_settings"])
        <= setting
        <= max(weights["train_settings"])
    ):
        raise ValueError(
            "Expected a finite initial field, time axis and interpolated case setting"
        )
    np.testing.assert_allclose(
        np.diff(times), float(weights["dt"]), rtol=1e-5, atol=1e-8
    )
    inputs = torch.zeros((len(times) - 1, 6))
    inputs[:, -1] = torch.from_numpy(np.diff(times))
    state = encode(weights, torch.as_tensor(field, dtype=torch.float32), setting)
    basis = decoder_basis(weights)
    overlay = readouts / bundle.name
    bundle.mkdir(parents=True, exist_ok=True)
    overlay.mkdir(parents=True, exist_ok=True)
    step_path = bundle / "step.onnx"
    save_graph(
        VofStep(weights),
        (state[None], inputs[0]),
        ["state", "control"],
        ["next_state"],
        step_path,
    )
    onnx.checker.check_model(str(step_path))
    wet.astype("<u4").tofile(bundle / "wet-indices.u32")
    torch.cat((state, inputs.flatten())).numpy().astype("<f4").tofile(
        bundle / "input.f32"
    )
    basis.numpy().astype("<f4").tofile(overlay / "basis.f32")
    identity = {
        "points": len(wet),
        "width": state.numel(),
        "checkpoint_sha256": digest(checkpoint),
        "case_sha256": digest(initial_path),
    }
    write_json(
        bundle / "manifest.json",
        {
            **identity,
            "format": "ai-cfd-bound-trajectory-webgpu-v1",
            "sites": 1,
            "corners": 1,
            "frames": len(times),
            "channels": list(CHANNELS),
            "sha256": {
                name: digest(bundle / name) for name in ("input.f32", "step.onnx")
            },
        },
    )
    write_json(
        bundle / "view.json",
        {
            "name": name,
            "initial_label": label,
            "phase_model": "water-air",
            "model_label": "非稳态 · 水气体积分数、速度和压力 · WebGPU",
            "max_preview_steps": len(inputs),
            "show_gas_pockets": gas,
            "dims": grid.tolist(),
            "origin_m": [0, 0, 0],
            "spacing_m": (size / grid).tolist(),
            "velocity_scale_m_s": 1.0,
            "times_s": times.tolist(),
        },
    )
    write_json(
        overlay / "decoder.json",
        {
            **identity,
            "format": "ai-cfd-global-coordinate-decoder-v1",
            "model": "basis.f32",
            "sha256": digest(overlay / "basis.f32"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "initial", "bundle", "readouts"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    export_vof(args.checkpoint, args.initial, args.bundle, args.readouts)


if __name__ == "__main__":
    main()

"""Export a bound cylinder trajectory and its physical decoder for the 3D workbench."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_data import CHANNELS, read_case
from cylinder_wake.model import (
    FORMAT as MODAL_FORMAT,
)
from cylinder_wake.model import (
    ModalDiffusion,
    ModalStep,
    ModalVolume,
    geometry_fingerprint,
)
from field_diffusion import (
    DENOISE_STEPS,
    SAMPLER,
    ConditionalFieldDiffusion,
    seeded_noise_modes,
)
from trajectory_webgpu.export import file_digest, save_graph
from trajectory_webgpu.export_field_diffusion import FORMAT, NOISE_FORMAT, NOISE_SHAPE


def write_manifest(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def export_case(checkpoint, weights, source, bundle, overlays):
    """@entry Bind compatible, label-free circular-cylinder inputs for WebGPU."""
    case_path = source / "field-case.npz"
    case = read_case(case_path)
    if any(name in case or f"mean_{name}" in case for name in CHANNELS):
        raise ValueError("Export requires the cylinder case without CFD labels")
    model = torch.load(checkpoint, weights_only=True, map_location="cpu")
    checksum = file_digest(checkpoint)
    if model["format"] != MODAL_FORMAT or model[
        "geometry_sha256"
    ] != geometry_fingerprint(case_path):
        raise ValueError("Expected the trained finite-span cylinder and fluid grid")
    decoder = ConditionalFieldDiffusion.from_checkpoint(weights) if weights else None
    if decoder is not None and decoder.base_sha256 != checksum:
        raise ValueError("Diffusion weights do not match the cylinder dynamics")
    speed = float(case["conditions"][1])
    initial = case.get("initial_uniform", case.get("initial_values"))
    dt = case["times"].diff()
    controls = case["controls"]
    if (
        not 0.8 - 1e-6 <= speed <= 1.2 + 1e-6
        or not torch.all(initial == 0)
        or not torch.all(controls[:, 1:] == 0)
        or not torch.allclose(
            case["conditions"][[0, 2, 3, 4]], torch.tensor([5.164786, 0.0, 0.0, 0.0])
        )
        or not torch.allclose(dt, model["dt"].expand_as(dt), atol=2e-6, rtol=0)
        or len(controls) < 8
        or not torch.allclose(controls[-1, 0], torch.as_tensor(speed))
    ):
        raise ValueError(
            "Expected start from rest, a 0.02 s step and an inlet of 0.8–1.2 m/s"
        )
    # Require the same physical startup ramp used to fit the pressure response.
    observed = controls[:, 0] / speed
    expected = observed.new_tensor(
        [0.075, 0.20833333, 0.34166667, 0.475, 0.60833333, 0.7416667, 0.875, 0.9875]
    )
    profile = model.get("inlet_profile", expected)
    torch.testing.assert_close(observed[:8], profile[:8], atol=2e-6, rtol=0)
    torch.testing.assert_close(
        observed[8:], torch.ones_like(observed[8:]), atol=2e-6, rtol=0
    )
    input_steps = torch.cat((controls, dt[:, None]), dim=-1)
    width = len(model["basis"]) + 1
    points = len(case["volume_xyz"])
    state = torch.zeros(1, width)
    overlay = overlays / bundle.name
    bundle.mkdir(parents=True, exist_ok=True)
    overlay.mkdir(parents=True, exist_ok=True)
    step_graph = bundle / "step.onnx"
    save_graph(
        ModalStep(model, speed),
        (state, input_steps[0]),
        ["state", "control"],
        ["next_state"],
        step_graph,
    )
    live_assets = ["step.onnx", "input.f32"]
    onnx.checker.check_model(str(step_graph))
    if decoder is None:
        decoder_file = overlay / "basis.f32"
        ModalVolume(model, speed).basis.numpy().astype("<f4").tofile(decoder_file)
        readout = {"format": "ai-cfd-global-coordinate-decoder-v1"}
    else:
        decoder_file = overlay / "decoder.onnx"
        save_graph(
            ModalDiffusion(model, case, decoder),
            (state[None].expand(1, points, width), seeded_noise_modes(42)),
            ["states", "noise"],
            ["volume"],
            decoder_file,
        )
        onnx.checker.check_model(str(decoder_file))
        np.zeros(points, dtype="<i4").tofile(bundle / "indices.i32")
        np.ones(points, dtype="<f4").tofile(bundle / "fractions.f32")
        live_assets.extend(["indices.i32", "fractions.f32"])
        readout = {
            "format": FORMAT,
            "weights_sha256": file_digest(weights),
            "seed": 42,
            "noise": NOISE_FORMAT,
            "noise_shape": NOISE_SHAPE,
            "sampler": SAMPLER,
            "denoise_steps_per_draw": DENOISE_STEPS,
        }
    torch.cat((state.flatten(), input_steps.flatten())).numpy().astype("<f4").tofile(
        bundle / "input.f32"
    )
    for name in ("view.json", "wet-indices.u32"):
        shutil.copyfile(source / name, bundle / name)
    identity = {
        "points": points,
        "width": width,
        "checkpoint_sha256": checksum,
        "case_sha256": file_digest(case_path),
    }
    write_manifest(
        bundle / "manifest.json",
        dict(
            format="ai-cfd-bound-trajectory-webgpu-v1",
            frames=len(input_steps) + 1,
            sites=1,
            corners=1,
            **identity,
            channels=["u/U", "v/U", "w/U", "Cp"],
            config={"modal_rank": width - 1},
            sha256={name: file_digest(bundle / name) for name in live_assets},
        ),
    )
    write_manifest(
        overlay / "decoder.json",
        dict(
            **readout,
            model=decoder_file.name,
            sha256=file_digest(decoder_file),
            **identity,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("diffusion_weights", type=Path, nargs="?")
    parser.add_argument("input_folder", type=Path)
    parser.add_argument("bundle_folder", type=Path)
    parser.add_argument("decoder_root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    export_case(
        args.checkpoint,
        args.diffusion_weights,
        args.input_folder,
        args.bundle_folder,
        args.decoder_root,
    )


if __name__ == "__main__":
    main()

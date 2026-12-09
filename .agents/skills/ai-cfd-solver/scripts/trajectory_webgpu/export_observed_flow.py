"""Export an observed-flow checkpoint to the existing workbench's global field runtime."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_data import read_case
from latent_solver import LatentSolver
from trajectory_webgpu.export import file_digest, save_graph


class ObservedStep(nn.Module):
    """The initial entry is constant; the following entries are the independent modes."""

    def __init__(self, observed):
        super().__init__()
        self.observed = observed
        self.rank = observed.mode_scale.numel()

    def forward(self, state, control):
        modes = state[..., 1 : 1 + self.rank]
        return self.observed.readout_terms(self.observed.next_modes(modes, control[-1]))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


@torch.inference_mode()
def export_observed(checkpoint, case_path, grid, bundle, overlays, time_scale):
    """@entry Export one warm-start case and bind its query lattice to the trained decoder."""
    model = LatentSolver.from_checkpoint(checkpoint)
    observed = model.observed_flow
    if observed is None or not model.supervised["volume"].all():
        raise ValueError("Expected a trained observed-flow volume checkpoint")
    case = read_case(case_path)
    bound = model.bind(case)
    controls, intervals = case["controls"], case["times"].diff()
    if not len(controls) or not torch.allclose(
        controls, observed.control.expand_as(controls), atol=1e-6, rtol=1e-5
    ):
        raise ValueError("Export requires the trained constant controls")
    xyz = case["volume_xyz"]
    view = json.loads((grid / "view.json").read_text())
    wet_file = grid / "wet-indices.u32"
    wet = np.fromfile(wet_file, "<u4")
    if len(wet) != len(xyz) or file_digest(wet_file) != view["wet_indices_sha256"]:
        raise ValueError("Query cells do not match the supplied grid")
    indices = np.stack(np.unravel_index(wet, view["dims"][::-1])[::-1], axis=-1)
    centers = np.asarray(view["origin_m"]) + (indices + 0.5) * view["spacing_m"]
    np.testing.assert_allclose(
        xyz.numpy() * time_scale * view["velocity_scale_m_s"],
        centers,
        atol=1e-7,
        rtol=0,
    )
    view.update(
        name="圆柱绕流 · 修复后 C 档",
        model_label="修复后 C 档 · 真值起步 · WebGPU",
        times_s=(case["times"].double() * time_scale).tolist(),
    )
    state = bound.start((case["initial_xyz"], case["initial_values"])).z
    coefficients = observed.readout_terms(observed.modes(state))[None]
    coordinates = observed.coordinate_features(
        xyz, bound.bounds, bound.boundary.at(xyz)
    )
    weights = observed.readout_weights(coordinates).transpose(0, 1).contiguous()
    internal = torch.cat((controls, intervals[:, None]), dim=1)

    bundle.mkdir(parents=True, exist_ok=True)
    overlay = overlays / bundle.name
    overlay.mkdir(parents=True, exist_ok=True)
    save_graph(
        ObservedStep(observed),
        (coefficients, internal[0]),
        ["state", "control"],
        ["next_state"],
        bundle / "step.onnx",
    )
    onnx.checker.check_model(str(bundle / "step.onnx"))
    torch.cat((coefficients.flatten(), internal.flatten())).numpy().astype(
        "<f4"
    ).tofile(bundle / "input.f32")
    (bundle / "wet-indices.u32").write_bytes(wet_file.read_bytes())
    weights.numpy().astype("<f4").tofile(overlay / "basis.f32")
    write_json(bundle / "view.json", view)
    identity = {
        "points": len(xyz),
        "width": coefficients.shape[-1],
        "checkpoint_sha256": file_digest(checkpoint),
        "case_sha256": file_digest(case_path),
    }
    write_json(
        bundle / "manifest.json",
        {
            **identity,
            "format": "ai-cfd-bound-trajectory-webgpu-v1",
            "sites": 1,
            "corners": 1,
            "frames": len(case["times"]),
            "channels": ["u/U", "v/U", "w/U", "Cp"],
            "sha256": {
                name: file_digest(bundle / name) for name in ("input.f32", "step.onnx")
            },
        },
    )
    write_json(
        overlay / "decoder.json",
        {
            **identity,
            "format": "ai-cfd-global-coordinate-decoder-v1",
            "model": "basis.f32",
            "sha256": file_digest(overlay / "basis.f32"),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "case", "grid", "bundle", "overlays"):
        parser.add_argument(name, type=Path)
    parser.add_argument(
        "--time-scale", type=float, required=True, help="Seconds per case time unit"
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    export_observed(
        args.checkpoint,
        args.case,
        args.grid,
        args.bundle,
        args.overlays,
        args.time_scale,
    )


if __name__ == "__main__":
    main()

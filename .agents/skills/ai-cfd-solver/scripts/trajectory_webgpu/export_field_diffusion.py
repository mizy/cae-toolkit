"""Bind and verify single-frame physical diffusion overlays for the workbench."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_data import read_case
from field_diffusion import (
    DENOISE_STEPS,
    NOISE_MODES,
    SAMPLER,
    BoundFieldDiffusion,
    ConditionalFieldDiffusion,
)
from latent_solver import LatentSolver
from trajectory_webgpu.export import file_digest, save_graph

FORMAT = "ai-cfd-physical-diffusion-decoder-v1"
NOISE_FORMAT = "fourier-coefficients-mulberry32-box-muller-v1"
NOISE_SHAPE = (1, NOISE_MODES, 4)
ATOL = RTOL = 2e-5


def verification_noise(seed):
    # Use the browser sampler itself to verify the deployed noise contract.
    seeds = (seed, (seed + 1) % (1 << 32))
    runtime = Path(__file__).resolve().with_name("runtime.mjs")
    script = """
import { pathToFileURL } from 'node:url';
const [runtime, ...seeds] = process.argv.slice(1);
const { physicalNoiseCoefficients } = await import(pathToFileURL(runtime));
console.log(JSON.stringify(seeds.map(seed => Array.from(physicalNoiseCoefficients(Number(seed))))));
"""
    coefficients = json.loads(
        subprocess.check_output(
            [
                "node",
                "--input-type=module",
                "-e",
                script,
                str(runtime),
                *map(str, seeds),
            ]
        )
    )
    return {
        seed: torch.tensor(values, dtype=torch.float32).reshape(NOISE_SHAPE)
        for seed, values in zip(seeds, coefficients, strict=True)
    }


def load_stencil(bundle, manifest, model, bound, xyz):
    files = {"indices.i32": "<i4", "fractions.f32": "<f4"}
    shape = (manifest["points"], manifest["corners"])
    arrays = []
    for filename, dtype in files.items():
        path = bundle / filename
        if file_digest(path) != manifest["sha256"][filename]:
            raise ValueError(f"Coordinate stencil checksum mismatch: {path}")
        arrays.append(torch.from_numpy(np.fromfile(path, dtype=dtype).reshape(shape)))
    indices, fractions = arrays
    expected_indices, expected_fractions = model.stencil(xyz, bound.bounds)
    if not torch.equal(indices, expected_indices) or not torch.equal(
        fractions, expected_fractions
    ):
        raise ValueError(f"Coordinate stencil does not match {bundle}")
    return indices.long(), fractions


def local_frames(case, bound, indices, fractions):
    initial = case.get("initial_uniform")
    if initial is None:
        initial = (case["initial_xyz"], case["initial_values"])
    frame = bound.start(initial)
    intervals = case["times"].diff()
    checkpoints = {0, 1, len(intervals)}
    for step in range(len(intervals) + 1):
        if step in checkpoints:
            yield step, (frame.z[indices] * fractions[..., None]).sum(1)[None]
        if step < len(intervals):
            frame = frame.step(intervals[step], case["controls"][step])


def verify_graph(graph, decoder, frames, draws):
    onnx.checker.check_model(graph)
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    session = ort.InferenceSession(graph, settings, providers=["CPUExecutionProvider"])
    channel_error = torch.zeros(4)
    verified_frames = []
    seed_spread = 0.0
    sign_error = 0.0
    negated_noise = -next(iter(draws.values())).numpy()
    for step, states in frames:
        seed_outputs = []
        for noise in draws.values():
            expected = decoder(states, noise)
            (actual,) = session.run(
                ["volume"], {"states": states.numpy(), "noise": noise.numpy()}
            )
            actual = torch.from_numpy(actual)
            if not torch.isfinite(actual).all():
                raise ValueError(f"Non-finite decoded volume at frame {step}")
            torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
            channel_error = channel_error.maximum(
                (actual - expected).abs().amax((0, 1))
            )
            seed_outputs.append(actual)
        seed_spread = max(
            seed_spread, (seed_outputs[0] - seed_outputs[1]).abs().max().item()
        )
        (negated,) = session.run(
            ["volume"], {"states": states.numpy(), "noise": negated_noise}
        )
        negated = torch.from_numpy(negated)
        torch.testing.assert_close(negated, seed_outputs[0], atol=ATOL, rtol=RTOL)
        sign_error = max(sign_error, (negated - seed_outputs[0]).abs().max().item())
        verified_frames.append(step)
    return {
        "provider": session.get_providers()[0],
        "frames": verified_frames,
        "seeds": list(draws),
        "atol": ATOL,
        "rtol": RTOL,
        "max_abs_error": channel_error.max().item(),
        "max_abs_error_by_channel": channel_error.tolist(),
        "max_abs_field_difference_between_seeds": seed_spread,
        "max_abs_field_difference_with_negated_noise": sign_error,
    }


@torch.inference_mode()
def export_checkpoint(base, checkpoint, output, bindings, seed=42):
    """@entry Publish case-bound graphs once their CPU parity checks pass."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must fit an unsigned 32-bit integer")
    if not bindings:
        raise ValueError("Provide a case and its bound bundle")
    base_digest = file_digest(base)
    denoiser = ConditionalFieldDiffusion.from_checkpoint(checkpoint)
    if denoiser.base_sha256 != base_digest:
        raise ValueError(
            "Physical decoder was trained with a different trajectory checkpoint"
        )
    weights_digest = file_digest(checkpoint)
    model = LatentSolver.from_checkpoint(base).requires_grad_(False)
    if not model.supervised["volume"].all():
        raise ValueError(
            "The trajectory checkpoint must supervise all four volume outputs"
        )

    draws = verification_noise(seed)
    reports = {}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        for case_path, bundle in bindings:
            name = bundle.name
            if name in reports or (output / name).resolve() == bundle.resolve():
                raise ValueError(
                    f"Use separate, unique overlay directories for {bundle}"
                )
            manifest = json.loads((bundle / "manifest.json").read_text())
            case_digest = file_digest(case_path)
            if (
                manifest["format"] != "ai-cfd-bound-trajectory-webgpu-v1"
                or manifest["checkpoint_sha256"] != base_digest
                or manifest["case_sha256"] != case_digest
            ):
                raise ValueError(f"Case or checkpoint does not match {bundle}")
            case = read_case(case_path)
            bound = model.bind(case)
            xyz = case["volume_xyz"]
            points, width = len(xyz), model.config["width"]
            if (
                bound.geometry_code is None
                or bound.use_invariant_readout
                or points < 1
                or len(case["times"]) < 2
                or (points, width, model.side**3, len(case["times"]))
                != tuple(
                    manifest[key] for key in ("points", "width", "sites", "frames")
                )
            ):
                raise ValueError(f"Adaptive volume shape does not match {bundle}")
            indices, fractions = load_stencil(bundle, manifest, model, bound, xyz)
            decoder = BoundFieldDiffusion(model, bound, xyz, denoiser).eval()
            stage = Path(directory) / name
            stage.mkdir()
            graph = stage / "decoder.onnx"
            save_graph(
                decoder,
                (torch.zeros(1, points, width), draws[seed]),
                ["states", "noise"],
                ["volume"],
                graph,
            )
            verification = verify_graph(
                graph, decoder, local_frames(case, bound, indices, fractions), draws
            )
            report = {
                "format": FORMAT,
                "model": graph.name,
                "sha256": file_digest(graph),
                "checkpoint_sha256": base_digest,
                "case_sha256": case_digest,
                "weights_sha256": weights_digest,
                "points": points,
                "width": width,
                "seed": seed,
                "noise": NOISE_FORMAT,
                "noise_shape": list(NOISE_SHAPE),
                "sampler": SAMPLER,
                "noise_draws": 2,  # One seeded draw and its negation.
                "denoise_steps_per_draw": DENOISE_STEPS,
                "physical_frames_per_decode": 1,
                "verification": verification,
            }
            reports[name] = report
            (stage / "decoder.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
        for name in reports:
            destination = output / name
            destination.mkdir(exist_ok=True)
            for path in (Path(directory) / name).iterdir():
                path.replace(destination / path.name)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--case",
        type=Path,
        nargs=2,
        action="append",
        required=True,
        metavar=("CASE", "BUNDLE"),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(2)
    reports = export_checkpoint(
        args.base, args.checkpoint, args.output, args.case, args.seed
    )
    print(
        json.dumps({name: report["verification"] for name, report in reports.items()})
    )


if __name__ == "__main__":
    main()

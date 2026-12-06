"""Export the complete steady diffusion correction as a browser-loadable ONNX graph."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mac.diffusion_steady import (
    FORMAT,
    SIGNAL_POWER,
    load_refiner,
)

EXPORT_FORMAT = "ai-cfd-mac-steady-diffusion-onnx-v1"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CorrectorGraph(nn.Module):
    """Trace the two-level velocity diffusion parameterization as one graph."""

    def __init__(self, refiner):
        super().__init__()
        self.refiner = refiner

    def forward(
        self,
        state,
        geometry,
        a,
        b,
        surface,
        conditions,
        upper,
        initial_noise,
    ):
        context = self.refiner.context(
            state,
            geometry,
            a,
            b,
            surface,
            conditions,
            upper,
        )
        noisy = initial_noise
        for level, next_level in zip(
            SIGNAL_POWER,
            (*SIGNAL_POWER[1:], 1.0),
            strict=True,
        ):
            power = context.new_tensor(level)
            signal = power.sqrt()
            sigma = (1 - power).sqrt()
            velocity = self.refiner(noisy[None], context[None], power)[0]
            clean = signal * noisy - sigma * velocity
            estimated_noise = sigma * noisy + signal * velocity
            noisy = (
                next_level**0.5 * clean
                + (1 - next_level) ** 0.5 * estimated_noise
            )
        delta = (
            (noisy.clamp(-3, 3) * self.refiner.scale)[None, :]
            @ self.refiner.basis
        )[0]
        delta = delta.reshape_as(state)
        limit = self.refiner.max_relative * state.square().mean().sqrt()
        delta = delta * (
            limit / delta.square().mean().sqrt().clamp_min(1e-8)
        ).clamp(max=1.0)
        return state + delta


def reference_inputs(side, width, rank, seed):
    generator = torch.Generator().manual_seed(seed)
    noise_generator = torch.Generator().manual_seed(seed)
    return {
        "state": torch.randn(side**3, width, generator=generator) * 0.2,
        "geometry": torch.randn(side**3, width, generator=generator) * 0.2,
        "a": torch.randn(4, width, generator=generator) * 0.2,
        "b": torch.randn(4, width, generator=generator) * 0.2,
        "surface": torch.randn(side**3, 10, generator=generator) * 0.2,
        "conditions": torch.tensor([1.4, 1.0, 0.0, 0.0, 0.0]),
        "upper": torch.tensor([2.4, 1.0, 0.2]),
        # The evaluator creates this tensor from a fresh generator seeded by the
        # report seed, before any other random draw is made.
        "initial_noise": torch.randn(rank, generator=noise_generator),
    }


def verify_graph(graph, inputs, reference):
    session = ort.InferenceSession(
        graph,
        providers=["CPUExecutionProvider"],
    )
    actual = session.run(
        ["corrected_state"],
        {name: value.numpy() for name, value in inputs.items()},
    )[0]
    expected = reference.numpy()
    absolute = np.abs(actual - expected)
    denominator = np.linalg.norm(expected)
    return {
        "max_abs_error": float(absolute.max()),
        "mean_abs_error": float(absolute.mean()),
        "relative_l2_error": float(np.linalg.norm(actual - expected) / denominator),
        "allclose_atol_1e-5_rtol_1e-5": bool(
            np.allclose(actual, expected, atol=1e-5, rtol=1e-5)
        ),
    }


def split_webgpu_concat_nodes(model, max_inputs=7):
    """Keep WebGPU input plus output storage buffers within the common limit."""
    nodes = []
    suffix = 0
    changed = 0
    for node in model.graph.node:
        if node.op_type != "Concat" or len(node.input) <= max_inputs:
            nodes.append(node)
            continue
        remaining = list(node.input)
        while len(remaining) > max_inputs:
            part = f"{node.output[0]}.webgpu_part_{suffix}"
            suffix += 1
            nodes.append(
                onnx.helper.make_node(
                    "Concat",
                    remaining[:max_inputs],
                    [part],
                    name=f"{node.name}.webgpu_part",
                    axis=next(
                        attribute.i
                        for attribute in node.attribute
                        if attribute.name == "axis"
                    ),
                )
            )
            remaining = [part, *remaining[max_inputs:]]
            changed += 1
        nodes.append(
            onnx.helper.make_node(
                "Concat",
                remaining,
                list(node.output),
                name=node.name,
                axis=next(
                    attribute.i
                    for attribute in node.attribute
                    if attribute.name == "axis"
                ),
            )
        )
        changed += 1
    if changed:
        del model.graph.node[:]
        model.graph.node.extend(nodes)
    return changed


def export_graph(refiner, side, width, output, seed=42):
    """@entry Export one refiner independently of a checkpoint container."""
    if side**3 * width != refiner.basis.shape[1]:
        raise ValueError("Side and width do not match the refiner basis")
    inputs = reference_inputs(side, width, refiner.basis.shape[0], seed)
    graph_model = CorrectorGraph(refiner).eval()
    with torch.no_grad():
        reference = graph_model(**inputs)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        graph_model,
        tuple(inputs.values()),
        output,
        input_names=list(inputs),
        output_names=["corrected_state"],
        opset_version=17,
        do_constant_folding=True,
        external_data=False,
        dynamo=False,
    )
    graph = onnx.load(output)
    concat_nodes = split_webgpu_concat_nodes(graph)
    onnx.save(graph, output)
    onnx.checker.check_model(graph)
    verification = verify_graph(output, inputs, reference)
    return {
        "side": side,
        "width": width,
        "rank": refiner.basis.shape[0],
        "hidden": refiner.hidden,
        "max_relative": refiner.max_relative,
        "seed": seed,
        "input_noise_sha256": hashlib.sha256(
            inputs["initial_noise"].numpy().astype("<f4").tobytes()
        ).hexdigest(),
        "input_noise_values": inputs["initial_noise"].tolist(),
        "split_concat_nodes": concat_nodes,
        "verification": verification,
    }


def export_checkpoint(base, corrector, output, seed=42):
    refiner, fit = load_refiner(corrector, base, "cpu")
    checkpoint = torch.load(corrector, map_location="cpu", weights_only=True)
    details = export_graph(
        refiner,
        checkpoint["side"],
        checkpoint["width"],
        output,
        seed,
    )
    manifest = {
        "format": EXPORT_FORMAT,
        "base_sha256": digest(base),
        "source_corrector_sha256": digest(corrector),
        "corrector_sha256": digest(output),
        "source_format": FORMAT,
        "denoise_signal_power": list(SIGNAL_POWER),
        "denoise_steps": len(SIGNAL_POWER),
        "initial_noise": {
            "distribution": "standard_normal",
            "shape": [details["rank"]],
            "reference_seed": seed,
            "reference_sha256": details.pop("input_noise_sha256"),
            "reference_values": details.pop("input_noise_values"),
        },
        "inputs": {
            "state": [details["side"] ** 3, details["width"]],
            "geometry": [details["side"] ** 3, details["width"]],
            "a": [4, details["width"]],
            "b": [4, details["width"]],
            "surface": [details["side"] ** 3, 10],
            "conditions": [5],
            "upper": [3],
            "initial_noise": [details["rank"]],
        },
        "outputs": {
            "corrected_state": [details["side"] ** 3, details["width"]],
        },
        "fit": fit,
        **details,
    }
    manifest_path = output.with_suffix(".json")
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("corrector", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("seed must be non-negative")
    print(
        json.dumps(
            export_checkpoint(
                args.base,
                args.corrector,
                args.output,
                args.seed,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

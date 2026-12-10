"""@entry Export one shared closed-loop GPU graph and coordinate reader."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from latent_loop.network import Bound
from latent_loop.train import Case, load, noise_like
from trajectory_webgpu.export import file_digest

STEP_INPUTS = ("state", "geometry", "tokens", "neighbors", "bias", "wet", "conditions",
               "dt", "noise", "steady")
STEP_OUTPUTS = ("next_state", "query_state", "confidence")
QUERY_INPUTS = ("state", "static", "ids", "weights")
WARP_INPUTS = ("site_features", "metric", "volume")


def step_inputs(model):
    return STEP_INPUTS + WARP_INPUTS if model.warp_background else STEP_INPUTS


class StepGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, state, geometry, tokens, neighbors, bias, wet, conditions, dt, noise, steady, *warp):
        bound = Bound(geometry, geometry, geometry, tokens, neighbors, bias, wet, conditions, *warp)
        return self.model.step_with_gate(state, bound, dt, noise, steady)


class QueryGraph(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, state, static, ids, weights):
        return self.model.query_state(state * self.model.latent_scale, static, ids, weights)


def graph(module, inputs, names, outputs, path, dynamic):
    torch.onnx.export(module.eval(), inputs, str(path), input_names=list(names), output_names=list(outputs),
                      dynamic_axes=dynamic, dynamo=False, opset_version=17, external_data=False)
    onnx.checker.check_model(str(path))


def packed(folder, tensors):
    entries = {}
    for name, value in tensors.items():
        buffer = value.detach().contiguous().numpy()
        # ORT Web accepts int32 gathers and boolean byte arrays directly.
        dtype = {np.dtype("float32"): "<f4", np.dtype("int32"): "<i4", np.dtype("bool"): "|u1"}[buffer.dtype]
        filename = name + ".bin"
        buffer.astype(dtype).tofile(folder / filename)
        entries[name] = {"file": filename, "shape": list(buffer.shape),
                         "type": {"<f4": "float32", "<i4": "int32", "|u1": "bool"}[dtype]}
    return entries


def bound_inputs(model, case, start):
    bound = model.bind(case.static)
    if case.steady:
        initial = torch.zeros((len(model.xyz), model.width))
    else:
        field, _ = case.fields(start)
        initial = model.initial_state(bound, field, case.observations())
    noise = noise_like(initial, 42)
    step = (initial, bound.geometry, bound.tokens, bound.neighbors.int(), bound.bias,
            bound.wet, bound.conditions, case.dt, noise, torch.tensor(float(case.steady)))
    if model.warp_background:
        step += (bound.site_features, bound.metric, bound.volume)
    return step, bound


def inputs_for(model, case, start):
    step, bound = bound_inputs(model, case, start)
    features, ids, weights = model.query_inputs(bound, case.query)
    return step, (features, ids.int(), weights)


@torch.inference_mode()
def export(args):
    torch.set_num_threads(2)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    model = load(args.checkpoint, "cpu")
    if args.gate_scale is not None:
        if not 0 <= args.gate_scale <= 1:
            raise ValueError("Gate scale must be between zero and one")
        model.gate_scale.fill_(args.gate_scale)
    inputs = step_inputs(model)
    step_graph, query_graph = StepGraph(model), QueryGraph(model)
    example = Case(args.cases[0], "cpu", model=model)
    step, query = inputs_for(model, example, args.start)
    step_path, query_path = out / "step.onnx", out / "query.onnx"
    graph(step_graph, step, inputs, STEP_OUTPUTS, step_path, {"tokens": {0: "geometry_tokens"}})
    graph(query_graph, (step[0], *query), QUERY_INPUTS, ("field",), query_path,
          {name: {0: "query_points"} for name in ("static", "ids", "weights", "field")})
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])
                for path in (step_path, query_path)]
    cases = []
    for file in args.cases:
        case = example if file == args.cases[0] else Case(file, "cpu", model=model)
        step, query = inputs_for(model, case, args.start)
        count = 1 if step[STEP_INPUTS.index("steady")].item() else 4
        z, actual_z = step[0], step[0].numpy()
        for _ in range(count):
            z, read_z, confidence = step_graph(z, *step[1:])
            actual_z, actual_read, actual_confidence = sessions[0].run(None, dict(zip(inputs,
                (actual_z, *(x.numpy() for x in step[1:])), strict=True)))
        expected = query_graph(read_z, *query)
        actual, = sessions[1].run(None, dict(zip(QUERY_INPUTS,
                                                (actual_read, *(x.numpy() for x in query)), strict=True)))
        state_err = float((z - torch.from_numpy(actual_z)).abs().max())
        field_err = float((expected - torch.from_numpy(actual)).abs().max())
        confidence_err = float((confidence - torch.from_numpy(actual_confidence)).abs().max())
        torch.testing.assert_close(z, torch.from_numpy(actual_z), atol=4e-4, rtol=4e-4)
        torch.testing.assert_close(expected, torch.from_numpy(actual), atol=4e-4, rtol=4e-4)
        torch.testing.assert_close(
            confidence, torch.from_numpy(actual_confidence), atol=4e-4, rtol=4e-4,
        )
        case_out = out / file.stem
        case_out.mkdir(exist_ok=True)
        ins = packed(case_out, {**dict(zip(inputs, step, strict=True)),
                                **dict(zip(QUERY_INPUTS[1:], query, strict=True))})
        packed(case_out, {"expected": expected})
        cases.append({"id": file.stem, "inputs": ins, "steps": count, "points": len(expected),
                      "state_max_abs_cpu": state_err, "field_max_abs_cpu": field_err,
                      "confidence_max_abs_cpu": confidence_err})
        if model.warp_background:
            from latent_loop.warp_export import pack_tables

            cases[-1]["warp_tables"] = pack_tables(case_out, case.warp)
        print(cases[-1]["id"], state_err, field_err, flush=True)
    descriptor = {"checkpoint_sha256": file_digest(args.checkpoint), "step_sha256": file_digest(step_path),
                  "query_sha256": file_digest(query_path), "grid": model.grid, "width": model.width,
                  "feedback": "candidate", "correction_gate": "soft-confidence-v1",
                  "gate_scale": float(model.gate_scale), "cases": cases}
    if model.warp_background:
        from latent_loop.warp_export import export_inverse

        descriptor["warp"] = export_inverse(model, example.warp, out)
    (out / "bundle.json").write_text(json.dumps(descriptor, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="+", type=Path)
    parser.add_argument("--start", type=int, default=120)
    parser.add_argument("--gate-scale", type=float)
    export(parser.parse_args())


if __name__ == "__main__":
    main()

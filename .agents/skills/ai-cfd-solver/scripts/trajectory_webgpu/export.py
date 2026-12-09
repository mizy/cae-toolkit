"""Export a bound adaptive trajectory as static-shape ONNX inference graphs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_data import read_case
from latent_solver import LatentSolver, bound_latent, read_geometry


def attention(query, keys, values, prior=None):
    logits = (query * query.shape[-1] ** -0.5) @ keys.transpose(-1, -2)
    if prior is not None:
        logits = logits + prior
    return logits.softmax(dim=-1) @ values


def spatial_attention(layer, x):
    batch, points, width = x.shape
    heads = layer.num_heads
    q, k, v = F.linear(x, layer.in_proj_weight, layer.in_proj_bias).chunk(3, dim=-1)
    q, k, v = [
        a.reshape(batch, points, heads, width // heads).transpose(1, 2)
        for a in (q, k, v)
    ]
    result = attention(q, k, v).transpose(1, 2).reshape(batch, points, width)
    return layer.out_proj(result)


class OnnxSelfAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, heads):
        batch, points, width = x.shape
        q, k, v = (x @ weight + bias).chunk(3, dim=-1)
        q, k, v = [
            a.reshape(batch, points, heads, width // heads).transpose(1, 2)
            for a in (q, k, v)
        ]
        return attention(q, k, v).transpose(1, 2).reshape_as(x)

    @staticmethod
    def symbolic(g, x, weight, bias, heads):
        return g.op(
            "com.microsoft::Attention", x, weight, bias, num_heads_i=heads
        ).setType(x.type())


def fused_spatial_attention(layer, x):
    attended = OnnxSelfAttention.apply(
        x,
        layer.in_proj_weight.transpose(0, 1).contiguous(),
        layer.in_proj_bias,
        layer.num_heads,
    )
    return layer.out_proj(attended)


class Step(nn.Module):
    def __init__(self, model, bound, fuse_attention=False, compact_keys=False):
        super().__init__()
        if model.observed_flow is not None:
            raise ValueError("The current WebGPU exporter does not support observed-flow dynamics")
        self.blocks = model.blocks
        self.controls = model.controls
        reader = model.geometry_reader
        code = bound.geometry_code
        self.norm = reader.norm
        self.select = reader.query
        self.cross_output = reader.cross_attention.out_proj
        self.heads = reader.cross_attention.num_heads
        self.width = bound.geometry.shape[-1]
        self.side = model.side
        self.latent_rms_limit = model.config.get("latent_rms_limit")
        self.spatial_attention = (
            fused_spatial_attention if fuse_attention else spatial_attention
        )
        self.compact_keys = compact_keys
        self.regions = min(4, len(code.coarse))
        self.register_buffer("geometry", bound.geometry)
        self.register_buffer("region_keys", reader.key(code.coarse))
        self.register_buffer(
            "positions", torch.arange(len(code.coarse), dtype=torch.float32)
        )
        if compact_keys:
            self.register_buffer(
                "rank_candidates", torch.arange(self.regions, dtype=torch.float32)
            )
            precedes = self.positions[None, :] < self.positions[:, None]
            self.register_buffer("precedes", precedes.float())
        weights = reader.cross_attention.in_proj_weight
        biases = reader.cross_attention.in_proj_bias
        self.register_buffer("q_weight", weights[: self.width])
        self.register_buffer("q_bias", biases[: self.width])

        children_per_region = code.fine.shape[1]
        group = code.coarse.unsqueeze(1)
        child_counts = torch.ones(len(group))
        mask = torch.zeros(len(group), 1)
        if code.fine.shape[0]:
            has_fine = code.child_row >= 0
            group = torch.cat((group, code.fine[code.child_row.clamp_min(0)]), dim=1)
            child_counts = 1 + has_fine.float() * children_per_region
            mask = torch.zeros(group.shape[:2])
            mask[:, 1:] = torch.where(has_fine[:, None], 0.0, -1e4)
        self.group_size = group.shape[1]
        self.register_buffer("token_prior", mask - child_counts.log().unsqueeze(-1))
        projection_input = group
        if compact_keys:
            # One projected row per real token, including a shared padded row.
            rows = torch.arange(len(group), dtype=torch.int32).unsqueeze(1)
            projection_input = code.coarse
            if code.fine.shape[0]:
                fine_rows = (
                    len(group)
                    + code.child_row[:, None] * children_per_region
                    + torch.arange(children_per_region)
                )
                fine_rows = torch.where(code.child_row[:, None] >= 0, fine_rows, 0)
                rows = torch.cat((rows, fine_rows.to(torch.int32)), dim=1)
                projection_input = torch.cat(
                    (projection_input, code.fine.flatten(0, 1))
                )
            self.register_buffer("token_rows", rows)
        for index, name in enumerate(("keys", "values"), start=1):
            start = index * self.width
            stop = start + self.width
            projected = F.linear(
                projection_input, weights[start:stop], biases[start:stop]
            )
            self.register_buffer(
                name, projected.unflatten(-1, (self.heads, self.width // self.heads))
            )

        adapter = torch.eye(self.width) + bound.a.T @ bound.b / len(bound.a)
        self.register_buffer("rate_weight", model.rate.weight @ adapter.T)
        self.register_buffer("rate_bias", model.rate.bias)

    def nearby_geometry(self, state):
        q = self.norm(state)
        scores = (self.region_keys @ self.select(q.mean(0, keepdim=True)).T).flatten()
        scores = scores * self.width**-0.5
        if self.compact_keys:
            row = scores.unsqueeze(1)
            column = scores.unsqueeze(0)
            greater = torch.where(column > row, 1.0, 0.0)
            rank = torch.where(column == row, self.precedes, greater).sum(1)
            top = torch.where(
                self.rank_candidates.unsqueeze(1) == rank.unsqueeze(0), 1.0, 0.0
            )
            ids = (top @ self.positions.unsqueeze(1)).squeeze(1).to(torch.int32)
            selected_scores = (top @ scores.unsqueeze(1)).squeeze(1)
        else:
            remaining = scores
            selected, selected_scores = [], []
            for _ in range(self.regions):
                best = remaining.amax()
                idx = torch.where(
                    remaining == best, self.positions, self.positions.numel()
                ).amin()
                selected.append(idx)
                selected_scores.append(best)
                remaining = torch.where(self.positions == idx, -1e30, remaining)
            ids = torch.stack(selected).to(torch.int32)
            selected_scores = torch.stack(selected_scores)
        n, d = state.shape[0], self.width // self.heads
        query = F.linear(q, self.q_weight, self.q_bias).reshape(n, self.heads, d)
        slots = (
            self.token_rows.index_select(0, ids).flatten() if self.compact_keys else ids
        )
        keys = self.keys.index_select(0, slots).reshape(-1, self.heads, d)
        values = self.values.index_select(0, slots).reshape(-1, self.heads, d)
        prior = (
            selected_scores.unsqueeze(1) + self.token_prior.index_select(0, ids)
        ).reshape(1, 1, -1)
        update = (
            attention(
                query.transpose(0, 1),
                keys.transpose(0, 1),
                values.transpose(0, 1),
                prior,
            )
            .transpose(0, 1)
            .reshape(n, self.width)
        )
        return state + self.cross_output(update)

    def forward(self, state, control):
        features = state + self.geometry + self.controls(control.unsqueeze(0))
        features = self.nearby_geometry(self.nearby_geometry(features))
        half, width = self.side // 2, self.width
        groups = features.reshape(half, 2, half, 2, half, 2, width)
        groups = groups.permute(0, 2, 4, 1, 3, 5, 6).reshape(-1, 8, width)
        for block in self.blocks:
            groups = groups + self.spatial_attention(
                block.local, block.local_norm(groups)
            )
            coarse = block.coarse_norm(groups.mean(1)).unsqueeze(0)
            groups = groups + self.spatial_attention(
                block.global_attention, coarse
            ).reshape(-1, 1, width)
            groups = groups + block.mixer(groups)
        rate_input = groups.reshape(half, half, half, 2, 2, 2, width)
        rate_input = rate_input.permute(0, 3, 1, 4, 2, 5, 6).reshape_as(state)
        updated = state + control[-1] * F.linear(
            rate_input, self.rate_weight, self.rate_bias
        )
        return bound_latent(updated, self.latent_rms_limit)


class Decoder(nn.Module):
    def __init__(self, model, bound, xyz, fold_readout=False):
        super().__init__()
        if model.observed_flow is not None:
            raise ValueError("This decoder requires a coordinate-head checkpoint")
        self.first, self.activation, self.last = model.query_net
        indices, fractions = model.stencil(xyz, bound.bounds)
        self.register_buffer("indices", indices.to(torch.int32))
        self.register_buffer("fractions", fractions)
        dense = xyz.new_zeros(len(xyz), model.side**3)
        dense.scatter_add_(1, indices, fractions)
        self.register_buffer("dense", dense)
        geometry = dense @ bound.geometry
        low, high = bound.bounds
        static = (geometry, (xyz - low) / (high - low))
        width = model.config["width"]
        self.register_buffer("state_weight", self.first.weight[:, :width].contiguous())
        self.register_buffer(
            "position_bias",
            F.linear(
                torch.cat(static, dim=-1), self.first.weight[:, width:], self.first.bias
            ),
        )
        detail = model.local_geometry(bound.boundary.at(xyz))
        detail = detail + read_geometry(bound.geometry_code, xyz)
        self.register_buffer("detail", detail)
        adapter = (
            torch.eye(width, device=bound.a.device, dtype=bound.a.dtype)
            + bound.a.T @ bound.b / len(bound.a)
        )
        heads = torch.cat((model.velocity.weight, model.pressure.weight), dim=0)
        self.register_buffer("output_weight", heads @ adapter.T)
        self.register_buffer(
            "output_bias", torch.cat((model.velocity.bias, model.pressure.bias))
        )
        self.fold_readout = fold_readout
        if fold_readout:
            self.register_buffer(
                "readout_weight", self.output_weight @ self.last.weight
            )
            self.register_buffer(
                "readout_bias",
                F.linear(
                    self.detail + self.last.bias, self.output_weight, self.output_bias
                ),
            )

    def hidden(self, local):
        return self.activation(F.linear(local, self.state_weight) + self.position_bias)

    def feature_output(self, hidden):
        return self.last(hidden) + self.detail

    def read(self, local):
        hidden = self.hidden(local)
        if self.fold_readout:
            return F.linear(hidden, self.readout_weight) + self.readout_bias
        return F.linear(self.feature_output(hidden), self.output_weight, self.output_bias)

    def forward(self, states):
        points, corners = self.indices.shape
        local = states.index_select(1, self.indices.flatten()).reshape(
            states.shape[0], points, corners, states.shape[-1]
        )
        return self.read(
            (local * self.fractions.reshape(1, points, corners, 1)).sum(dim=2)
        )


class BatchDecoder(nn.Module):
    def __init__(self, decoder, preinterpolated=False):
        super().__init__()
        self.decoder = decoder
        self.preinterpolated = preinterpolated

    def forward(self, states):
        return self.decoder.read(
            states if self.preinterpolated else self.decoder.dense @ states
        )


def save_graph(module, inputs, name, outputs, destination):
    with torch.inference_mode():
        torch.onnx.export(
            module.eval(),
            inputs,
            str(destination),
            input_names=name,
            output_names=outputs,
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def export(checkpoint, case_path, output, *, viewer_only=False):
    """@entry Bind the geometry, initial observations and query coordinates."""
    torch.set_num_threads(2)
    model = LatentSolver.from_checkpoint(checkpoint)
    case = read_case(case_path)
    bound = model.bind(case)
    if bound.geometry_code is None or bound.use_invariant_readout:
        raise ValueError(
            "Expected adaptive geometry and an evolving volume pressure field"
        )
    if not model.supervised["volume"].all():
        raise ValueError("The checkpoint must supervise all four volume outputs")
    xyz = case["volume_xyz"]
    if len(case["times"]) < 2 or not len(xyz):
        raise ValueError(
            "Expected a trajectory with at least one interval and a nonempty coordinate list"
        )
    initial = case.get("initial_uniform")
    if initial is None:
        initial = (case["initial_xyz"], case["initial_values"])
    frame = bound.start(initial)
    state0 = frame.z
    controls = torch.cat((case["controls"], case["times"].diff().unsqueeze(1)), dim=1)
    step = Step(model, bound)
    decoder = Decoder(model, bound, xyz, fold_readout=True)
    folded = BatchDecoder(decoder, preinterpolated=True)
    frames = len(case["times"])
    output.mkdir(parents=True, exist_ok=True)
    save_graph(
        step,
        (state0, controls[0]),
        ["state", "control"],
        ["next_state"],
        output / "step.onnx",
    )
    example = state0.new_zeros(1, len(xyz), state0.shape[1]).expand(frames, -1, -1)
    save_graph(
        folded,
        (example,),
        ["states"],
        ["field"],
        output / "decoder_folded.onnx",
    )
    torch.cat((state0.flatten(), controls.flatten())).numpy().astype("<f4").tofile(
        output / "input.f32"
    )
    decoder.indices.numpy().astype("<i4").tofile(output / "indices.i32")
    decoder.fractions.numpy().astype("<f4").tofile(output / "fractions.f32")
    files = [
        "step.onnx",
        "decoder_folded.onnx",
        "input.f32",
        "indices.i32",
        "fractions.f32",
    ]
    evidence = {}
    if not viewer_only:
        reference, error, benchmark_files = benchmark_graphs(
            model, bound, frame, controls, step, xyz, output
        )
        reference.numpy().astype("<f4").tofile(output / "reference.f32")
        files.extend([*benchmark_files, "reference.f32"])
        evidence["fp32_export_max_abs"] = error
        if "volume" in case and torch.isfinite(case["volume"]).all():
            case["volume"].numpy().astype("<f4").tofile(output / "truth.f32")
            files.append("truth.f32")
    manifest = {
        "format": "ai-cfd-bound-trajectory-webgpu-v1",
        "frames": frames,
        "sites": state0.shape[0],
        "width": state0.shape[1],
        "points": len(xyz),
        "corners": decoder.indices.shape[1],
        "checkpoint_sha256": file_digest(checkpoint),
        "case_sha256": file_digest(case_path),
        "channels": ["u/U", "v/U", "w/U", "Cp"],
        "sha256": {name: file_digest(output / name) for name in files},
        "config": model.config,
        **evidence,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


def benchmark_graphs(model, bound, frame, controls, step, xyz, output):
    state0 = frame.z
    states, reference = [state0], [bound.query(state0, xyz, "volume")]
    for control in controls:
        frame = frame.step(control[-1], control[:5])
        reference.append(bound.query(frame.z, xyz, "volume"))
        states.append(step(states[-1], control))
    states, reference = torch.stack(states), torch.stack(reference)
    decoder = Decoder(model, bound, xyz)
    batch = BatchDecoder(decoder)
    expected = batch(states)
    torch.testing.assert_close(expected, reference, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(decoder(states[:1]), reference[:1], atol=2e-5, rtol=2e-5)
    files = []
    for name, module in (
        ("step_fused.onnx", Step(model, bound, fuse_attention=True)),
        ("step_compact.onnx", Step(model, bound, compact_keys=True)),
    ):
        save_graph(
            module,
            (state0, controls[0]),
            ["state", "control"],
            ["next_state"],
            output / name,
        )
        files.append(name)
    for name, module, inputs in (
        ("decoder.onnx", decoder, states[:1]),
        ("decoder_all.onnx", batch, states),
        (
            "decoder_local_all.onnx",
            BatchDecoder(decoder, preinterpolated=True),
            decoder.dense @ states,
        ),
    ):
        save_graph(module, (inputs,), ["states"], ["field"], output / name)
        files.append(name)
    return reference, float((expected - reference).abs().max()), files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("case", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--viewer-only",
        action="store_true",
        help="Export just the browser rollout and decoder",
    )
    args = parser.parse_args()
    export(args.checkpoint, args.case, args.output, viewer_only=args.viewer_only)


if __name__ == "__main__":
    main()

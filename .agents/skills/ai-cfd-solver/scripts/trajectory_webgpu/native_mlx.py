"""Native MLX/Metal volume forecast using the same trained C arithmetic."""

import mlx.core as mx
import numpy as np
import torch
from latent_solver import read_geometry
from native_benchmark import clock, milliseconds, prepare, statistics


def array(tensor):
    return mx.array(tensor.detach().cpu().numpy())


class NativeTrajectory:
    """Keep the fixed case's geometry and volume query weights resident on Metal."""

    def __init__(self, model, case):
        initial = prepare(model, case)
        field = initial.network
        code = field.geometry_code
        if code is None or field.use_invariant_readout:
            raise ValueError(
                "Native benchmark requires a single adaptive, transient case"
            )
        self.width = model.config["width"]
        self.heads = model.config["heads"]
        self.head_width = self.width // self.heads
        self.half = model.side // 2
        self.layers = model.config["layers"]
        self.rank = model.config["rank"]
        self.latent_rms_limit = model.config.get("latent_rms_limit")
        self.region_count = min(4, len(code.coarse))
        self.child_count = code.fine.shape[1]
        self.weights = {key: array(value) for key, value in model.state_dict().items()}
        self.geometry = array(field.geometry)
        self.a = array(field.a.T.contiguous())
        self.b = array(field.b)
        self.initial = array(initial.z)
        dt = case["times"].diff()[:, None]
        self.controls = tuple(
            array(row) for row in torch.cat((case["controls"], dt), -1)
        )
        self.child_row = mx.array(code.child_row.tolist(), dtype=mx.int32)
        self.coarse_keys = array(model.geometry_reader.key(code.coarse))

        # The same K/V projections apply on every step and to both reads.
        packed = model.geometry_reader.cross_attention
        kv_weight = packed.in_proj_weight[self.width :]
        kv_bias = packed.in_proj_bias[self.width :]
        self.coarse_kv = array(
            torch.nn.functional.linear(code.coarse, kv_weight, kv_bias)
        )
        self.fine_kv = array(torch.nn.functional.linear(code.fine, kv_weight, kv_bias))

        xyz = case["volume_xyz"]
        indices, fractions = model.stencil(xyz, field.bounds)
        self.indices = array(indices.to(torch.int32))
        self.fractions = array(fractions)
        geometry_at = (field.geometry[indices] * fractions[..., None]).sum(-2)
        unit = (xyz - field.bounds[0]) / (field.bounds[1] - field.bounds[0])
        self.query_static = array(torch.cat((geometry_at, unit), -1))
        self.query_add = array(
            read_geometry(code, xyz) + model.local_geometry(field.boundary.at(xyz))
        )
        self.centers = len(xyz)
        self.sites = model.side**3
        self.interpolate = mx.fast.metal_kernel(
            name="cfd_trilinear",
            input_names=["state", "indices", "weights"],
            output_names=["out"],
            source="""
                const uint i = thread_position_in_grid.x;
                if (i >= total) return;
                const uint point = (i / width) % centers;
                const uint frame = i / (width * centers);
                const uint channel = i % width;
                float value = 0.0f;
                for (uint corner = 0; corner < 8; ++corner) {
                    const uint slot = 8 * point + corner;
                    const uint site = uint(indices[slot]);
                    value += weights[slot] * state[(frame * sites + site) * width + channel];
                }
                out[i] = value;
            """,
        )
        mx.eval(
            *self.weights.values(),
            self.geometry,
            self.a,
            self.b,
            self.initial,
            *self.controls,
            self.child_row,
            self.coarse_keys,
            self.coarse_kv,
            self.fine_kv,
            self.indices,
            self.fractions,
            self.query_static,
            self.query_add,
        )
        self.compiled_step = mx.compile(self.step)
        self.compiled_decode = mx.compile(self.decode)

    def linear(self, x, layer):
        return x @ self.weights[layer + ".weight"].T + self.weights[layer + ".bias"]

    def norm(self, x, layer):
        return mx.fast.layer_norm(
            x, self.weights[layer + ".weight"], self.weights[layer + ".bias"], 1e-5
        )

    def mlp(self, x, layer):
        h = self.linear(x, layer + ".0")
        return self.linear(h * mx.sigmoid(h), layer + ".2")

    def adapt(self, x):
        return x + ((x @ self.a) @ self.b) / self.rank

    def heads_first(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.head_width).transpose(
            0, 2, 1, 3
        )

    def attention(self, q, k, v, name, mask=None):
        h = mx.fast.scaled_dot_product_attention(
            self.heads_first(q),
            self.heads_first(k),
            self.heads_first(v),
            scale=self.head_width**-0.5,
            mask=mask,
        )
        h = h.transpose(0, 2, 1, 3).reshape(q.shape)
        return self.linear(h, name + ".out_proj")

    def self_attention(self, x, name):
        qkv = (
            x @ self.weights[name + ".in_proj_weight"].T
            + self.weights[name + ".in_proj_bias"]
        )
        q, k, v = mx.split(qkv, 3, axis=-1)
        return self.attention(q, k, v, name)

    def read_geometry(self, state):
        name = "geometry_reader.cross_attention"
        q_weight = self.weights[name + ".in_proj_weight"][: self.width]
        q_bias = self.weights[name + ".in_proj_bias"][: self.width]
        for _ in range(2):
            query = self.norm(state, "geometry_reader.norm")
            summary = self.linear(query.mean(0), "geometry_reader.query")
            scores = (self.coarse_keys @ summary) / (self.width**0.5)
            selected = mx.argsort(-scores)[: self.region_count]
            child_rows = self.child_row[selected]
            has_fine = child_rows >= 0
            prior = scores[selected]
            prior = prior - mx.logsumexp(prior) - mx.log1p(has_fine * self.child_count)
            kv = self.coarse_kv[selected]
            if self.child_count:
                fine = self.fine_kv[mx.maximum(child_rows, 0)]
                kv = mx.concatenate((kv, fine.reshape(-1, 2 * self.width)))
                fine_priors = mx.where(has_fine, prior, -float("inf"))
                prior = mx.concatenate(
                    (prior, mx.repeat(fine_priors, self.child_count))
                )
            k, v = mx.split(kv[None], 2, axis=-1)
            q = (query @ q_weight.T + q_bias)[None]
            state = (
                state
                + self.attention(q, k, v, name, mask=prior[None, None, None, :])[0]
            )
        return state

    def spatial(self, state):
        n, w = self.half, self.width
        groups = state.reshape(n, 2, n, 2, n, 2, w).transpose(0, 2, 4, 1, 3, 5, 6)
        groups = groups.reshape(n**3, 8, w)
        for index in range(self.layers):
            name = f"blocks.{index}"
            local = self.norm(groups, name + ".local_norm")
            groups = groups + self.self_attention(local, name + ".local")
            coarse = self.norm(groups.mean(1), name + ".coarse_norm")[None]
            context = self.self_attention(coarse, name + ".global_attention")
            groups = groups + context.reshape(-1, 1, w)
            groups = groups + self.mlp(
                self.norm(groups, name + ".mixer.0"), name + ".mixer.1"
            )
        grid = groups.reshape(n, n, n, 2, 2, 2, w).transpose(0, 3, 1, 4, 2, 5, 6)
        return grid.reshape(state.shape)

    def step(self, state, inputs):
        hidden = state + self.geometry + self.mlp(inputs, "controls")
        hidden = self.spatial(self.read_geometry(hidden))
        updated = state + inputs[-1] * self.linear(self.adapt(hidden), "rate")
        if self.latent_rms_limit is not None:
            limit = self.latent_rms_limit
            updated = updated * (limit / mx.sqrt(mx.maximum(mx.mean(updated * updated), limit**2)))
        return updated

    def advance(self):
        states = [self.initial]
        for inputs in self.controls:
            states.append(self.compiled_step(states[-1], inputs))
        return mx.stack(states)

    def sample(self, states):
        shape = (len(states), self.centers, self.width)
        count = int(np.prod(shape))
        return self.interpolate(
            inputs=[states, self.indices, self.fractions],
            template=[
                ("centers", self.centers),
                ("sites", self.sites),
                ("width", self.width),
                ("total", count),
            ],
            grid=(count, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[shape],
            output_dtypes=[mx.float32],
        )[0]

    def decode(self, states):
        sampled = self.sample(states)
        features = mx.concatenate(
            (
                sampled,
                mx.broadcast_to(
                    self.query_static, (*sampled.shape[:2], self.query_static.shape[-1])
                ),
            ),
            axis=-1,
        )
        features = self.adapt(self.mlp(features, "query_net") + self.query_add)
        return mx.concatenate(
            (self.linear(features, "velocity"), self.linear(features, "pressure")),
            axis=-1,
        )

    def solve(self):
        return self.compiled_decode(self.advance())


def mlx_benchmark(model, case, rounds):
    """@entry Time the same volume forecast on native Apple Metal and sync the queue."""
    mx.set_default_device(mx.gpu)
    started = clock()
    runtime = NativeTrajectory(model, case)
    prepare_ms = milliseconds(started)

    def readback(output):
        mx.eval(output)
        return np.array(output, copy=True)

    started = clock()
    readback(runtime.solve())
    first_ms = milliseconds(started)
    for _ in range(3):
        readback(runtime.solve())
    end_to_end, phases = [], {name: [] for name in ("step", "decode", "readback")}
    for _ in range(rounds):
        started = clock()
        prediction = readback(runtime.solve())
        end_to_end.append(milliseconds(started))
    for _ in range(rounds):
        started = clock()
        states = runtime.advance()
        mx.eval(states)
        phases["step"].append(milliseconds(started))
        started = clock()
        output = runtime.compiled_decode(states)
        mx.eval(output)
        phases["decode"].append(milliseconds(started))
        started = clock()
        np.array(output, copy=True)
        phases["readback"].append(milliseconds(started))
    return prediction, {
        "implementation": "MLX/Metal FP32, prebound case, compiled steps, batched volume decoder",
        "mlx": mx.__version__,
        "device": mx.device_info(),
        "bind_initial_and_transfer_ms": prepare_ms,
        "first_prediction_after_prepare_ms": first_ms,
        "prepared_end_to_end": statistics(end_to_end),
        "separately_synchronized_phases": {
            name: statistics(values) for name, values in phases.items()
        },
    }

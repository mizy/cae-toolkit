"""@entry Shared coordinate field with predict–diffuse–commit time stepping."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from adaptive_geometry import GeometryEncoder, GeometryGrid, coordinates as positions

GRID = (24, 24, 18)
WINDOW = (4, 4, 3)
GEOMETRY_GRID = (6, 6, 6)
FIELD_WIDTH = 160
CONDITIONS = 50
PROFILES = {
    "c": {
        "grid": GRID,
        "width": FIELD_WIDTH,
        "heads": 8,
        "predictor_pattern": ("local", "shift", "global", "local"),
        "diffusion_pattern": ("cross", "shift", "global"),
        "readout_hidden": (96, 64),
    },
    "diagnostic": {
        "grid": (12, 12, 9),
        "width": 80,
        "heads": 4,
        "predictor_pattern": ("local", "shift", "global"),
        "diffusion_pattern": ("cross", "global"),
        "readout_hidden": (128, 64),
    },
}


def fourier(x, count):
    phase = x[..., None] * (torch.pi * 2 ** torch.arange(count, device=x.device))
    return torch.cat((x, phase.sin().flatten(-2), phase.cos().flatten(-2)), -1)


def windows(grid, size, shift):
    xyz = positions(grid, 'cpu')
    step = torch.tensor(size)
    shifted = (xyz + torch.tensor(shift)) % torch.tensor(grid)
    region = shifted // step
    slot = shifted % step
    order = torch.arange(len(xyz))
    dims = [g // s for g, s in zip(grid, size)]
    group = (region[:, 0] * dims[1] + region[:, 1]) * dims[2] + region[:, 2]
    local = (slot[:, 0] * size[1] + slot[:, 1]) * size[2] + slot[:, 2]
    group_size = size[0] * size[1] * size[2]
    order[group * group_size + local] = torch.arange(len(xyz))
    xyz_w = xyz[order].reshape(-1, group_size, 3)
    wrapped = (xyz_w[:, :, None] - xyz_w[:, None]).abs() >= step
    allowed = (~wrapped).all(-1)
    relative = positions(size, 'cpu')
    offset = relative[:, None] - relative[None] + step - 1
    sx, sy, sz = (2 * n - 1 for n in size)
    relative = (offset[..., 0] * sy + offset[..., 1]) * sz + offset[..., 2]
    return order, order.argsort(), allowed, relative, sx * sy * sz


def mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


def attend(q, k, v, heads, bias=None):
    def split(x):
        return x.unflatten(-1, (heads, x.shape[-1] // heads)).transpose(-3, -2)

    q, k, v = (split(x) for x in (q, k, v))
    if torch.onnx.is_in_onnx_export():
        scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
        if bias is not None:
            scores = scores + bias
        result = scores.softmax(-1) @ v
    else:
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    return result.transpose(-3, -2).flatten(-2)


class Attention(nn.Module):
    def __init__(self, width, heads, context_width=None):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(context_width) if context_width is not None else None
        if context_width is None:
            self.qkv = nn.Linear(width, 3 * width)
        else:
            self.q = nn.Linear(width, width)
            self.kv = nn.Linear(context_width, 2 * width)
        self.out = nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), mlp(width, 2 * width, width))

    def forward(self, x, context=None, bias=None):
        features = self.norm(x)
        if context is None:
            q, k, v = self.qkv(features).chunk(3, -1)
        else:
            q = self.q(features)
            k, v = self.kv(self.context_norm(context)).chunk(2, -1)
        x = x + self.out(attend(q, k, v, self.heads, bias))
        return x + self.ffn(x)


class WindowAttention(nn.Module):
    def __init__(self, grid, width, heads, shift=(0, 0, 0), cross=False, warped=False):
        super().__init__()
        order, inverse, allowed, relative, n_rel = windows(grid, WINDOW, shift)
        self.register_buffer("order", order, persistent=False)
        self.register_buffer("inverse", inverse, persistent=False)
        self.register_buffer("allowed", allowed, persistent=False)
        self.register_buffer("relative", relative, persistent=False)
        self.size = allowed.shape[-1]
        self.bias = nn.Parameter(torch.zeros(heads, n_rel))
        self.block = Attention(width, heads, width if cross else None)
        self.warp_bias = nn.Linear(6, heads, bias=False) if warped else None
        if self.warp_bias is not None:
            nn.init.zeros_(self.warp_bias.weight)

    def forward(self, x, wet, context=None, xyz=None, metric=None):
        local = x[self.order].reshape(-1, self.size, x.shape[-1])
        source = None if context is None else context[self.order].reshape_as(local)
        active = wet[self.order].reshape(-1, self.size)
        visible = self.allowed & active[:, None, :]
        # The diagonal keeps fully solid windows finite. Solid outputs are masked.
        visible = visible | torch.eye(self.size, device=x.device, dtype=torch.bool)
        bias = self.bias[:, self.relative].to(local)
        bias = bias.unsqueeze(0) + (~visible[:, None]).to(local) * -1e4
        if self.warp_bias is not None:
            coords = xyz[self.order].reshape(-1, self.size, 3)
            local_metric = metric[self.order].reshape(-1, self.size, 3, 3)
            physical = coords[:, None] - coords[:, :, None]
            relative = (physical @ local_metric.transpose(-1, -2)).clamp(-8, 8)
            extra = self.warp_bias(torch.cat((relative, relative.abs()), dim=-1))
            bias = bias + extra.permute(0, 3, 1, 2).to(bias)
        return self.block(local, source, bias).reshape_as(x)[self.inverse] * wet[:, None]


class GlobalAttention(nn.Module):
    def __init__(self, grid, width, heads):
        super().__init__()
        order, inverse, allowed, _, _ = windows(grid, WINDOW, (0, 0, 0))
        self.register_buffer("order", order, persistent=False)
        self.register_buffer("inverse", inverse, persistent=False)
        self.size = allowed.shape[-1]
        self.block = Attention(width, heads)
        self.broadcast = nn.Linear(width, width)

    def forward(self, x, wet, volume=None):
        local = x[self.order].reshape(-1, self.size, x.shape[-1])
        mask = wet[self.order].reshape(-1, self.size, 1)
        weights = mask if volume is None else mask * volume[self.order].reshape(-1, self.size, 1)
        coarse = ((local * weights).sum(1) / weights.sum(1).clamp_min(1e-12)).to(x)
        active = mask.any(1).flatten()
        bias = (~active).to(x)[None, None, :] * -1e4
        update = self.broadcast(self.block(coarse, bias=bias) - coarse)
        return (local + update[:, None]).reshape_as(x)[self.inverse] * wet[:, None]


@dataclass
class Bound:
    coarse: torch.Tensor
    fine: torch.Tensor
    geometry: torch.Tensor
    tokens: torch.Tensor
    neighbors: torch.Tensor
    bias: torch.Tensor
    wet: torch.Tensor
    conditions: torch.Tensor
    site_features: torch.Tensor | None = None
    metric: torch.Tensor | None = None
    volume: torch.Tensor | None = None


class LatentStep(NamedTuple):
    next_state: torch.Tensor
    query_state: torch.Tensor


class LatentLoop(nn.Module):
    steady_iterations = 1
    steady_damping = 1.0

    def __init__(
        self,
        grid=GRID,
        width=FIELD_WIDTH,
        *,
        heads=8,
        predictor_pattern=("local", "shift", "global", "local"),
        diffusion_pattern=("cross", "shift", "global"),
        readout_hidden=(96, 64),
        warp_background=None,
        warp_order=(2, 0, 1),
        steady_iterations=1,
        steady_damping=1.0,
    ):
        super().__init__()
        self.steady_iterations = steady_iterations
        self.steady_damping = steady_damping
        self.grid = tuple(grid)
        self.width = width
        self.heads = heads
        self.predictor_pattern = tuple(predictor_pattern)
        self.diffusion_pattern = tuple(diffusion_pattern)
        self.readout_hidden = tuple(readout_hidden)
        self.warp_background = None if warp_background is None else tuple(warp_background)
        self.warp_order = tuple(warp_order)
        warped = self.warp_background is not None
        if heads < 1 or width % heads or any(n % w for n, w in zip(grid, WINDOW)):
            raise ValueError("Width must divide into the requested heads; the grid must tile by 4×4×3")
        if not self.predictor_pattern or not self.diffusion_pattern or not self.readout_hidden:
            raise ValueError("Each diagnostic profile needs at least one layer and readout width")
        if warped and (len(self.warp_background) != 3 or min(self.warp_background) < 2
                       or sorted(self.warp_order) != [0, 1, 2]):
            raise ValueError("Invalid density background or coordinate order")
        xyz = (positions(grid, 'cpu') + .5) / torch.tensor(grid)
        self.register_buffer("xyz", xyz, persistent=False)
        self.register_buffer("position", fourier(xyz, 4), persistent=False)
        self.geometry_encoder = GeometryEncoder(96, 4)
        self.conditions = mlp(CONDITIONS, 96, 64)
        self.initial = mlp(106, width, width)
        self.teacher_in = nn.Linear(133, width)
        self.teacher_windows = nn.ModuleList([
            WindowAttention(grid, width, heads, warped=warped),
            WindowAttention(grid, width, heads, (2, 2, 1), warped=warped),
        ])
        self.teacher_out = nn.Linear(width, width)
        self.predict_state = nn.LayerNorm(width)
        self.predict_geometry = nn.Linear(96, width)
        self.predict_position = nn.Linear(27, width)
        self.predict_condition = nn.Linear(64, width)
        self.predict_dt = nn.Linear(32, width, bias=False)
        self.geometry_q = nn.Linear(width, width)
        self.geometry_kv = nn.Linear(96, 2 * width)
        self.geometry_norm = nn.LayerNorm(width)
        self.geometry_out = nn.Linear(width, width)
        self.geometry_ffn = nn.Sequential(nn.LayerNorm(width), mlp(width, 2 * width, width))
        predict = {
            "local": lambda: WindowAttention(grid, width, heads, warped=warped),
            "shift": lambda: WindowAttention(grid, width, heads, (2, 2, 1), warped=warped),
            "global": lambda: GlobalAttention(grid, width, heads),
        }
        if any(kind not in predict for kind in self.predictor_pattern):
            raise ValueError("Unknown predictor layer kind")
        self.predict_layers = nn.ModuleList([predict[kind]() for kind in self.predictor_pattern])
        self.predict_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.diffusion_time = mlp(32, 96, width)
        self.diffusion_residual = nn.Linear(width, width)
        self.diffusion_candidate = nn.Linear(width, width)
        self.diffusion_geometry = nn.Linear(96, width)
        self.diffusion_condition = nn.Linear(64, width)
        self.diffusion_dt = nn.Linear(32, width, bias=False)
        diffuse = {
            "cross": lambda: WindowAttention(grid, width, heads, cross=True, warped=warped),
            "local": lambda: WindowAttention(grid, width, heads, warped=warped),
            "shift": lambda: WindowAttention(grid, width, heads, (2, 2, 1), warped=warped),
            "global": lambda: GlobalAttention(grid, width, heads),
        }
        if any(kind not in diffuse for kind in self.diffusion_pattern):
            raise ValueError("Unknown diffusion layer kind")
        self.diffusion_layers = nn.ModuleList([diffuse[kind]() for kind in self.diffusion_pattern])
        self.diffusion_out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.gate_candidate = nn.Linear(width, width)
        self.gate_residual = nn.Linear(width, width)
        self.gate_geometry = nn.Linear(96, width)
        self.gate_condition = nn.Linear(64, width)
        self.gate_dt = nn.Linear(32, width, bias=False)
        gate = {
            "local": lambda: WindowAttention(grid, width, heads, warped=warped),
            "shift": lambda: WindowAttention(grid, width, heads, (2, 2, 1), warped=warped),
            "global": lambda: GlobalAttention(grid, width, heads),
        }
        self.gate_layers = nn.ModuleList([
            gate["local"](), gate["shift"](), gate["global"](),
        ])
        self.gate_out = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 1),
        )
        readout = []
        inputs = width + 195
        for hidden in self.readout_hidden:
            readout.extend((nn.Linear(inputs, hidden), nn.SiLU()))
            inputs = hidden
        readout.append(nn.Linear(inputs, 5))
        self.coordinate_read = nn.Sequential(*readout)
        if warped:
            from latent_loop.warp import QUERY_FEATURES

            self.density = mlp(96 + 64 + 27 + 1, 96, 1)
            self.initial_warp = nn.Linear(32, width, bias=False)
            self.teacher_warp = nn.Linear(5, width, bias=False)
            self.predict_warp = nn.Linear(5, width, bias=False)
            self.diffusion_warp = nn.Linear(32, width, bias=False)
            self.gate_warp = nn.Linear(32, width, bias=False)
            self.coordinate_warp = nn.Linear(QUERY_FEATURES, 195, bias=False)
            for layer in (self.density[-1], self.initial_warp, self.teacher_warp,
                          self.predict_warp, self.diffusion_warp, self.gate_warp,
                          self.coordinate_warp):
                nn.init.zeros_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        self.register_buffer("latent_scale", torch.ones(width))
        self.register_buffer("residual_scale", torch.ones(width))
        self.register_buffer("latent_rms_limit", torch.tensor(float("inf")))
        self.register_buffer("gate_scale", torch.tensor(1.))
        self.register_buffer("schedule", torch.tensor([[0., 1.], [2 ** -.5, 2 ** -.5], [1., 0.]]))
        for head in (self.predict_out[-1], self.diffusion_out[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.zeros_(self.gate_out[-1].weight)
        nn.init.constant_(self.gate_out[-1].bias, -4.)

    def encode_conditions(self, case):
        geometry = GeometryGrid(
            self.xyz.new_zeros(3), torch.tensor(GEOMETRY_GRID, device=self.xyz.device),
            1 / 6, 4, 1 / 48, case["coarse"], case["parents"], case["fine"],
        )
        return self.geometry_encoder(geometry), self.conditions(case["condition"])

    def density_logits(self, code, condition, xyz, ids, weights, distance):
        geometry = self.read_geometry(code.coarse, code.fine.flatten(0, 1), ids, weights)
        return self.density(torch.cat((geometry, condition.expand(len(xyz), -1),
                                      fourier(xyz, 4), distance[:, None]), dim=-1)).flatten()

    def bind(self, case):
        code, condition = self.encode_conditions(case)
        sampled = self.read_geometry(code.coarse, code.fine.flatten(0, 1), case["gids"], case["gweights"])
        tokens = torch.cat((code.coarse, code.fine.flatten(0, 1), code.coarse.new_zeros(1, 96)))
        neighbor = case["gids"]
        bias = case["gweights"].clamp_min(1e-6).log()
        wet = case["wet"]
        if len(wet) != len(self.xyz):
            raise ValueError("Case does not match the latent grid")
        if self.warp_background and "site_features" not in case:
            raise ValueError("Bind the case coordinate map before using a warped checkpoint")
        warp = tuple(case[key] for key in ("site_features", "metric", "volume")) if self.warp_background else ()
        return Bound(code.coarse, code.fine.flatten(0, 1), sampled, tokens,
                     neighbor, bias, wet, condition, *warp)

    def config(self):
        return {
            "grid": self.grid,
            "width": self.width,
            "heads": self.heads,
            "predictor_pattern": self.predictor_pattern,
            "diffusion_pattern": self.diffusion_pattern,
            "readout_hidden": self.readout_hidden,
            "warp_background": self.warp_background,
            "warp_order": self.warp_order,
            "steady_iterations": self.steady_iterations,
            "steady_damping": self.steady_damping,
        }

    @staticmethod
    def read_geometry(coarse, fine, indices, weights):
        table = torch.cat((coarse, fine, coarse.new_zeros(1, 96)))
        return table[indices[:, 0]] + (table[indices[:, 1:]] * weights[:, 1:, None]).sum(1)

    @staticmethod
    def pack_field(values, observed):
        return torch.cat((values * observed, observed.expand_as(values)), -1)

    def initial_state(self, bound, values, observed):
        state = self.initial(torch.cat((self.pack_field(values, observed), bound.geometry), -1))
        if bound.site_features is not None:
            position, extra = self.position_features(bound)
            state = state + self.initial_warp(torch.cat((position, extra), -1))
        return state * bound.wet[:, None]

    def position_features(self, bound):
        if bound.site_features is None:
            return self.position, None
        return fourier(bound.site_features[:, :3], 4), bound.site_features[:, 3:]

    @staticmethod
    def spatial(layer, features, bound, context=None):
        if isinstance(layer, GlobalAttention):
            return layer(features, bound.wet, bound.volume)
        xyz = None if bound.site_features is None else bound.site_features[:, :3]
        return layer(features, bound.wet, context, xyz, bound.metric)

    def target_state(self, bound, values, observed):
        position, extra = self.position_features(bound)
        x = self.teacher_in(torch.cat((self.pack_field(values, observed), bound.geometry, position), -1))
        if extra is not None:
            x = x + self.teacher_warp(extra)
        for layer in self.teacher_windows:
            x = self.spatial(layer, x, bound)
        return self.teacher_out(x) * bound.wet[:, None]

    def geometry_attention(self, x, bound):
        head_width = self.width // 8
        q = self.geometry_q(self.geometry_norm(x)).reshape(-1, 1, 8, head_width)
        k, v = self.geometry_kv(bound.tokens).chunk(2, -1)
        k = k[bound.neighbors].reshape(-1, bound.neighbors.shape[-1], 8, head_width)
        v = v[bound.neighbors].reshape_as(k)
        scores = (q * k).sum(-1) * (head_width ** -.5)
        weights = (scores + bound.bias.to(q)[..., None]).softmax(dim=1)
        result = (weights[..., None] * v).sum(1).flatten(1)
        x = x + self.geometry_out(result)
        return (x + self.geometry_ffn(x)) * bound.wet[:, None]

    @staticmethod
    def scalar_features(dt):
        t = dt * (torch.pi * 2 ** torch.arange(16, device=dt.device))
        return torch.cat((t.sin(), t.cos()), -1)

    def candidate(self, state, bound, dt, steady=False):
        scale = steady + (1 - steady) * dt
        position, extra = self.position_features(bound)
        x = self.predict_state(state) + self.predict_geometry(bound.geometry) + self.predict_position(position)
        if extra is not None:
            x = x + self.predict_warp(extra)
        x = x + self.predict_condition(bound.conditions[None])
        x = x + (1 - steady) * self.predict_dt(self.scalar_features(dt)[None])
        x = self.geometry_attention(x, bound)
        for layer in self.predict_layers:
            x = self.spatial(layer, x, bound)
        return self.limit_state(state + scale * self.predict_out(x), bound.wet)

    def iterate_steady(self, state, bound, iterations, damping=None):
        if damping is None:
            damping = self.steady_damping
        dt = state.new_tensor(0.)
        for _ in range(max(1, iterations)):
            candidate = self.candidate(state, bound, dt, steady=True)
            state = state + damping * (candidate - state)
        return self.limit_state(state.detach(), bound.wet)

    def denoise(self, noisy, candidate, bound, dt, tau, steady=False):
        x = (self.diffusion_residual(noisy) + self.diffusion_candidate(candidate)
             + self.diffusion_geometry(bound.geometry) + self.diffusion_condition(bound.conditions[None])
             + self.diffusion_time(self.scalar_features(tau)[None]))
        x = x + (1 - steady) * self.diffusion_dt(self.scalar_features(dt)[None])
        if bound.site_features is not None:
            position, extra = self.position_features(bound)
            x = x + self.diffusion_warp(torch.cat((position, extra), -1))
        for layer in self.diffusion_layers:
            if isinstance(layer, WindowAttention) and layer.block.context_norm is not None:
                x = self.spatial(layer, x, bound, candidate)
            else:
                x = self.spatial(layer, x, bound)
        return self.diffusion_out(x) * bound.wet[:, None]

    def residual_from_noise(self, candidate, bound, dt, noise, steady=False):
        residual = noise
        for step, tau in enumerate((1., .5)):
            a, s = self.schedule[step].unbind()
            a_next, s_next = self.schedule[step + 1].unbind()
            v = self.denoise(residual, candidate, bound, dt, self.schedule.new_tensor(tau), steady)
            residual = (a_next * a + s_next * s) * residual + (s_next * a - a_next * s) * v
        return residual * bound.wet[:, None]

    def confidence_gate(self, candidate, residual, bound, dt, steady=False):
        position, extra = self.position_features(bound)
        x = (self.gate_candidate(candidate) + self.gate_residual(residual)
             + self.gate_geometry(bound.geometry) + self.gate_condition(bound.conditions[None]))
        x = x + (1 - steady) * self.gate_dt(self.scalar_features(dt)[None])
        if extra is not None:
            x = x + self.gate_warp(torch.cat((position, extra), -1))
        for layer in self.gate_layers:
            x = self.spatial(layer, x, bound)
        return torch.sigmoid(self.gate_out(x)) * bound.wet[:, None] * self.gate_scale

    def correction(self, candidate, bound, dt, noise, steady=False):
        residual = self.residual_from_noise(candidate, bound, dt, noise, steady)
        gate = self.confidence_gate(candidate, residual, bound, dt, steady)
        scale = steady + (1 - steady) * dt
        delta = scale * self.residual_scale * residual
        refined = self.limit_state(candidate + gate * delta, bound.wet)
        return refined, gate, delta

    def correct(self, candidate, bound, dt, noise, steady=False):
        return self.correction(candidate, bound, dt, noise, steady)[0]

    def limit_state(self, state, wet):
        state = state * wet[:, None]
        mean_square = state.float().square().sum() / (wet.sum().clamp_min(1) * self.width)
        rms = mean_square.clamp_min(1e-12).sqrt()
        return state * (self.latent_rms_limit / rms).clamp_max(1)

    def step(self, state, bound, dt, noise, steady=False) -> LatentStep:
        """@entry Advance the candidate state and refine the state used for queries."""
        next_state, query_state, confidence = self.step_with_gate(
            state, bound, dt, noise, steady,
        )
        return LatentStep(next_state, query_state)

    def step_with_gate(self, state, bound, dt, noise, steady=False):
        """@entry Advance the state and expose the residual-confidence gate."""
        if steady and self.steady_iterations > 1:
            state = self.iterate_steady(state, bound, self.steady_iterations, self.steady_damping)
        next_state = self.candidate(state, bound, dt, steady)
        query_state, confidence, _ = self.correction(next_state, bound, dt, noise, steady)
        return next_state, query_state, confidence

    def query(self, state, bound, query):
        """@entry Decode coordinates using the supplied query state's valid local stencil."""
        static, ids, weights = self.query_inputs(bound, query)
        return self.query_state(state, static, ids, weights)

    def query_inputs(self, bound, query):
        xyz, ids, weights, gids, gweights, wall, *warp = query
        geom = self.read_geometry(bound.coarse, bound.fine, gids, gweights)
        condition = bound.conditions.expand(len(xyz), -1)
        static = torch.cat((geom, fourier(xyz, 4), wall, condition), -1)
        if self.warp_background:
            static = static + self.coordinate_warp(warp[0])
        return static, ids, weights

    def query_state(self, state, static, ids, weights):
        local = (state[ids] * weights[..., None]).sum(-2)
        features = torch.cat((local, static), -1)
        values = self.coordinate_read(features)
        return torch.cat((values[:, :4], values[:, 4:].sigmoid()), -1)

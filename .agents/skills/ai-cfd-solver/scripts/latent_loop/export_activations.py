'''@entry Export real activations, attention weights and ensemble spread of the latent loop for the architecture page.'''
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

import latent_loop.network as net
from latent_loop.train import Case, load, noise_like

CHANNELS = (0, 1, 3, 4)  # u, v, p, vof
SKIPPED = ('geometry_encoder', 'teacher')
WEIGHTS = ('conditions.0', 'conditions.2', 'coordinate_read.0', 'coordinate_read.2', 'coordinate_read.4')
INPUTS = ('conditions.0', 'coordinate_read.0')


def numbers(tensor, digits=3):
    return np.round(tensor.detach().float().flatten().numpy(), digits).tolist()


def split(x, heads):
    return x.unflatten(-1, (heads, x.shape[-1] // heads)).transpose(-3, -2)


class Recorder:
    def __init__(self, model, pos, qpos, xyz):
        self.model, self.pos, self.qpos = model, pos, qpos
        self.xyz = xyz
        self.on = False
        self.context = None
        self.layers, self.attention = {}, {}

    def row(self, name, tensor):
        if name.startswith('coordinate_read'):
            return tensor[self.qpos]
        if tensor.ndim == 1:
            return tensor
        if tensor.ndim == 2 and tensor.shape[0] == 1:
            return tensor[0]
        if self.context is not None:
            kind, _, module = self.context
            flat = int(module.inverse[self.pos])
            if kind == 'window' and tensor.ndim == 3:
                w, i = divmod(flat, module.size)
                return tensor[w, i]
            if kind == 'global' and tensor.ndim == 2:
                return tensor[flat // module.size]
        if tensor.ndim == 2 and tensor.shape[0] == len(self.model.xyz):
            return tensor[self.pos]
        return None

    def hook(self, name):
        def run(module, inputs, output):
            if not self.on:
                return
            row = self.row(name, output)
            if row is None:
                return
            entry = dict(out=numbers(row), rms=float(output.float().square().mean().sqrt()))
            if name in INPUTS:
                entry['in'] = numbers(self.row(name, inputs[0]))
            self.layers.setdefault(name, []).append(entry)
        return run

    def enter(self, kind, name):
        def run(module, inputs):
            self.context = (kind, name, module)
        return run

    def leave(self, module, inputs, output):
        self.context = None

    def install(self):
        handles = []
        for name, module in self.model.named_modules():
            if not name or name.startswith(SKIPPED):
                continue
            if isinstance(module, (nn.Linear, nn.LayerNorm)):
                handles.append(module.register_forward_hook(self.hook(name)))
            if isinstance(module, (net.WindowAttention, net.GlobalAttention)):
                kind = 'global' if isinstance(module, net.GlobalAttention) else 'window'
                handles.append(module.register_forward_pre_hook(self.enter(kind, name)))
                handles.append(module.register_forward_hook(self.leave))
        return handles

    def spy(self, original):
        def attend(q, k, v, heads, bias=None):
            if self.on and self.context is not None:
                self.record(q, k, heads, bias)
            return original(q, k, v, heads, bias)
        return attend

    def record(self, q, k, heads, bias):
        kind, name, module = self.context
        qh, kh = split(q, heads), split(k, heads)
        scale = qh.shape[-1] ** -.5
        flat = int(module.inverse[self.pos])
        if kind == 'window':
            w, i = divmod(flat, module.size)
            scores = (qh[w] @ kh[w].transpose(-1, -2)) * scale
            if bias is not None:
                scores = scores + bias[w]
            weights = scores.softmax(-1)
            ids = module.order.reshape(-1, module.size)[w]
            entry = dict(kind='window', index=i, heads=heads, size=module.size, row=numbers(weights[:, i, :]),
                         mean=numbers(weights.mean(0)), xyz=numbers(self.xyz[ids], 3))
        else:
            c = flat // module.size
            scores = (qh[:, c:c + 1] @ kh.transpose(-1, -2)) * scale
            if bias is not None:
                scores = scores + bias
            weights = scores.softmax(-1)[:, 0]
            centers = self.xyz[module.order].reshape(-1, module.size, 3).mean(1)
            entry = dict(kind='global', index=c, heads=heads, row=numbers(weights), xyz=numbers(centers, 3))
        self.attention.setdefault(name, []).append(entry)

    def geometry(self, original):
        model = self.model

        def run(x, bound):
            if self.on:
                width = model.width // 8
                q = model.geometry_q(model.geometry_norm(x[self.pos:self.pos + 1])).reshape(1, 1, 8, width)
                k, _ = model.geometry_kv(bound.tokens).chunk(2, -1)
                ids = bound.neighbors[self.pos]
                k = k[ids].reshape(1, -1, 8, width)
                scores = (q * k).sum(-1) * width ** -.5
                weights = (scores + bound.bias[self.pos:self.pos + 1].to(q)[..., None]).softmax(dim=1)[0]
                self.attention.setdefault('geometry_attention', []).append(dict(
                    kind='geometry', heads=8, weights=numbers(weights), tokens=ids.tolist(),
                    coarse=len(bound.coarse), fine=len(bound.fine)))
            return original(x, bound)
        return run


def pick(xyz, case):
    candidates = (case.near if case.near.any() else case.valid).nonzero().flatten()
    q = int(candidates[len(candidates) // 2])
    distance = (xyz - case.query[0][q]).square().sum(-1) + (~case.static['wet']) * 1e9
    return int(distance.argmin()), q


def rmse(a, b, valid, channel):
    return float((a[valid][:, channel] - b[valid][:, channel]).square().mean().sqrt())


def query(model, case, state, bound):
    return model.query(state * model.latent_scale, bound, case.query)


def ensemble(model, case, candidate, bound, seeds):
    outputs = []
    for seed in range(seeds):
        corrected = model.correct(candidate, bound, case.dt, noise_like(candidate, seed), case.steady)
        outputs.append(query(model, case, corrected, bound))
    stack = torch.stack(outputs)
    return stack.mean(0), stack.std(0)


@torch.inference_mode()
def export(checkpoint, file, output, start, horizon, seeds):
    model = load(checkpoint, 'cpu')
    case = Case(file, 'cpu', model=model)
    xyz = model.xyz if case.warp is None else case.static['site_features'][:, :3]
    pos, qpos = pick(xyz, case)
    rec = Recorder(model, pos, qpos, xyz)
    rec.install()
    net.attend = rec.spy(net.attend)
    model.geometry_attention = rec.geometry(model.geometry_attention)
    steady = case.steady
    start = 0 if steady else start
    bound = model.bind(case.static)
    grid, _ = case.fields(start)
    state = torch.zeros(len(model.xyz), model.width) if steady else model.initial_state(bound, grid, case.observations())
    noise = noise_like(state, 0)
    steps = 1 if steady else horizon
    keep = {1} if steady else {1, max(horizon // 2, 1), horizon}
    rows, frames, elapsed = [], {}, []
    for step in range(1, steps + 1):
        capture = step == 1
        rec.on = capture
        begin = perf_counter()
        candidate = model.candidate(state, bound, case.dt, steady)
        corrected = model.correct(candidate, bound, case.dt, noise, steady)
        elapsed.append((perf_counter() - begin) * 1000)
        read_candidate = query(model, case, candidate, bound)
        read_corrected = query(model, case, corrected, bound)
        rec.on = False
        truth = case.fields(0 if steady else start + step)[1]
        rows.append(dict(step=step, candidate=[rmse(read_candidate, truth, case.valid, c) for c in (0, 1, 3)],
                         corrected=[rmse(read_corrected, truth, case.valid, c) for c in (0, 1, 3)]))
        if step in keep:
            mean, std = ensemble(model, case, candidate, bound, seeds)
            frames[step] = dict(candidate=numbers(read_candidate[:, CHANNELS]), corrected=numbers(read_corrected[:, CHANNELS]),
                                mean=numbers(mean[:, CHANNELS]), std=numbers(std[:, CHANNELS]),
                                truth=numbers(truth[:, CHANNELS]))
        state = candidate
        print(case.name, step, rows[-1]['candidate'], rows[-1]['corrected'], flush=True)
    weights = {n: dict(shape=list(m.weight.shape), w=numbers(m.weight)) for n, m in model.named_modules() if n in WEIGHTS}
    result = dict(case=case.name, steady=steady, checkpoint=str(checkpoint), grid=list(model.grid), width=model.width,
                  params=sum(p.numel() for p in model.parameters()), pos=pos, pos_xyz=numbers(xyz[pos], 4),
                  query_index=qpos, query_xyz=numbers(case.query[0][qpos], 4), seeds=seeds, start=start,
                  dt=float(case.dt), step_ms_cpu=float(np.median(elapsed)), channels=['u', 'v', 'p', 'vof'],
                  points=dict(xyz=numbers(case.query[0], 4), valid=case.valid.int().tolist()),
                  layers=rec.layers, attention=rec.attention, weights=weights, rows=rows, frames=frames)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, separators=(',', ':'), allow_nan=False))
    print('wrote', output, output.stat().st_size, 'layers', len(rec.layers), 'attention', len(rec.attention))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('file', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--start', type=int, default=120)
    parser.add_argument('--horizon', type=int, default=30)
    parser.add_argument('--seeds', type=int, default=8)
    args = parser.parse_args()
    export(args.checkpoint, args.file, args.output, args.start, args.horizon, args.seeds)

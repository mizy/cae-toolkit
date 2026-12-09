"""@entry Fit one point-conditioned volume diffusion graph on registered reference fields."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CONTEXT_WIDTH = 41
CHANNELS = 5


def prepare(folder, series, rng, limit):
    archive = json.loads((folder / "result.json").read_text())
    view = archive["view"]
    phase = view.get("phase_model") == "water-air"
    width = 5 if phase else 4
    nx, ny, nz = view["dims"]
    wet = np.fromfile(folder / "wet-indices.u32", "<u4").astype(np.int64)
    n = len(wet)
    slices = len(view["times_s"])
    source, target = (np.memmap(folder / (key + ".f32"), "<f4", mode="r", shape=(slices, n, width))
                      for key in (series, archive["reference"]))
    frame, row = np.divmod(rng.choice(n * slices, min(limit, n * slices), replace=False), n)
    cells = wet[row]
    x, y, z = cells % nx, cells // nx % ny, cells // (nx * ny)
    xyz = np.stack(((x + .5) / nx, (y + .5) / ny, (z + .5) / nz), axis=1)
    row_at = np.full(nx * ny * nz, -1, dtype=np.int32)
    row_at[wet] = np.arange(n)
    context = np.zeros((len(row), CONTEXT_WIDTH), dtype=np.float32)
    truth = np.zeros((len(row), CHANNELS), dtype=np.float32)
    scale = np.ones(width, np.float32)
    if phase:
        scale[:3] = view["velocity_scale_m_s"]
        scale[3] = 1000 * 9.80665 * ny * view["spacing_m"][1]
    anchor = source[frame, row]
    context[:, :width] = anchor / scale
    truth[:, :width] = target[frame, row] / scale
    directions = [(-1, x > 0), (1, x + 1 < nx), (-nx, y > 0), (nx, y + 1 < ny),
                  (-nx * ny, z > 0), (nx * ny, z + 1 < nz)]
    for direction, (offset, valid) in enumerate(directions):
        neighbor = row_at[np.where(valid, cells + offset, cells)]
        valid &= neighbor >= 0
        start = CHANNELS * (direction + 1)
        context[valid, start:start + width] = (source[frame[valid], neighbor[valid]] - anchor[valid]) / scale
    context[:, 35:38] = xyz
    context[:, 38:] = [phase, math.log(view["velocity_scale_m_s"]), math.log(view["spacing_m"][0])]
    noise = (np.sin(2 * np.pi * (xyz @ [3, 2, 1])[:, None] + np.arange(CHANNELS)) +
             np.cos(2 * np.pi * (xyz @ [7, -3, 2])[:, None] + 2 * np.arange(CHANNELS)))
    if not np.isfinite(context).all() or not np.isfinite(truth).all():
        raise ValueError(f"Non-finite archived fields in {folder}")
    return context, truth, noise.astype(np.float32)


class SharedFieldDiffusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(CONTEXT_WIDTH, 48), nn.SiLU(), nn.Linear(48, 48))
        self.noisy = nn.Linear(CHANNELS, 48)
        self.time = nn.Linear(2, 48, bias=False)
        self.output = nn.Sequential(nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, CHANNELS))
        self.register_buffer("schedule", torch.tensor([[0., 1.], [.8, .6], [1., 0.]]))
        self.register_buffer("scale", torch.ones(CHANNELS))
        self.register_buffer("phase_labels", torch.tensor(0.))
        self.register_buffer("context_center", torch.zeros(CONTEXT_WIDTH))
        self.register_buffer("context_scale", torch.ones(CONTEXT_WIDTH))

    def encode(self, context):
        standardized = (context - self.context_center) / self.context_scale
        features = self.condition(standardized.clamp(-4, 4))
        # Reduce extrapolated corrections when coarse values or operating conditions leave the training range.
        operating = standardized[:, 38:41].abs().amax(-1, keepdim=True)
        physical = standardized[:, :4].abs().amax(-1, keepdim=True)
        trust = (1 - (torch.maximum(operating, physical) - 3).clamp_min(0) / 2).clamp(0, 1)
        return features, trust

    def denoise(self, encoded, noisy, time):
        return self.output(encoded + self.noisy(noisy) + self.time(time))

    def forward(self, context, noise):
        encoded, trust = self.encode(context)
        residual = torch.stack((noise, -noise))
        for step in range(2):
            time = self.schedule[step]
            alpha, sigma = time.unbind()
            next_alpha, next_sigma = self.schedule[step + 1].unbind()
            v = self.denoise(encoded, residual, time)
            residual = (next_alpha * alpha + next_sigma * sigma) * residual + (next_sigma * alpha - next_alpha * sigma) * v
        anchor = context[:, :CHANNELS]
        correction = trust * self.scale * residual.mean(0).clamp(-3, 3)
        phase = context[:, 38:39]
        values = anchor + correction
        alpha = (anchor[:, 4:5] + phase * self.phase_labels * correction[:, 4:5]).clamp(0, 1)
        return torch.cat((values[:, :4], alpha * phase), dim=-1)


def fit(paths, destination, device, steps):
    torch.manual_seed(42)
    cases = [np.load(path) for path in paths]
    count = min(len(case["context"]) for case in cases)
    context, truth = (torch.from_numpy(np.stack([case[key][:count] for case in cases])).to(device)
                      for key in ("context", "truth"))
    model = SharedFieldDiffusion().to(device)
    residual = truth - context[..., :CHANNELS]
    model.scale.copy_(residual.square().mean((0, 1)).sqrt().clamp(.001, 1.0))
    model.phase_labels.copy_(context[..., 38].amax())
    model.context_center.copy_(context.mean((0, 1)))
    model.context_scale.copy_(context.std((0, 1)).clamp_min(.1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0001)
    for step in range(steps):
        group = torch.randint(len(context), (2048,), device=device)
        row = torch.randint(context.shape[1], (2048,), device=device)
        inputs, expected = context[group, row], truth[group, row]
        target = residual[group, row] / model.scale
        time = model.schedule[torch.randint(2, (len(row),), device=device)]
        alpha, sigma = time[:, :1], time[:, 1:]
        mask = torch.cat((torch.ones_like(inputs[:, :4]), inputs[:, 38:39]), dim=-1)
        noise = torch.randn_like(target)
        encoded, _ = model.encode(inputs)
        estimate = model.denoise(encoded, alpha * target + sigma * noise, time)
        signal_loss = ((estimate - (alpha * noise - sigma * target)).square() * mask).mean()
        field_loss = (F.smooth_l1_loss((model(inputs, noise) - expected) / model.scale,
                                     torch.zeros_like(expected), reduction="none") * mask).mean()
        loss = signal_loss + field_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if step == 0 or (step + 1) % 100 == 0:
            print(json.dumps({"step": step + 1, "loss": float(loss.detach())}), flush=True)
    torch.save(model.cpu().state_dict(), destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("prepare")
    register.add_argument("archive", type=Path)
    register.add_argument("prediction")
    register.add_argument("output", type=Path)
    register.add_argument("--points", type=int, default=20000)
    train = commands.add_parser("fit")
    train.add_argument("output", type=Path)
    train.add_argument("samples", type=Path, nargs="+")
    train.add_argument("--device", default="cuda")
    train.add_argument("--steps", type=int, default=1000)
    export = commands.add_parser("export")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        context, truth, noise = prepare(args.archive, args.prediction, np.random.default_rng(42), args.points)
        np.savez_compressed(args.output, context=context, truth=truth, noise=noise)
    elif args.command == "fit":
        fit(args.samples, args.output, args.device, args.steps)
    else:
        model = SharedFieldDiffusion().eval()
        model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cpu"))
        args.output.mkdir(parents=True, exist_ok=True)
        graph = args.output / "decoder.onnx"
        torch.onnx.export(model, (torch.zeros(2, CONTEXT_WIDTH), torch.zeros(2, CHANNELS)), graph,
                          input_names=["context", "noise"], output_names=["field"], opset_version=17, dynamo=False,
                          dynamic_axes={key: {0: "points"} for key in ("context", "noise", "field")})
        (args.output / "decoder.json").write_text(json.dumps({
            "format": "ai-cfd-shared-field-diffusion-v1", "sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
            "phaseLabels": bool(model.phase_labels), "denoiseSteps": 2,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()

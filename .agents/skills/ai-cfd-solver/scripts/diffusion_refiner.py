"""Two-frame latent diffusion correction for a frozen AI CFD solver."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from ai_cfd import save_checkpoint
from case_data import read_case
from latent_solver import LatentSolver
from torch import nn

FORMAT = "ai-cfd-two-frame-refiner-v1"
SIGNAL_POWER = (0.0, 0.85)
CHANNELS = ("u_over_U", "v_over_U", "w_over_U", "Cp")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


class VolumeQueries:
    """Cache geometry-only interpolation for one set of coordinates."""

    def __init__(self, network, xyz):
        self.xyz = xyz
        self.indices, self.weights = network.net.stencil(xyz, network.bounds)
        self.detail = network.boundary.at(xyz) if network.boundary is not None else None

    def __call__(self, frame):
        net = frame.network.net
        features = frame.network.interpolate_features(
            frame.z, self.xyz, self.indices, self.weights, self.detail
        )
        return torch.cat((net.velocity(features), net.pressure(features)), dim=-1)


def initial_frame(model, case):
    initial = case.get("initial_uniform")
    if initial is None:
        initial = case["initial_xyz"], case["initial_values"]
    frame = model.bind(case).start(initial)
    if frame.network.use_invariant_readout:
        raise ValueError("The refiner requires a checkpoint with dynamic pressure")
    return frame


def base_pair(current, dt, controls):
    first = current.step(dt[0], controls[0])
    return first, first.step(dt[1], controls[1])


class TwoFrameRefiner(nn.Module):
    def __init__(self, basis, width, hidden=32):
        super().__init__()
        rank = len(basis)
        condition_size = 5 * width + 4 * rank + 5 + 2 * 6
        self.hidden = hidden
        self.register_buffer("basis", basis)
        self.register_buffer("center", torch.zeros(condition_size))
        self.register_buffer("spread", torch.ones(condition_size))
        self.register_buffer("scale", torch.ones(2, rank))
        self.denoiser = nn.Sequential(
            nn.Linear(condition_size + 2 * rank + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * rank),
        )

    def context(self, recent, draft, conditions, dt, controls):
        states = torch.stack([frame.z for frame in (*recent, *draft)])
        projected = states.flatten(1) @ self.basis.T
        return torch.cat(
            (
                states.mean(1).flatten(),
                projected.flatten(),
                draft[0].network.geometry.mean(0),
                conditions,
                torch.cat((dt[:, None], controls), dim=-1).flatten(),
            )
        )

    def forward(self, noisy, context, power):
        context = ((context - self.center) / self.spread).clamp(-3, 3)
        inputs = torch.cat((noisy.flatten(-2), context, power[..., None]), dim=-1)
        return self.denoiser(inputs).reshape_as(noisy)

    def correct(self, recent, draft, conditions, dt, controls, generator):
        """@entry Return two corrected coordinate-queryable FieldFrame objects."""
        context = self.context(recent, draft, conditions, dt, controls)
        noise = torch.randn(
            self.scale.shape,
            generator=generator,
            dtype=context.dtype,
            device=context.device,
        )
        noisy = noise
        for level, next_level in zip(
            SIGNAL_POWER, (*SIGNAL_POWER[1:], 1.0), strict=True
        ):
            power = context.new_tensor(level)
            signal, sigma = power.sqrt(), (1 - power).sqrt()
            velocity = self(noisy, context, power)
            clean = signal * noisy - sigma * velocity
            estimated_noise = sigma * noisy + signal * velocity
            noisy = next_level**0.5 * clean + (1 - next_level) ** 0.5 * estimated_noise
        delta = (noisy.clamp(-3, 3) * self.scale) @ self.basis
        return tuple(
            replace(frame, z=frame.z + change.reshape_as(frame.z))
            for frame, change in zip(draft, delta, strict=True)
        )


def inverse_targets(case, frames, query, steps):
    """Fit residual latents using velocity and Cp supervision through the frozen decoder."""
    base = torch.stack([query(frame) for frame in frames[1:]])
    truth = case["volume"][1:]
    if not torch.isfinite(truth).all():
        raise ValueError("Fit requires finite u, v, w and Cp at every training point")
    floor = truth.new_tensor([0.01, 0.01, 0.01, 0.10])
    scale = (base - truth).square().mean(dim=(0, 1)).sqrt().maximum(floor)
    delta = nn.Parameter(
        torch.zeros_like(torch.stack([frame.z for frame in frames[1:]]))
    )
    optimizer = torch.optim.AdamW([delta], lr=0.05)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = torch.stack(
            [
                query(replace(frame, z=frame.z + dz))
                for frame, dz in zip(frames[1:], delta, strict=True)
            ]
        )
        loss = (
            (prediction - truth) / scale
        ).square().mean() + 0.01 * delta.square().mean()
        loss.backward()
        optimizer.step()
    return delta.detach()


def load_trajectory(path, controls_path):
    case = read_case(path)
    if controls_path is not None:
        prescribed = torch.as_tensor(
            json.loads(controls_path.read_text()), dtype=case["controls"].dtype
        )
        if (
            prescribed.shape != case["controls"].shape
            or not prescribed.isfinite().all()
        ):
            raise ValueError(
                "Prescribed controls must match the trajectory's [step, 5] shape"
            )
        case["controls"] = prescribed
    return case


def frozen_base(path):
    model = LatentSolver.from_checkpoint(path).requires_grad_(False)
    if not model.supervised["volume"].all():
        raise ValueError("Base checkpoint must supervise u, v, w and Cp")
    return model


def fit(args):
    """@entry Fit only the residual model with training trajectories."""
    torch.manual_seed(args.seed)
    start = perf_counter()
    model = frozen_base(args.base)
    prescribed = args.controls or [None] * len(args.cases)
    if len(prescribed) != len(args.cases):
        raise ValueError("Provide exactly one controls file per training trajectory")
    trajectories, deltas = [], []
    for path, override in zip(args.cases, prescribed, strict=True):
        case = load_trajectory(path, override)
        if len(case["times"]) < 3 or not len(case["volume_xyz"]):
            raise ValueError(
                "Each training trajectory needs at least three observed frames"
            )
        dt = case["times"].diff()
        with torch.no_grad():
            frames = [initial_frame(model, case)]
            query = VolumeQueries(frames[0].network, case["volume_xyz"])
            for step, control in zip(dt, case["controls"], strict=True):
                frames.append(frames[-1].step(step, control))
        delta = inverse_targets(case, frames, query, args.inverse_steps)
        deltas.append(delta.flatten(1))
        trajectories.append((case, frames, dt, delta))
    _, _, right = torch.linalg.svd(torch.cat(deltas), full_matrices=False)
    if args.rank > len(right):
        raise ValueError(
            "Rank exceeds the number of available latent residual directions"
        )
    refiner = TwoFrameRefiner(
        right[: args.rank].clone(), model.config["width"], args.hidden
    )
    targets, context = [], []
    for case, frames, dt, delta in trajectories:
        for i in range(len(frames) - 2):
            context.append(
                refiner.context(
                    (frames[max(0, i - 1)], frames[i]),
                    frames[i + 1 : i + 3],
                    case["conditions"],
                    dt[i : i + 2],
                    case["controls"][i : i + 2],
                )
            )
            targets.append(delta[i : i + 2].flatten(1) @ refiner.basis.T)
    context, targets = torch.stack(context), torch.stack(targets)
    refiner.center.copy_(context.mean(0))
    refiner.spread.copy_(context.std(0, unbiased=False).clamp_min(0.05))
    refiner.scale.copy_(targets.square().mean(0).sqrt().clamp_min(0.05))
    clean = targets / refiner.scale
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=0.002)
    levels = clean.new_tensor(SIGNAL_POWER)
    loss_history = []
    for i in range(args.updates):
        levels_per_block = levels[(torch.arange(len(clean)) + i) % len(levels)]
        signal = levels_per_block.sqrt()[:, None, None]
        sigma = (1 - levels_per_block).sqrt()[:, None, None]
        noise = torch.randn_like(clean)
        noisy = signal * clean + sigma * noise
        target = signal * noise - sigma * clean
        loss = (refiner(noisy, context, levels_per_block) - target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())
    receipt = {
        "seed": args.seed,
        "train_cases": {str(path): fingerprint(path) for path in args.cases},
        "fit_controls": [fingerprint(p) if p is not None else None for p in prescribed],
        "train_windows": len(clean),
        "train_future_frames": [len(frames) - 1 for _, frames, _, _ in trajectories],
        "parameter_count": sum(p.numel() for p in refiner.parameters()),
        "inverse_steps": args.inverse_steps,
        "updates": args.updates,
        "denoise_signal_power": SIGNAL_POWER,
        "first_20_loss_mean": sum(loss_history[:20]) / len(loss_history[:20]),
        "last_20_loss_mean": sum(loss_history[-20:]) / len(loss_history[-20:]),
        "fit_seconds": perf_counter() - start,
    }
    save_checkpoint(
        args.output,
        {
            "format": FORMAT,
            "base_sha256": fingerprint(args.base),
            "width": model.config["width"],
            "hidden": args.hidden,
            "state": refiner.state_dict(),
            "fit": receipt,
        },
    )
    print(json.dumps(receipt, allow_nan=False))


def load_refiner(path, base_path):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["format"] != FORMAT or ck["base_sha256"] != fingerprint(base_path):
        raise ValueError("Refiner checkpoint does not match the frozen base weights")
    model = TwoFrameRefiner(ck["state"]["basis"], ck["width"], ck["hidden"])
    model.load_state_dict(ck["state"])
    return model.eval(), ck["fit"]


def rollout_frames(
    initial, dt, controls, conditions, refiner=None, *, feedback=True, seed=42
):
    """@entry Forecast from one initial observation, without reading future labels."""
    current = previous = initial
    if refiner is None:
        for step, control in zip(dt, controls, strict=True):
            current = current.step(step, control)
            yield current
        return
    generator = torch.Generator(device=initial.z.device).manual_seed(seed)
    for i in range(0, len(dt), 2):
        count = min(2, len(dt) - i)
        # For an odd horizon, discard the extra draft after the trained head runs.
        indices = [i, min(i + 1, len(dt) - 1)]
        pair_dt, pair_controls = dt[indices], controls[indices]
        draft = base_pair(current, pair_dt, pair_controls)
        corrected = refiner.correct(
            (previous, current), draft, conditions, pair_dt, pair_controls, generator
        )
        yield from corrected[:count]
        previous, current = corrected if feedback else draft


def error_report(pred, truth):
    squared = (pred - truth).double().square()

    def scores(values):
        channels = dict(
            zip(CHANNELS, values.mean(dim=(0, 1)).sqrt().tolist(), strict=True)
        )
        channels["velocity_vector_rmse_over_U"] = (
            values[..., :3].sum(-1).mean().sqrt().item()
        )
        return channels

    return {
        "all": scores(squared),
        "intervals": {
            f"{first}-{last}": scores(squared[first - 1 : last])
            for first, last in ((1, 2), (1, 5), (6, 20), (8, 20))
            if last <= len(pred)
        },
        "by_frame": [scores(frame[None]) for frame in squared],
    }


@torch.inference_mode()
def evaluate(args):
    """@entry Evaluate same-init base and residual correction with paired CPU timing."""
    model = frozen_base(args.base)
    refiner, receipt = load_refiner(args.refiner, args.base)
    if fingerprint(args.case) in receipt["train_cases"].values():
        raise ValueError("Evaluation must use a trajectory excluded from fitting")
    case = load_trajectory(args.case, args.controls)
    frame = initial_frame(model, case)
    query = VolumeQueries(frame.network, case["volume_xyz"])
    torch.testing.assert_close(
        query(frame), frame.network.query(frame.z, query.xyz, "volume")
    )
    dt = case["times"].diff()

    def predict(horizon, name):
        controls = (
            case["controls"] if name != "nominal_control_base" else original_controls
        )
        frames = rollout_frames(
            frame,
            dt[:horizon],
            controls[:horizon],
            case["conditions"],
            refiner
            if name in ("diffusion_feedback", "diffusion_readout_only")
            else None,
            feedback=name != "diffusion_readout_only",
            seed=args.sample_seed,
        )
        return torch.stack([query(future) for future in frames])

    names = ["base", "diffusion_feedback", "diffusion_readout_only"]
    if args.controls:
        original_controls = read_case(args.case)["controls"]
        names.append("nominal_control_base")
    predictions = {name: predict(len(dt), name) for name in names}
    torch.testing.assert_close(
        predictions["diffusion_feedback"][:2], predictions["diffusion_readout_only"][:2]
    )
    feedback_changes_later_frames = len(dt) > 2 and not torch.equal(
        predictions["diffusion_feedback"][2:],
        predictions["diffusion_readout_only"][2:],
    )
    timing = {}
    timed = names[:2]
    for horizon in sorted({min(2, len(dt)), len(dt)}):
        times = {name: [] for name in timed}
        for name in timed:
            predict(horizon, name)
        for i in range(args.repeats):
            for name in timed if i % 2 == 0 else reversed(timed):
                start = perf_counter()
                predict(horizon, name)
                times[name].append(1000 * (perf_counter() - start))
        timing[str(horizon)] = {
            name: dict(
                zip(
                    ("p10_ms", "median_ms", "p90_ms"),
                    torch.quantile(
                        torch.tensor(values), torch.tensor([0.1, 0.5, 0.9])
                    ).tolist(),
                    strict=True,
                ),
                repeats=args.repeats,
            )
            for name, values in times.items()
        }
    report = {
        "case": str(args.case),
        "case_sha256": fingerprint(args.case),
        "controls_sha256": fingerprint(args.controls) if args.controls else None,
        "base_sha256": fingerprint(args.base),
        "refiner_sha256": fingerprint(args.refiner),
        "fit": receipt,
        "sample_seed": args.sample_seed,
        "volume_points": len(query.xyz),
        "feedback_changes_later_frames": feedback_changes_later_frames,
        "time_nondimensional": case["times"][1:].tolist(),
        "prescribed_controls": case["controls"].tolist(),
        "errors": {
            name: error_report(pred, case["volume"][1:])
            for name, pred in predictions.items()
        },
        "timing": timing,
        "timing_scope": "Warm CPU, one thread, physical queries included. Input, initial-state and geometry preparation excluded.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({name: stats["all"] for name, stats in report["errors"].items()}))


def main():
    """@entry Run the isolated field-refinement training or validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("cases", nargs="+", type=Path)
    train.add_argument("--controls", nargs="+", type=Path)
    for name, default in (
        ("seed", 42),
        ("rank", 6),
        ("hidden", 32),
        ("updates", 400),
        ("inverse-steps", 40),
    ):
        train.add_argument("--" + name, type=int, default=default)
    test = commands.add_parser("evaluate")
    test.add_argument("case", type=Path)
    test.add_argument("--controls", type=Path)
    test.add_argument("--refiner", type=Path, required=True)
    test.add_argument("--sample-seed", type=int, default=42)
    test.add_argument("--repeats", type=int, default=10)
    for command in (train, test):
        command.add_argument("--base", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    sizes = (
        (args.rank, args.hidden, args.updates, args.inverse_steps)
        if args.command == "train"
        else (args.repeats,)
    )
    if min(sizes) < 1:
        parser.error("Model sizes, update counts and repeats must be positive")
    (fit if args.command == "train" else evaluate)(args)


if __name__ == "__main__":
    main()

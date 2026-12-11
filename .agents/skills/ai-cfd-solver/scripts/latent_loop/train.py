"""@entry Fit and score one latent predict–correct model on registered CFD data."""

import argparse
from contextlib import nullcontext
from functools import lru_cache
import json
import math
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from latent_loop.network import LatentLoop, PROFILES

QUERY = ("xyz", "qids", "qweights", "qgids", "qgweights", "wall")
STATIC = ("coarse", "parents", "fine", "gids", "gweights", "wet", "condition")
CHANNEL_WEIGHTS = (1., 2.5, 1.5, .5, 1.)
DIRECTION_COSINE_WEIGHT = .1
DIRECTION_ANGLE_WEIGHT = .075
NEAR_WAKE_DIRECTION_MULTIPLIER = 2.


class Case:
    def __init__(self, file, device, *, compact=False, model=None):
        self.name = file.stem
        self.device = torch.device(device)
        with np.load(file, allow_pickle=False) as data:
            self.samples = torch.from_numpy(data["source"])
            if compact:
                self.samples = self.samples.half()
            self.ids = torch.from_numpy(data["sample_ids"]).to(device)
            self.weights = torch.from_numpy(data["sample_weights"]).to(device)
            self.labels = torch.from_numpy(data["qsource"]).to(device)
            self.measure = torch.from_numpy(data["measure"]).to(device)
            self.time = float(data["seconds"])
            self.dt = torch.tensor(float(data["dt"]), device=device)
            self.steady = bool(data["steady"])
            self.channel = torch.from_numpy(data["channels"]).to(device)
            self.probe = int(data["probe"])
            self.static = {key: torch.from_numpy(data[key]).to(device) for key in STATIC}
            self.query = tuple(torch.from_numpy(data[key]).to(device) for key in QUERY)
            self.valid = torch.from_numpy(data["qvalid"]).to(device)
            self.near = torch.from_numpy(data["near"]).to(device) & self.valid
            self.wake = torch.from_numpy(data["wake"]).to(device) & self.valid
            self.speed = float(data["speed"])
        self.underbody = self.underbody_points()
        self.warp = None
        if model is not None and model.warp_background:
            from latent_loop.warp_cases import bind_case

            bind_case(self, model)

    def fields(self, index):
        values = self.samples[index].to(device=self.device, dtype=torch.float32)
        grid = (values[self.ids] * self.weights[..., None]).sum(1)
        return grid, values[self.labels]

    def observations(self):
        return self.static["wet"][:, None] * self.channel

    def underbody_points(self):
        if not any(source in self.name for source in ("-ahmedml-", "-windsorml-", "-flow360-windsor")):
            return torch.zeros_like(self.near)
        xyz, *_, wall = self.query
        below = self.near & (wall[:, 3] > 0) & (wall[:, 6] < -.5)
        if below.any():
            # Keep the low, downward-facing sampled wall patches on vehicle cases.
            wall_height = xyz[:, 2] + wall[:, 3]
            below &= wall_height <= wall_height[below].median() + .03
        return below

    def points(self, count, sampling="legacy"):
        local = (self.near | self.wake)
        probability = (self.measure + 1e-8) * self.valid
        if sampling != "legacy":
            if sampling == "mixed":
                regions = [(local, count // 3)]
            else:
                regions = [(self.underbody, count // 6), (self.near, count // 6), (self.wake, count // 6)]
            indices = sample_query_points(probability, self.valid, count, regions)
            return indices, tuple(q[indices] for q in self.query)
        global_ids = torch.multinomial(probability, min(count, int(self.valid.sum())), replacement=False)
        regional = local.nonzero().flatten()
        if len(regional):
            regional = regional[torch.randperm(len(regional), device=self.device)[:count // 2]]
            indices = torch.cat((global_ids, regional))
        else:
            indices = global_ids
        return indices, tuple(q[indices] for q in self.query)


def sample_query_points(probability, valid, count, regions):
    """Fill a fixed, unique point budget, returning unused regional quotas to the domain."""
    available = valid.clone()
    remaining = min(count, int(available.sum()))
    selected = []
    for mask, budget in (*regions, (valid, count)):
        candidates = available & mask
        take = min(budget, remaining, int(candidates.sum()))
        if take:
            points = torch.multinomial(probability * candidates, take, replacement=False)
            selected.append(points)
            available[points] = False
            remaining -= take
    return torch.cat(selected) if selected else torch.empty(0, dtype=torch.long, device=valid.device)


def field_loss(prediction, target, channel):
    weights = channel * channel.new_tensor(CHANNEL_WEIGHTS)
    return (F.smooth_l1_loss(prediction.float(), target, beta=.08, reduction="none") * weights).mean()


def direction_loss(prediction, target, channel, measure, near, wake):
    active = channel[:3] > 0
    predicted = torch.where(active, prediction[:, :3], torch.zeros_like(prediction[:, :3]))
    truth = torch.where(active, target[:, :3], torch.zeros_like(target[:, :3]))
    predicted_norm = predicted.square().sum(-1).sqrt()
    truth_norm = truth.square().sum(-1).sqrt()
    comparable = (predicted_norm > 2e-2) & (truth_norm > 2e-2)
    if not comparable.any():
        zero = prediction.new_zeros(())
        return zero, zero
    cosine = ((predicted * truth).sum(-1) /
              (predicted_norm * truth_norm).clamp_min(1e-6)).clamp(-1, 1)
    angle = torch.acos(cosine.clamp(-1 + 1e-3, 1 - 1e-3)) / torch.pi
    weights = measure * (1 + NEAR_WAKE_DIRECTION_MULTIPLIER *
                         (near.float() + wake.float())) * comparable
    total = weights.sum().clamp_min(1e-12)
    return (((1 - cosine) * weights).sum() / total,
            ((angle * weights).sum() / total))


def wake_change_loss(before, after, truth_before, truth_after, wake):
    predicted_change = after[:, 1].float() - before[:, 1].float()
    observed_change = truth_after[:, 1] - truth_before[:, 1]
    # Keep slow windows in the mix and give strong transverse motion a larger
    # contribution than the almost-steady bulk flow.
    weight = (1 + 3 * wake.float()) * (1 + (observed_change.abs() / .04).clamp(max=4))
    error = F.smooth_l1_loss(predicted_change, observed_change, beta=.025, reduction="none")
    return (weight * error).mean()


def shuffled_cycle(files, rng):
    while files:
        order = list(files)
        rng.shuffle(order)
        yield from order


def training_draws(steady, transient, steps, rng, transient_share=1 / 3):
    steady_draw = shuffled_cycle(steady, rng)
    transient_draw = shuffled_cycle(transient, rng)
    carry = 0.0
    for index in range(steps):
        carry += transient_share
        if transient and (not steady or carry >= 1):
            carry -= 1
            yield next(transient_draw)
        else:
            yield next(steady_draw)


def state_loss(state, target, wet):
    return ((state.float() - target).square() * wet[:, None]).mean()


def gate_calibration_loss(gate, candidate, delta, target, wet, open_target=.25):
    before = (candidate.float() - target.float()).square().mean(-1)
    corrected = candidate.float() + delta.float()
    after = (corrected - target.float()).square().mean(-1)
    improvement = ((before - after) / before.clamp_min(1e-6)).clamp(-1, 1)
    importance = (before / before[wet].mean().clamp_min(1e-6)).clamp(0, 1)
    expected = torch.sigmoid(12 * improvement) * importance
    calibration = (
        (gate[:, 0].float() - expected.detach()).square() * wet.float()
    ).sum() / wet.sum().clamp_min(1)
    openness = (gate[wet].float().mean() - open_target).square()
    return calibration, openness, expected[wet].mean()


def velocity_regression_guard(candidate, corrected, target, channel, measure):
    active = channel[:3].float()
    candidate_error = (
        (candidate[:, :3].float() - target[:, :3]).square() * active
    ).sum(-1) / active.sum().clamp_min(1)
    corrected_error = (
        (corrected[:, :3].float() - target[:, :3]).square() * active
    ).sum(-1) / active.sum().clamp_min(1)
    weight = measure.float()
    return ((corrected_error - candidate_error).relu() * weight).sum() / weight.sum().clamp_min(1e-12)


def delta_scale_loss(predicted_delta, target_delta, wet):
    predicted_rms = predicted_delta[wet].float().square().mean().sqrt().clamp_min(1e-8)
    target_rms = target_delta[wet].float().square().mean().sqrt().clamp_min(1e-8)
    return torch.log(predicted_rms / target_rms).square()


def latent_direction_loss(predicted_delta, target_delta, wet):
    predicted = predicted_delta[wet].float().flatten()
    target = target_delta[wet].float().flatten()
    cosine = (
        (predicted * target).sum()
        / (predicted.norm() * target.norm()).clamp_min(1e-8)
    ).clamp(-1, 1)
    return 1 - cosine


def steady_fixed_point_loss(state, predict, wet):
    residual = (predict - state)[wet].float()
    target = predict.detach()[wet].float()
    return (residual.square().mean() / target.square().mean().clamp_min(1e-3)).clamp(max=4.)


def noise_like(state, seed):
    rng = torch.Generator(device=state.device).manual_seed(seed)
    return torch.randn(state.shape, generator=rng, device=state.device, dtype=state.dtype)


def mixed_precision(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()


def save(model, path, steps, seed):
    temp = path.with_suffix(".tmp")
    torch.save({"format": "ai-cfd-latent-loop-v1", "state_dict": model.state_dict(),
                "config": model.config(), "grid": model.grid, "width": model.width,
                "steps": steps, "seed": seed}, temp)
    temp.replace(path)


def load(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format"] != "ai-cfd-latent-loop-v1":
        raise ValueError("Unsupported latent-loop checkpoint")
    model = LatentLoop(**checkpoint.get("config", {
        "grid": checkpoint["grid"], "width": checkpoint["width"],
    }))
    state = checkpoint["state_dict"]
    if not any(key.startswith("diffusion_layers.") for key in state):
        remapped = {}
        for key, value in state.items():
            for index, kind in enumerate(model.diffusion_pattern):
                prefix = f"diffusion_{kind}."
                if key.startswith(prefix):
                    remapped[f"diffusion_layers.{index}." + key[len(prefix):]] = value
                    break
            else:
                remapped[key] = value
        state = remapped
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing = all(name.startswith("gate_") for name in missing)
    if unexpected or not allowed_missing:
        raise ValueError(
            f"Unexpected checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        )
    return model.to(device).eval()


@torch.inference_mode()
def calibrate(model, cases):
    scales = []
    for case in cases:
        bound = model.bind(case.static)
        grid, _ = case.fields(len(case.samples) // 2)
        state = model.target_state(bound, grid, case.observations())
        scales.append(state[bound.wet].square().mean(0))
    model.latent_scale.copy_(torch.stack(scales).mean(0).sqrt().clamp_min(.1))
    reference_rms = (torch.stack(scales) / model.latent_scale.square()).mean(-1).sqrt()
    model.latent_rms_limit.copy_(reference_rms.max() * 1.35)


@torch.inference_mode()
def calibrate_residual(model, cases):
    scales = []
    for case in cases:
        bound = model.bind(case.static)
        frame = len(case.samples) // 2
        grid, _ = case.fields(frame)
        target = model.target_state(bound, grid, case.observations()) / model.latent_scale
        if case.steady:
            initial, scale = torch.zeros_like(target), 1.
        else:
            prior, _ = case.fields(frame - 1)
            initial = model.initial_state(bound, prior, case.observations())
            scale = case.dt
        candidate = model.candidate(initial, bound, case.dt, case.steady)
        scales.append(((target - candidate)[bound.wet] / scale).square().mean(0))
    model.residual_scale.copy_(torch.stack(scales).mean(0).sqrt().clamp(.025, 3.))


def train(args):
    device = torch.device(args.device)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    files = sorted(args.data.glob("train-*.npz"))
    if not files:
        raise ValueError("No training trajectories or snapshots")
    steady, transient = [], []
    for file in files:
        with np.load(file, allow_pickle=False) as archive:
            (steady if bool(archive["steady"]) else transient).append(file)

    model = load(args.init_checkpoint, device) if args.init_checkpoint else LatentLoop(
        **PROFILES[args.profile]).to(device)

    @lru_cache(maxsize=10)
    def read_case(file):
        return Case(file, device, compact=True, model=model)

    model.steady_iterations = args.steady_iterations
    model.steady_damping = args.steady_damping
    stages = ("codec", "predictor", "diffusion", "closed")
    total = 0
    trained = set()
    print(json.dumps({"device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                      "steady": len(steady), "transient": len(transient), "stage_steps": args.steps}), flush=True)
    for stage, steps in zip(stages, args.steps, strict=True):
        if not steps:
            continue
        fresh_codec = not args.init_checkpoint or (model.warp_background and args.steps[0])
        if fresh_codec and stage in ("predictor", "diffusion"):
            calibration = [read_case(file) for file in rng.sample(steady, min(12, len(steady))) +
                           rng.sample(transient, min(12, len(transient)))]
            (calibrate if stage == "predictor" else calibrate_residual)(model, calibration)
            del calibration
        for name, parameter in model.named_parameters():
            codec = name.startswith(("geometry_encoder", "conditions", "teacher", "coordinate_"))
            predictor = name.startswith(("initial", "predict", "geometry_q", "geometry_kv",
                                        "geometry_norm", "geometry_out", "geometry_ffn"))
            use = (codec if stage == "codec" else predictor if stage == "predictor" else
                   name.startswith(("diffusion", "gate")) if stage == "diffusion" else
                   not codec or name.startswith("coordinate_"))
            if model.warp_background and name.startswith(("geometry_encoder", "conditions", "density.")):
                use = False
            parameter.requires_grad_(use)
        parameters = [p for p in model.parameters() if p.requires_grad]
        rates = {"codec": .0008, "predictor": args.predictor_lr, "diffusion": .00035, "closed": .00012}
        optimizer = torch.optim.AdamW(parameters, lr=rates[stage], fused=device.type == "cuda")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=rates[stage] * .15)
        @lru_cache(maxsize=10)
        @torch.no_grad()
        def read_bound(file):
            return model.bind(read_case(file).static)

        start = perf_counter()
        for index, file in enumerate(training_draws(steady, transient, steps, rng, args.transient_share)):
            case = read_case(file)
            horizon = 1
            if stage == "predictor" and index % 6 == 5:
                horizon = 2 if index < steps // 2 else 4
            if stage == "closed" and index % 6 == 5:
                horizon = 3 if index < steps // 2 else 6
            if args.rollout and not case.steady:
                horizon = args.rollout
            available = len(case.samples)
            horizon = min(horizon, available - 1) if not case.steady else 1
            first = 0 if case.steady else rng.randrange(available - horizon)
            pair = None if case.steady else min(first + rng.randint(4, 9), available - 1)
            ids, query = case.points(args.queries, args.point_sampling)
            observations = case.observations()
            measure = case.measure[ids]
            near = case.near[ids]
            wake = case.wake[ids]
            optimizer.zero_grad(set_to_none=True)
            ready_cosine = torch.zeros((), device=device)
            ready_angle = torch.zeros((), device=device)
            gate_mean = torch.zeros((), device=device)
            gate_expected = torch.zeros((), device=device)
            if stage == "codec":
                with mixed_precision(device):
                    bound = model.bind(case.static)
                    grid, labels = case.fields(first)
                    target = model.target_state(bound, grid, observations)
                    decoded = model.query(target, bound, query)
                    cosine_loss, angle_loss = direction_loss(
                        decoded, labels[ids], case.channel, measure, near, wake)
                    loss = (field_loss(decoded, labels[ids], case.channel)
                            + DIRECTION_COSINE_WEIGHT * cosine_loss
                            + DIRECTION_ANGLE_WEIGHT * angle_loss
                            + .0001 * target.square().mean())
                    if pair is not None:
                        other, other_labels = case.fields(pair)
                        other_state = model.target_state(bound, other, observations)
                        other_field = model.query(other_state, bound, query)
                        other_cosine, other_angle = direction_loss(
                            other_field, other_labels[ids], case.channel, measure, near, wake)
                        loss = loss + .5 * field_loss(other_field, other_labels[ids], case.channel)
                        loss = loss + .5 * DIRECTION_COSINE_WEIGHT * other_cosine
                        loss = loss + .5 * DIRECTION_ANGLE_WEIGHT * other_angle
                        loss = loss + wake_change_loss(decoded, other_field, labels[ids], other_labels[ids], case.wake[ids])
                loss.backward()
                ready_loss = loss.detach()
                ready_cosine = cosine_loss.detach()
                ready_angle = angle_loss.detach()
            else:
                bound = read_bound(file)
                grid, _ = case.fields(first)
                with torch.no_grad(), mixed_precision(device):
                    initial_target = model.target_state(bound, grid, observations) / model.latent_scale
                if not case.steady:
                    with mixed_precision(device):
                        state = model.initial_state(bound, grid, observations)
                        if stage == "predictor" or stage == "closed":
                            initial_field = model.query(state * model.latent_scale, bound, query)
                            _, initial_labels = case.fields(first)
                            initial_cosine, initial_angle = direction_loss(
                                initial_field, initial_labels[ids], case.channel, measure, near, wake)
                            initialization = (
                                .5 * field_loss(initial_field, initial_labels[ids], case.channel)
                                + .5 * DIRECTION_COSINE_WEIGHT * initial_cosine
                                + .5 * DIRECTION_ANGLE_WEIGHT * initial_angle
                                + .12 * state_loss(state, initial_target, bound.wet)
                            )
                            other, other_labels = case.fields(pair)
                            other_state = model.initial_state(bound, other, observations)
                            other_field = model.query(other_state * model.latent_scale, bound, query)
                            initialization = initialization + wake_change_loss(
                                initial_field, other_field, initial_labels[ids], other_labels[ids], case.wake[ids])
                    if stage == "predictor" or stage == "closed":
                        initialization.backward()
                        # The complete rollout still consumes the learned initial state.
                        state = state.detach()
                else:
                    state = torch.zeros_like(initial_target)
                ready_loss = torch.zeros((), device=device)
                fixed_noise = noise_like(state, rng.randrange(2**32)) if stage in ("diffusion", "closed") else None
                last_decoded = initial_field.detach() if pair is not None and stage in ("predictor", "closed") else None
                last_labels = initial_labels[ids] if last_decoded is not None else None
                window_loss = torch.zeros((), device=device)
                steady_state_loss = torch.zeros((), device=device)
                if case.steady and args.steady_iterations > 1:
                    advanced = model.iterate_steady(
                        state, bound, args.steady_iterations, args.steady_damping)
                    fixed = model.candidate(advanced, bound, case.dt, steady=True)
                    steady_state_loss = args.fixed_point_weight * steady_fixed_point_loss(
                        advanced, fixed, bound.wet)
                if args.one_step and not case.steady and stage == "closed":
                    with mixed_precision(device):
                        next_grid, next_labels = case.fields(first + 1)
                        one_candidate = model.candidate(state, bound, case.dt, case.steady)
                        one_field = model.query(one_candidate * model.latent_scale, bound, query)
                        one_loss = field_loss(one_field, next_labels[ids], case.channel)
                        one_loss = one_loss + wake_change_loss(
                            initial_field.detach(), one_field, initial_labels[ids], next_labels[ids], case.wake[ids])
                    with torch.no_grad(), mixed_precision(device):
                        next_target = (
                            model.target_state(bound, next_grid, observations)
                            / model.latent_scale
                        )
                    one_loss = one_loss + args.state_anchor * state_loss(
                        one_candidate, next_target, bound.wet
                    )
                    one_loss = one_loss + args.delta_anchor * delta_scale_loss(
                        one_candidate - state,
                        next_target - initial_target,
                        bound.wet,
                    )
                    one_loss = (
                        one_loss
                        + args.latent_direction_anchor
                        * latent_direction_loss(
                            one_candidate - state,
                            next_target - initial_target,
                            bound.wet,
                        )
                    )
                    one_loss = (
                        one_loss
                        + args.delta_state_anchor
                        * state_loss(
                            one_candidate - state,
                            next_target - initial_target,
                            bound.wet,
                        )
                    )
                    window_loss = window_loss + args.one_step * one_loss
                previous_target = initial_target
                for step in range(1 if case.steady else horizon):
                    frame = first if case.steady else first + step + 1
                    grid, labels = case.fields(frame)
                    with torch.no_grad(), mixed_precision(device):
                        target = model.target_state(bound, grid, observations) / model.latent_scale
                    with mixed_precision(device):
                        advanced = (
                            model.iterate_steady(
                                state, bound, args.steady_iterations, args.steady_damping)
                            if case.steady and args.steady_iterations > 1
                            else state
                        )
                        candidate = model.candidate(advanced, bound, case.dt, case.steady)
                        if fixed_noise is None:
                            corrected = candidate
                            candidate_decoded = model.query(
                                candidate * model.latent_scale, bound, query,
                            )
                            decoded = candidate_decoded
                            score = .18 * state_loss(candidate, target, bound.wet)
                        else:
                            gain = 1. if case.steady else case.dt
                            residual = ((target - candidate.detach()) / (gain * model.residual_scale)).clamp(-10, 10)
                            tau = rng.choice((1., .5))
                            a, s = model.schedule[0 if tau == 1. else 1].unbind()
                            noise = torch.randn_like(residual)
                            expected_v = a * noise - s * residual
                            v = model.denoise(a * residual + s * noise, candidate, bound, case.dt,
                                              model.schedule.new_tensor(tau), case.steady)
                            corrected, gate, delta = model.correction(
                                candidate, bound, case.dt, fixed_noise, case.steady,
                            )
                            candidate_decoded = model.query(
                                candidate * model.latent_scale, bound, query,
                            )
                            decoded = model.query(corrected * model.latent_scale, bound, query)
                            score = .20 * state_loss(v, expected_v, bound.wet)
                            score = score + .18 * state_loss(corrected, target, bound.wet)
                            calibration, openness, expected_gate = gate_calibration_loss(
                                gate, candidate, delta, target, bound.wet,
                                args.gate_target,
                            )
                            score = score + args.gate_benefit_weight * calibration
                            score = score + args.gate_open_weight * openness
                            score = score + args.gate_field_guard * velocity_regression_guard(
                                candidate_decoded, decoded, labels[ids], case.channel, measure,
                            )
                            gate_mean = gate[bound.wet].float().mean().detach()
                            gate_expected = expected_gate.detach()
                            if stage == "closed":
                                score = score + args.state_anchor * state_loss(
                                    candidate, target, bound.wet
                                )
                        if args.rms_anchor and not case.steady:
                            predicted_rms = candidate[bound.wet].float().square().mean().sqrt()
                            target_rms = target[bound.wet].square().mean().sqrt().clamp_min(1e-6)
                            score = score + args.rms_anchor * (predicted_rms / target_rms - 1).square()
                        if args.delta_anchor and not case.steady:
                            score = score + args.delta_anchor * delta_scale_loss(
                                candidate - state,
                                target - previous_target,
                                bound.wet,
                            )
                        if args.latent_direction_anchor and not case.steady:
                            score = (
                                score
                                + args.latent_direction_anchor
                                * latent_direction_loss(
                                    candidate - state,
                                    target - previous_target,
                                    bound.wet,
                                )
                            )
                        if args.delta_state_anchor and not case.steady:
                            score = (
                                score
                                + args.delta_state_anchor
                                * state_loss(
                                    candidate - state,
                                    target - previous_target,
                                    bound.wet,
                                )
                            )
                        cosine_loss, angle_loss = direction_loss(
                            decoded, labels[ids], case.channel, measure, near, wake)
                        if last_decoded is not None:
                            score = score + wake_change_loss(last_decoded, decoded, last_labels, labels[ids], case.wake[ids])
                            last_decoded, last_labels = decoded.detach(), labels[ids]
                        direction = (DIRECTION_COSINE_WEIGHT * cosine_loss
                                     + DIRECTION_ANGLE_WEIGHT * angle_loss)
                        loss = (
                            field_loss(decoded, labels[ids], case.channel)
                            + direction
                            + score
                            + (steady_state_loss if case.steady else 0)
                        ) / (1 if case.steady else horizon)
                    window_loss = window_loss + loss
                    ready_loss = ready_loss + loss.detach()
                    ready_cosine = ready_cosine + cosine_loss.detach()
                    ready_angle = ready_angle + angle_loss.detach()
                    previous_target = target
                    # Match inference: supervise the corrected readout and advance the candidate.
                    if args.rollout and not case.steady and step + 1 < horizon:
                        state = candidate
                    else:
                        state = candidate.detach()
                window_loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(parameters, 2.)
            if not torch.isfinite(grad):
                raise FloatingPointError(
                    f"Nonfinite gradient during {stage} at step {index + 1} ({file.name})")
            optimizer.step()
            scheduler.step()
            total += 1
            trained.add(file.name)
            if not index or (index + 1) % 25 == 0 or index + 1 == steps:
                print(json.dumps(dict(stage=stage, step=index + 1, total=total,
                                      unique_cases=len(trained), loss=float(ready_loss),
                                      cosine_loss=float(ready_cosine),
                                      angle_loss=float(ready_angle),
                                      gate_mean=float(gate_mean),
                                      gate_expected=float(gate_expected),
                                      elapsed_s=round(perf_counter() - start, 2))),
                      flush=True)
            if (index + 1) % 100 == 0 or index + 1 == steps:
                save(model, args.output, total, args.seed)
        if args.stages:
            save(model, args.output.with_name(stage + ".pt"), total, args.seed)
        read_bound.cache_clear()
    if args.require_coverage and len(trained) != len(files):
        raise ValueError(f"Training covered {len(trained)} of {len(files)} cases")
    save(model, args.output, total, args.seed)
    args.output.with_suffix(".cases.json").write_text(json.dumps(sorted(trained), indent=2) + "\n")


def metrics(values, truth, case):
    def scope(mask):
        mask = mask & case.valid
        if not mask.any():
            return None
        e = (values[mask] - truth[mask]).square()
        weight = case.measure[mask]
        weight = weight / weight.sum()
        velocity = (((e[:, :3] * case.channel[:3]).sum(1) / case.channel[:3].sum().clamp_min(1))
                    * weight).sum().sqrt().item()
        pressure = (e[:, 3] * weight).sum().sqrt().item() if case.channel[3] else None
        return {"velocity": velocity, "Cp": pressure}

    return {"all": scope(case.valid), "near_wall": scope(case.near), "wake": scope(case.wake)}


def series_metrics(history, truth, dt):
    a, b = np.asarray(history), np.asarray(truth)
    a = a - a.mean()
    b = b - b.mean()
    sa, sb = np.std(a), np.std(b)
    correlation = float(np.corrcoef(a, b)[0, 1]) if min(sa, sb) > 1e-7 else None

    def peak(x, sigma):
        if sigma < 1e-6:
            return None
        freq = np.fft.rfftfreq(len(x), dt)
        spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        return float(freq[1 + spectrum[1:].argmax()])

    return dict(correlation=correlation, amplitude_ratio=float(sa / sb) if sb > 1e-7 else None,
                predicted_hz=peak(a, sa), reference_hz=peak(b, sb))


@torch.inference_mode()
def evaluate(args):
    device = torch.device(args.device)
    model = load(args.checkpoint, device)
    if args.steady_iterations is not None:
        model.steady_iterations = args.steady_iterations
    if args.steady_damping is not None:
        model.steady_damping = args.steady_damping
    if args.gate_scale is not None:
        if not 0 <= args.gate_scale <= 1:
            raise ValueError("Gate scale must be between zero and one")
        model.gate_scale.fill_(args.gate_scale)
    report = {}
    for file in args.files:
        case = Case(file, device, model=model)
        starts = [0] if case.steady else args.start
        for start in starts:
            bound = model.bind(case.static)
            grid, truth0 = case.fields(start)
            if start + args.horizon >= len(case.samples) and not case.steady:
                raise ValueError(f"{file.name} cannot evaluate {args.horizon} steps from frame {start}")
            observations = case.observations()
            teacher = model.target_state(bound, grid, observations)
            state = torch.zeros_like(teacher) if case.steady else model.initial_state(bound, grid, observations)
            noise = noise_like(state, args.seed)
            rows, snapshot = [], {"candidate": [], "diffusion_readout": [], "truth": []}
            probes = {"candidate": [], "diffusion_readout": [], "cfd": [], "persistence": []}
            limit = 0 if case.steady else args.horizon
            elapsed = []
            for step in range(limit + 1):
                _, truth = case.fields(start + step)
                read_state = state
                confidence = None
                if step or case.steady:
                    if device.type == "mps":
                        torch.mps.synchronize()
                    begin = perf_counter()
                    state, read_state, confidence = model.step_with_gate(
                        state, bound, case.dt, noise, case.steady,
                    )
                    if device.type == "mps":
                        torch.mps.synchronize()
                    elapsed.append((perf_counter() - begin) * 1000)
                previous = model.query(state * model.latent_scale, bound, case.query)
                corrected = model.query(read_state * model.latent_scale, bound, case.query)
                if not torch.isfinite(corrected).all() or not torch.isfinite(previous).all():
                    raise FloatingPointError(f"Nonfinite {file.name} frame {step}")
                gate = None
                if confidence is not None:
                    wet_gate = confidence[bound.wet].float()
                    gate = {
                        "mean": wet_gate.mean().item(),
                        "min": wet_gate.min().item(),
                        "max": wet_gate.max().item(),
                        "above_half_fraction": (wet_gate > .5).float().mean().item(),
                    }
                correction = (
                    (read_state - state)[bound.wet].float().square().mean().sqrt().item()
                    if confidence is not None else None
                )
                rows.append({
                    "step": step, "candidate": metrics(previous, truth, case),
                    "diffusion_readout": metrics(corrected, truth, case),
                    "persistence": metrics(truth0, truth, case) if not case.steady else None,
                    "gate": gate, "latent_correction_rms": correction,
                })
                if case.probe >= 0:
                    for name, values in (("candidate", previous), ("diffusion_readout", corrected),
                                         ("cfd", truth), ("persistence", truth0)):
                        probes[name].append(values[case.probe, 1].item())
                if args.snapshots:
                    for key, values in (("candidate", previous), ("diffusion_readout", corrected), ("truth", truth)):
                        snapshot[key].append(values.cpu().numpy())
            key = f"{case.name}-{start:03d}"
            result = dict(steady=case.steady, start=start, dt_s=case.time, speed=case.speed,
                          codec=metrics(model.query(teacher, bound, case.query), truth0, case),
                          times_ms=float(np.median(elapsed[5:] or elapsed)) if elapsed else None,
                          feedback="candidate",
                          frames=rows)
            if case.probe >= 0:
                result["probe"] = {m: series_metrics(probes[m], probes["cfd"], case.time)
                                   for m in ("candidate", "diffusion_readout", "persistence")}
            report[key] = result
            if args.snapshots:
                args.snapshots.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(args.snapshots / (key + ".npz"), **snapshot, **{f"probe_{k}": v for k, v in probes.items()})
            print(key, "codec", result["codec"]["all"], "final", rows[-1]["candidate"]["all"],
                  rows[-1]["diffusion_readout"]["all"], flush=True)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("data", type=Path)
    fit.add_argument("output", type=Path)
    fit.add_argument("--steps", nargs=4, type=int, default=(400, 425, 300, 225))
    fit.add_argument("--queries", type=int, default=768)
    fit.add_argument("--point-sampling", choices=("legacy", "mixed", "stratified"), default="legacy",
                     help="Fixed-budget mixed or separate near-wall, wake and underbody quotas")
    fit.add_argument("--predictor-lr", type=float, default=.00045)
    fit.add_argument("--stages", action="store_true")
    fit.add_argument("--profile", choices=tuple(PROFILES), default="c")
    fit.add_argument("--init-checkpoint", type=Path)
    fit.add_argument("--require-coverage", action="store_true")
    fit.add_argument("--rollout", type=int, default=0)
    fit.add_argument("--transient-share", type=float, default=1 / 3)
    fit.add_argument("--one-step", type=float, default=0.)
    fit.add_argument("--rms-anchor", type=float, default=0.)
    fit.add_argument("--delta-anchor", type=float, default=0.)
    fit.add_argument("--state-anchor", type=float, default=.07)
    fit.add_argument("--latent-direction-anchor", type=float, default=0.)
    fit.add_argument("--delta-state-anchor", type=float, default=0.)
    fit.add_argument("--steady-iterations", type=int, default=1)
    fit.add_argument("--steady-damping", type=float, default=1.)
    fit.add_argument("--fixed-point-weight", type=float, default=0.)
    fit.add_argument("--gate-benefit-weight", type=float, default=.08)
    fit.add_argument("--gate-open-weight", type=float, default=.02)
    fit.add_argument("--gate-target", type=float, default=.25)
    fit.add_argument("--gate-field-guard", type=float, default=.5)
    score = sub.add_parser("evaluate")
    score.add_argument("checkpoint", type=Path)
    score.add_argument("output", type=Path)
    score.add_argument("files", type=Path, nargs="+")
    score.add_argument("--start", nargs="+", type=int, default=[120])
    score.add_argument("--horizon", type=int, default=100)
    score.add_argument("--snapshots", type=Path)
    score.add_argument("--steady-iterations", type=int)
    score.add_argument("--steady-damping", type=float)
    score.add_argument("--gate-scale", type=float)
    for command in (fit, score):
        command.add_argument("--device", default="cpu")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if args.command == "train":
        if (min(args.steps) < 0 or not any(args.steps) or args.queries < 1
                or not math.isfinite(args.predictor_lr) or args.predictor_lr <= 0
                or args.rollout < 0 or not 0 <= args.transient_share <= 1
                or args.one_step < 0 or args.rms_anchor < 0
                or args.delta_anchor < 0 or args.state_anchor < 0
                or args.latent_direction_anchor < 0
                or args.delta_state_anchor < 0
                or args.steady_iterations < 1 or args.steady_damping <= 0
                or args.fixed_point_weight < 0
                or args.gate_benefit_weight < 0 or args.gate_open_weight < 0
                or args.gate_field_guard < 0 or not 0 <= args.gate_target <= 1):
            parser.error("Use nonnegative stage lengths, at least one update and positive query count")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

"""@entry Prepare and audit the reduced S configuration for training logic."""

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch

from latent_loop.data import prepare_comsol
from latent_loop.network import Bound, LatentLoop, PROFILES
from latent_loop.train import Case, calibrate, field_loss, load, noise_like, state_loss


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    grid = PROFILES["diagnostic"]["grid"]
    for split, source in (("train", args.train), ("valid", args.valid)):
        item = prepare_comsol(source, 2, grid)
        np.savez_compressed(args.output / f"{split}-comsol-{source.stem}.npz", **item)
        print(split, source.stem, len(item["xyz"]), flush=True)


def parameter_groups(model):
    groups = {
        "geometry_encoder": ("geometry_encoder.",),
        "conditions": ("conditions.",),
        "initial": ("initial.",),
        "teacher": ("teacher_in.", "teacher_windows.", "teacher_out."),
        "predictor": ("predict_state.", "predict_geometry.", "predict_position.",
                      "predict_condition.", "predict_dt.", "geometry_q.", "geometry_kv.",
                      "geometry_norm.", "geometry_out.", "geometry_ffn.", "predict_layers.",
                      "predict_out."),
        "diffusion": ("diffusion_",),
        "gate": ("gate_",),
        "coordinate_read": ("coordinate_read.",),
    }
    result = {}
    for group, prefixes in groups.items():
        parameters = [parameter for name, parameter in model.named_parameters()
                      if name.startswith(prefixes)]
        squared = sum(
            parameter.grad.float().square().sum().item()
            for parameter in parameters
            if parameter.grad is not None
        )
        result[group] = {
            "parameters": sum(parameter.numel() for parameter in parameters),
            "gradient_norm": squared ** .5,
            "all_finite": all(
                parameter.grad is None or torch.isfinite(parameter.grad).all()
                for parameter in parameters
            ),
        }
    return result


def readout_overfit(model, case, bound, query, query_ids, truth, steps, seed):
    trial = copy.deepcopy(model)
    bound = Bound(
        bound.coarse.detach(),
        bound.fine.detach(),
        bound.geometry.detach(),
        bound.tokens.detach(),
        bound.neighbors.detach(),
        bound.bias.detach(),
        bound.wet.detach(),
        bound.conditions.detach(),
    )
    for name, parameter in trial.named_parameters():
        parameter.requires_grad_(name.startswith("coordinate_read."))
    trial.zero_grad(set_to_none=True)
    trial.train()
    grid, _ = case.fields(0)
    with torch.no_grad():
        state = trial.target_state(bound, grid, case.observations())
    optimizer = torch.optim.AdamW(
        [parameter for parameter in trial.parameters() if parameter.requires_grad],
        lr=2e-3,
    )
    before = None
    torch.manual_seed(seed)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = trial.query(state, bound, query)
        loss = field_loss(prediction, truth, case.channel)
        if before is None:
            before = loss.item()
        loss.backward(retain_graph=True)
        if not all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in trial.parameters()
        ):
            raise FloatingPointError("Nonfinite readout diagnostic gradient")
        optimizer.step()
    with torch.inference_mode():
        after = field_loss(trial.query(state, bound, query), truth, case.channel).item()
    return {
        "steps": steps,
        "loss_before": before,
        "loss_after": after,
        "decreased": after < before,
    }


def feedback_gradient_check(model, case, bound, query, query_ids, steps, seed):
    bound = model.bind(case.static)
    model.zero_grad(set_to_none=True)
    state = model.initial_state(bound, case.fields(0)[0], case.observations()).detach()
    total = None
    losses = []
    frames = ([0] * steps if case.steady else
              list(range(1, min(steps, len(case.samples) - 1) + 1)))
    for index in frames:
        grid, labels = case.fields(index)
        target = model.target_state(bound, grid, case.observations()).detach() / model.latent_scale
        candidate = model.candidate(state, bound, case.dt, case.steady)
        corrected = model.correct(
            candidate, bound, case.dt, noise_like(candidate, seed + index), case.steady,
        )
        prediction = model.query(corrected * model.latent_scale, bound, query)
        loss = field_loss(prediction, labels[query_ids], case.channel)
        loss = loss + .2 * state_loss(candidate, target, bound.wet)
        total = loss if total is None else total + loss
        losses.append(loss.item())
        state = candidate
    total.backward()
    gradients = parameter_groups(model)
    return {
        "steps": len(losses),
        "per_step_loss": losses,
        "all_finite": all(item["all_finite"] for item in gradients.values()),
        "predictor_nonzero": gradients["predictor"]["gradient_norm"] > 0,
        "diffusion_nonzero": gradients["diffusion"]["gradient_norm"] > 0,
        "gate_nonzero": gradients["gate"]["gradient_norm"] > 0,
        "coordinate_read_nonzero": gradients["coordinate_read"]["gradient_norm"] > 0,
        "gradient_norms": {key: value["gradient_norm"] for key, value in gradients.items()},
    }


@torch.inference_mode()
def rollout(model, case, bound, steps):
    observations = case.observations()
    grid, _ = case.fields(0)
    state = model.initial_state(bound, grid, observations)
    rows = []
    frames = range(steps) if case.steady else range(min(steps, len(case.samples) - 1))
    for index in frames:
        step = model.step(state, bound, case.dt, noise_like(state, 1000 + index), case.steady)
        values = model.query(step.query_state * model.latent_scale, bound, case.query)
        state = step.next_state
        wet = state[bound.wet].float()
        rows.append({
            "step": index + 1,
            "state_rms": wet.square().mean().sqrt().item(),
            "next_state_finite": bool(torch.isfinite(step.next_state).all()),
            "query_state_finite": bool(torch.isfinite(step.query_state).all()),
            "field_finite": bool(torch.isfinite(values).all()),
            "speed_max": values[:, :3].norm(dim=-1).max().item(),
        })
    limit = float(model.latent_rms_limit)
    return {
        "steps": len(rows),
        "rms_min": min((row["state_rms"] for row in rows), default=None),
        "rms_max": max((row["state_rms"] for row in rows), default=None),
        "limit": limit,
        "limit_touch_fraction": (
            sum(row["state_rms"] >= limit * .999 for row in rows) / len(rows)
            if rows and np.isfinite(limit) else 0.0
        ),
        "all_finite": all(
            row["next_state_finite"] and row["query_state_finite"] and row["field_finite"]
            for row in rows
        ),
        "rows": rows,
    }


def audit(args):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = (load(args.checkpoint, device) if args.checkpoint else
             LatentLoop(**PROFILES["diagnostic"]).to(device))
    model.train()
    case = Case(args.case, device, compact=True, model=model)
    bound = model.bind(case.static)
    calibrate(model, [case])
    observations = case.observations()
    grid, _ = case.fields(0)
    query_ids, query = case.points(args.queries)
    _, labels = case.fields(0)
    truth = labels[query_ids]
    state = model.initial_state(bound, grid, observations).detach()
    noise = noise_like(state, args.seed + 1)

    candidate = model.candidate(state, bound, case.dt, case.steady)
    next_state, query_state = model.step(state, bound, case.dt, noise, case.steady)
    if case.steady:
        zero_state = zero_query = state
    else:
        zero_state, zero_query = model.step(state, bound, case.dt * 0, noise, False)
    feedback = {
        "candidate_is_next_state": torch.allclose(candidate, next_state, atol=0, rtol=0),
        "candidate_state_max_error": (candidate - next_state).abs().max().item(),
        "query_state_max_delta": (query_state - candidate).abs().max().item(),
        "zero_dt_state_max_error": None if case.steady else (zero_state - state).abs().max().item(),
        "zero_dt_query_max_error": None if case.steady else (zero_query - state).abs().max().item(),
        "candidate_routing_delta": (
            model.candidate(next_state, bound, case.dt, case.steady) -
            model.candidate(query_state, bound, case.dt, case.steady)
        ).abs().max().item(),
    }

    target = model.target_state(bound, grid, observations).detach() / model.latent_scale
    candidate = model.candidate(state, bound, case.dt, case.steady)
    corrected = model.correct(candidate, bound, case.dt, noise, case.steady)
    prediction = model.query(corrected * model.latent_scale, bound, query)
    loss = field_loss(prediction, truth, case.channel)
    loss = loss + .2 * state_loss(candidate, target, bound.wet)
    model.zero_grad(set_to_none=True)
    loss.backward()
    gradients = parameter_groups(model)
    expected_gradient_groups = (
        "predictor", "diffusion", "gate", "coordinate_read", "geometry_encoder",
    )
    readout = readout_overfit(
        model, case, bound, query, query_ids, truth, args.readout_steps, args.seed,
    )
    model.train()
    feedback_gradients = feedback_gradient_check(
        model, case, bound, query, query_ids, args.feedback_steps, args.seed,
    )

    with torch.inference_mode():
        model.eval()
        roll = rollout(model, case, bound, 1 if case.steady else args.rollout)

    total = sum(parameter.numel() for parameter in model.parameters())
    teacher = sum(parameter.numel() for name, parameter in model.named_parameters()
                  if name.startswith(("teacher_in.", "teacher_windows.", "teacher_out.")))
    report = {
        "format": "ai-cfd-latent-diagnostic-v1",
        "profile": "diagnostic",
        "grid": list(model.grid),
        "width": model.width,
        "latent_values": int(np.prod(model.grid) * model.width),
        "parameters": {"total": total, "deployable": total - teacher, "teacher_only": teacher},
        "case": case.name,
        "queries": len(query_ids),
        "feedback": feedback,
        "gradient_check": {
            "loss": loss.item(),
            "all_finite": all(item["all_finite"] for item in gradients.values()),
            "nonzero_expected_groups": all(
                gradients[group]["gradient_norm"] > 0 for group in expected_gradient_groups
            ),
            "groups": gradients,
        },
        "readout_overfit": readout,
        "feedback_gradient_check": feedback_gradients,
        "rollout": roll,
    }
    report["warnings"] = []
    if roll["limit_touch_fraction"] > 0:
        report["warnings"].append(
            f"State RMS reached the limit in {roll['limit_touch_fraction']:.1%} of rollout steps."
        )
    report["passed"] = (
        feedback["candidate_is_next_state"]
        and (case.steady or feedback["zero_dt_state_max_error"] < 1e-6)
        and report["gradient_check"]["all_finite"]
        and report["gradient_check"]["nonzero_expected_groups"]
        and readout["decreased"]
        and feedback_gradients["all_finite"]
        and feedback_gradients["predictor_nonzero"]
        and feedback_gradients["diffusion_nonzero"]
        and feedback_gradients["gate_nonzero"]
        and feedback_gradients["coordinate_read_nonzero"]
        and roll["all_finite"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "profile", "grid", "width", "parameters", "feedback", "gradient_check", "rollout",
        "readout_overfit", "feedback_gradient_check", "warnings", "passed"
    )}, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit("S diagnostic checks failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("output", type=Path)
    prep.add_argument("--train", type=Path, required=True)
    prep.add_argument("--valid", type=Path, required=True)
    check = sub.add_parser("audit")
    check.add_argument("case", type=Path)
    check.add_argument("output", type=Path)
    check.add_argument("--checkpoint", type=Path)
    check.add_argument("--device", default="cpu")
    check.add_argument("--queries", type=int, default=256)
    check.add_argument("--rollout", type=int, default=20)
    check.add_argument("--readout-steps", type=int, default=10)
    check.add_argument("--feedback-steps", type=int, default=3)
    check.add_argument("--seed", type=int, default=42)
    check.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        audit(args)


if __name__ == "__main__":
    main()

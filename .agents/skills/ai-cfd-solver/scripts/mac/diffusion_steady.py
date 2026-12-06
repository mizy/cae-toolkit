"""Train and evaluate a conditional diffusion residual for steady MAC fields."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch
from ai_cfd import save_checkpoint
from mac.steady import Decoder, Encoder, read_sample
from mac.steady import load as load_steady
from torch import nn

FORMAT = "ai-cfd-mac-steady-diffusion-v1"
SIGNAL_POWER = (0.0, 0.8)
CHANNELS = ("u_over_U", "v_over_U", "w_over_U", "Cp")


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def load_rows(root):
    rows = json.loads((root / "cases.json").read_text())
    groups = {}
    for row in rows:
        if row["split"] not in ("train", "validation", "test"):
            raise ValueError(f"Unknown split for {row['name']}")
        if groups.setdefault(row["maskHash"], row["split"]) != row["split"]:
            raise ValueError(f"Geometry split conflict for {row['name']}")
    return rows


def sample_path(root, name):
    direct = root / name
    if (direct / "sample.json").is_file():
        return direct
    matches = sorted(root.rglob(f"{name}/sample.json"))
    if len(matches) != 1:
        raise ValueError(f"Cannot resolve exactly one sample named {name}")
    return matches[0].parent


def load_bank(root, rows, side, splits):
    bank = []
    for row in rows:
        if row["split"] not in splits:
            continue
        sample = sample_path(root, row["name"])
        arrays = read_sample(root, row, side, source=sample)
        bank.append(
            {
                **row,
                "sample": sample,
                "upper": arrays["upper"],
                "conditions": arrays["conditions"],
                "surface": arrays["surface"],
                "coords": arrays["coords"],
                "features": arrays["features"],
                "volume": arrays["volume"],
            }
        )
    if not bank:
        raise ValueError(f"No samples for partitions {sorted(splits)}")
    return bank


def move_bank(items, device):
    for item in items:
        for key in ("upper", "conditions", "surface", "coords", "features", "volume"):
            item[key] = item[key].to(device)
    return items


def surface_context(surface):
    return torch.cat(
        (
            surface.mean(0),
            surface.std(0, unbiased=False),
            surface.amax(0),
        )
    )


def geometry_context(geometry, a, b):
    return torch.cat(
        (
            geometry.mean(0),
            geometry.std(0, unbiased=False),
            a.flatten(),
            b.flatten(),
        )
    )


class SteadyDiffusionRefiner(nn.Module):
    def __init__(self, basis, condition_size, hidden=64, max_relative=0.5):
        super().__init__()
        rank = len(basis)
        self.hidden = hidden
        self.max_relative = max_relative
        self.register_buffer("basis", basis)
        self.register_buffer("center", torch.zeros(condition_size))
        self.register_buffer("spread", torch.ones(condition_size))
        self.register_buffer("scale", torch.ones(rank))
        self.denoiser = nn.Sequential(
            nn.Linear(condition_size + rank + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, rank),
        )

    def context(self, state, geometry, a, b, surface, conditions, upper):
        projected = (state.flatten()[None, :] @ self.basis.T)[0]
        return torch.cat(
            (
                projected,
                geometry_context(geometry, a, b),
                surface_context(surface),
                conditions,
                upper,
            )
        )

    def forward(self, noisy, context, power):
        normalized = ((context - self.center) / self.spread).clamp(-3, 3)
        power_input = power.reshape(-1, 1).expand(noisy.shape[0], 1)
        return self.denoiser(torch.cat((noisy, normalized, power_input), dim=-1))

    def correct(
        self,
        state,
        geometry,
        a,
        b,
        surface,
        conditions,
        upper,
        generator,
    ):
        """@entry Return one corrected steady latent state."""
        context = self.context(state, geometry, a, b, surface, conditions, upper)
        noisy = torch.randn(
            self.scale.shape,
            dtype=state.dtype,
            device=state.device,
            generator=generator,
        )
        for level, next_level in zip(
            SIGNAL_POWER, (*SIGNAL_POWER[1:], 1.0), strict=True
        ):
            power = context.new_tensor(level)
            signal = power.sqrt()
            sigma = (1 - power).sqrt()
            velocity = self(noisy[None], context[None], power)[0]
            clean = signal * noisy - sigma * velocity
            estimated_noise = sigma * noisy + signal * velocity
            noisy = next_level**0.5 * clean + (1 - next_level) ** 0.5 * estimated_noise
        delta = ((noisy.clamp(-3, 3) * self.scale)[None, :] @ self.basis)[0]
        delta = delta.reshape_as(state)
        limit = self.max_relative * state.square().mean().sqrt()
        delta = delta * (limit / delta.square().mean().sqrt().clamp_min(1e-8)).clamp(
            max=1.0
        )
        return state + delta


def base_state(encoder, item):
    return encoder(item["surface"], item["upper"], item["conditions"])


def decode(decoder, state, item, ids=None):
    coords = item["coords"] if ids is None else item["coords"][ids]
    features = item["features"] if ids is None else item["features"][ids]
    return decoder(*state, item["upper"], coords, features)


def fit_inverse(decoder, state, item, ids, scale, steps, weight):
    truth = item["volume"][ids]
    delta = nn.Parameter(torch.zeros_like(state[0]))
    optimizer = torch.optim.AdamW([delta], lr=0.01)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        prediction = decode(decoder, (state[0] + delta, *state[1:]), item, ids)
        field_loss = ((prediction - truth) / scale).clamp(-5, 5).square().mean()
        relative = delta.square().mean() / state[0].square().mean()
        loss = field_loss + weight * relative
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta], 1.0)
        optimizer.step()
        with torch.no_grad():
            if not delta.isfinite().all():
                raise ValueError("Nonfinite inverse residual optimization")
            limit = 2 * state[0].square().mean().sqrt()
            delta.mul_(
                (limit / delta.square().mean().sqrt().clamp_min(1e-8)).clamp(max=1.0)
            )
    return delta.detach()


def training_scale(items, encoder, decoder, ids):
    errors = []
    with torch.no_grad():
        for item in items:
            state = base_state(encoder, item)
            errors.append(decode(decoder, state, item, ids) - item["volume"][ids])
    errors = torch.cat(errors)
    floor = errors.new_tensor([0.01, 0.01, 0.01, 0.1])
    return errors.square().mean(0).sqrt().maximum(floor)


def build_training_data(items, encoder, decoder, ids, inverse_steps, weight, scale):
    prepared, targets = [], []
    for item in items:
        with torch.no_grad():
            state = base_state(encoder, item)
        delta = fit_inverse(decoder, state, item, ids, scale, inverse_steps, weight)
        prepared.append((item, state, delta))
        targets.append(delta.flatten())
    stacked = torch.stack(targets)
    if not torch.isfinite(stacked).all():
        raise ValueError("Nonfinite steady residual target")
    eigenvalues, eigenvectors = torch.linalg.eigh(stacked @ stacked.T)
    order = torch.argsort(eigenvalues, descending=True)
    basis = eigenvectors[:, order].T @ stacked
    basis = basis / basis.square().sum(1, keepdim=True).sqrt().clamp_min(1e-8)
    return prepared, basis


def condition_and_target(refiner, item, state, delta):
    context = refiner.context(
        state[0],
        state[1],
        state[2],
        state[3],
        item["surface"],
        item["conditions"],
        item["upper"],
    )
    return context, delta.flatten() @ refiner.basis.T


def train(args):
    """@entry Fit a geometry and operating-condition conditioned steady residual."""
    torch.manual_seed(args.seed)
    start = perf_counter()
    device = torch.device(args.device)
    base = load_steady(args.base).to(device).requires_grad_(False)
    encoder = Encoder(base).to(device).eval()
    decoder = Decoder(base).to(device).eval()
    rows = load_rows(args.data)
    train_items = load_bank(args.data, rows, base.side, {"train"})
    heldout_items = load_bank(args.data, rows, base.side, {"validation"})
    train_items = move_bank(train_items, device)
    heldout_items = move_bank(heldout_items, device)
    if not heldout_items:
        raise ValueError("A separate validation partition is required")
    count = min(len(item["coords"]) for item in train_items)
    generator = torch.Generator().manual_seed(args.seed)
    ids = torch.randperm(count, generator=generator)[: args.fit_points]
    ids = ids.to(device)
    scale = training_scale(train_items, encoder, decoder, ids)
    prepared, basis = build_training_data(
        train_items,
        encoder,
        decoder,
        ids,
        args.inverse_steps,
        args.correction_weight,
        scale,
    )
    if args.rank > len(basis):
        raise ValueError("Residual rank exceeds the available training directions")
    first_state = prepared[0][1]
    provisional = SteadyDiffusionRefiner(
        basis[: args.rank].clone(),
        len(surface_context(train_items[0]["surface"]))
        + len(
            geometry_context(
                first_state[1],
                first_state[2],
                first_state[3],
            )
        )
        + args.rank
        + 5
        + 3,
        args.hidden,
        args.max_relative,
    )
    conditions, targets = [], []
    for item, state, delta in prepared:
        context, target = condition_and_target(provisional, item, state, delta)
        conditions.append(context)
        targets.append(target)
    conditions, targets = torch.stack(conditions), torch.stack(targets)
    refiner = provisional.to(device)
    refiner.center.copy_(conditions.mean(0))
    refiner.spread.copy_(conditions.std(0, unbiased=False).clamp_min(0.05))
    refiner.scale.copy_(targets.square().mean(0).sqrt().clamp_min(0.05))
    clean = targets / refiner.scale
    optimizer = torch.optim.AdamW(refiner.parameters(), lr=args.lr)
    levels = clean.new_tensor(SIGNAL_POWER)
    denoise_history = []
    for step in range(args.pretrain_updates):
        level = levels[(torch.arange(len(clean)) + step) % len(levels)]
        signal = level.sqrt()[:, None]
        sigma = (1 - level).sqrt()[:, None]
        noise = torch.randn_like(clean)
        noisy = signal * clean + sigma * noise
        target = signal * noise - sigma * clean
        loss = (refiner(noisy, conditions, level) - target).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
        optimizer.step()
        denoise_history.append(loss.item())
    prepared_by_name = {item["name"]: (item, state) for item, state, _ in prepared}
    field_history = []
    for step in range(args.updates):
        name = train_items[step % len(train_items)]["name"]
        item, state = prepared_by_name[name]
        sample_generator = torch.Generator(device=device).manual_seed(args.seed + step)
        corrected = refiner.correct(
            state[0],
            state[1],
            state[2],
            state[3],
            item["surface"],
            item["conditions"],
            item["upper"],
            sample_generator,
        )
        prediction = decode(decoder, (corrected, *state[1:]), item, ids)
        field_loss = (
            ((prediction - item["volume"][ids]) / scale).clamp(-5, 5).square().mean()
        )
        relative = (corrected - state[0]).square().mean() / state[0].square().mean()
        loss = field_loss + args.correction_weight * relative
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
        optimizer.step()
        field_history.append(field_loss.item())
    receipt = {
        "seed": args.seed,
        "device": str(device),
        "base_sha256": fingerprint(args.base),
        "train_groups": sorted(item["maskHash"] for item in train_items),
        "heldout_groups": sorted(item["maskHash"] for item in heldout_items),
        "train_cases": len(train_items),
        "heldout_cases": len(heldout_items),
        "fit_points": len(ids),
        "parameter_count": sum(parameter.numel() for parameter in refiner.parameters()),
        "rank": args.rank,
        "hidden": args.hidden,
        "inverse_steps": args.inverse_steps,
        "pretrain_updates": args.pretrain_updates,
        "updates": args.updates,
        "max_relative": args.max_relative,
        "denoise_signal_power": SIGNAL_POWER,
        "first_20_denoise_loss": sum(denoise_history[:20]) / len(denoise_history[:20]),
        "last_20_denoise_loss": sum(denoise_history[-20:]) / len(denoise_history[-20:]),
        "first_20_field_loss": sum(field_history[:20]) / len(field_history[:20]),
        "last_20_field_loss": sum(field_history[-20:]) / len(field_history[-20:]),
        "fit_seconds": perf_counter() - start,
    }
    save_checkpoint(
        args.output,
        {
            "format": FORMAT,
            "base_sha256": fingerprint(args.base),
            "side": base.side,
            "width": base.config["width"],
            "hidden": args.hidden,
            "max_relative": args.max_relative,
            "state": refiner.state_dict(),
            "fit": receipt,
        },
    )
    print(json.dumps(receipt, allow_nan=False))


def load_refiner(path, base_path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format"] != FORMAT or checkpoint["base_sha256"] != fingerprint(
        base_path
    ):
        raise ValueError("Steady residual checkpoint does not match the base model")
    basis = checkpoint["state"]["basis"]
    condition_size = int(checkpoint["state"]["center"].numel())
    refiner = SteadyDiffusionRefiner(
        basis,
        condition_size,
        checkpoint["hidden"],
        checkpoint["max_relative"],
    )
    refiner.load_state_dict(checkpoint["state"])
    return refiner.to(device).eval(), checkpoint["fit"]


def metrics(error):
    velocity = error[:, :3].square().mean().sqrt()
    return {
        "velocity_vector_rmse_over_U": velocity.item(),
        "u_over_U": error[:, 0].square().mean().sqrt().item(),
        "v_over_U": error[:, 1].square().mean().sqrt().item(),
        "w_over_U": error[:, 2].square().mean().sqrt().item(),
        "Cp": error[:, 3].square().mean().sqrt().item(),
    }


def evaluate(args):
    """@entry Compare frozen base and residual-corrected steady fields."""
    device = torch.device(args.device)
    base = load_steady(args.base).to(device).requires_grad_(False)
    refiner, fit = load_refiner(args.corrector, args.base, device)
    encoder = Encoder(base).to(device).eval()
    decoder = Decoder(base).to(device).eval()
    rows = load_rows(args.data)
    items = load_bank(args.data, rows, base.side, {args.split})
    items = move_bank(items, device)
    if {item["maskHash"] for item in items} & set(fit["train_groups"]):
        raise ValueError("Evaluation geometry was used for fitting")
    cases = {}
    for item in items:
        base_times, corr_times = [], []
        with torch.inference_mode():
            for _ in range(args.repeats):
                start = perf_counter()
                state = base_state(encoder, item)
                baseline = decode(decoder, state, item)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                base_times.append(1000 * (perf_counter() - start))
            generator = torch.Generator(device=device).manual_seed(args.seed)
            for _ in range(args.repeats):
                start = perf_counter()
                state = base_state(encoder, item)
                corrected = refiner.correct(
                    state[0],
                    state[1],
                    state[2],
                    state[3],
                    item["surface"],
                    item["conditions"],
                    item["upper"],
                    generator,
                )
                refined = decode(decoder, (corrected, *state[1:]), item)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                corr_times.append(1000 * (perf_counter() - start))
        cases[item["name"]] = {
            "family": item["family"],
            "mask_sha256": item["maskHash"],
            "points": len(item["coords"]),
            "base": metrics(baseline - item["volume"]),
            "corrected": metrics(refined - item["volume"]),
            "timing": {
                "base_decode": {
                    "median_ms": torch.tensor(base_times).median().item(),
                    "samples_ms": base_times,
                },
                "correction_decode": {
                    "median_ms": torch.tensor(corr_times).median().item(),
                    "samples_ms": corr_times,
                },
            },
        }
    result = {
        "format": "ai-cfd-mac-steady-diffusion-report-v1",
        "split": args.split,
        "device": str(device),
        "base_sha256": fingerprint(args.base),
        "corrector_sha256": fingerprint(args.corrector),
        "fit": fit,
        "repeats": args.repeats,
        "cases": cases,
        "timing_scope": "One prepared case including steady encoding, optional correction, full-field decode and device synchronization. Timing excludes storage reads and model loading.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


def main():
    """@entry Run the isolated steady residual trainer or validation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit_parser = commands.add_parser("train")
    eval_parser = commands.add_parser("evaluate")
    for command in (fit_parser, eval_parser):
        command.add_argument("base", type=Path)
        command.add_argument("data", type=Path)
        command.add_argument("output", type=Path)
        command.add_argument(
            "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
        )
        command.add_argument("--seed", type=int, default=42)
    fit_parser.add_argument("--rank", type=int, default=12)
    fit_parser.add_argument("--hidden", type=int, default=64)
    fit_parser.add_argument("--fit-points", type=int, default=4096)
    fit_parser.add_argument("--inverse-steps", type=int, default=80)
    fit_parser.add_argument("--pretrain-updates", type=int, default=800)
    fit_parser.add_argument("--updates", type=int, default=1000)
    fit_parser.add_argument("--max-relative", type=float, default=0.5)
    fit_parser.add_argument("--correction-weight", type=float, default=0.02)
    fit_parser.add_argument("--lr", type=float, default=0.001)
    eval_parser.add_argument("corrector", type=Path)
    eval_parser.add_argument(
        "--split", choices=("validation", "test"), default="validation"
    )
    eval_parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.device == "auto":
        args.device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS was requested but is unavailable")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.command == "train":
        sizes = (
            args.rank,
            args.hidden,
            args.fit_points,
            args.inverse_steps,
            args.pretrain_updates,
            args.updates,
        )
        if min(sizes) < 1 or not 0 < args.max_relative <= 1:
            parser.error("Model dimensions and update counts must be positive")
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()

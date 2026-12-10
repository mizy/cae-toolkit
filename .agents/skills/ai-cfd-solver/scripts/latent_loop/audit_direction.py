"""@entry Measure steady-field magnitude and velocity-direction errors by family."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from latent_loop.train import Case, load, noise_like


def family(path):
    name = path.stem
    for source in ("mscofd", "aerozoo", "ahmedml", "windsorml", "flow360"):
        if f"-{source}-" in name or name.endswith(f"-{source}"):
            return source
    return "other"


def sampled_indices(case, limit, seed):
    valid = case.valid.nonzero().flatten()
    if limit and len(valid) > limit:
        generator = torch.Generator().manual_seed(seed)
        valid = valid[torch.randperm(len(valid), generator=generator)[:limit]]
    return valid


def weighted_mean(values, weights):
    return float((values * weights).sum() / weights.sum().clamp_min(1e-12))


def direction_metrics(prediction, truth, active_components, measure, mask):
    mask = mask.clone()
    if not mask.any():
        return None
    active = active_components[:3] > 0
    predicted_all = prediction[:, :3] * active
    target_all = truth[:, :3] * active
    predicted = predicted_all[mask]
    target = target_all[mask]
    weights = measure[mask]
    weights = weights / weights.sum().clamp_min(1e-12)
    dot = (predicted * target).sum(-1)
    predicted_norm = predicted.square().sum(-1).sqrt()
    target_norm = target.square().sum(-1).sqrt()
    comparable = (predicted_norm > 1e-6) & (target_norm > 1e-6)
    cosine = torch.zeros_like(dot)
    cosine[comparable] = (
        dot[comparable] / (predicted_norm[comparable] * target_norm[comparable])
    ).clamp(-1, 1)
    angle = torch.rad2deg(torch.acos(cosine))
    direction_weight = weights * comparable
    direction_total = direction_weight.sum()
    vector_error = (predicted - target).square().sum(-1)
    speed_predicted = predicted.square().sum(-1).sqrt()
    speed_target = target.square().sum(-1).sqrt()
    speed_error = speed_predicted - speed_target

    components = {}
    for index, name in enumerate(("u", "v", "w")):
        meaningful = mask & (abs(target_all[:, index]) > .01)
        if meaningful.any():
            signs = (predicted_all[meaningful, index].sign() == target_all[meaningful, index].sign())
            component_weights = measure[meaningful]
            component_weights = component_weights / component_weights.sum().clamp_min(1e-12)
            components[name] = {
                "coverage": int(meaningful.sum()),
                "sign_agreement": weighted_mean(signs.float(), component_weights),
                "component_rmse": float(
                    ((predicted_all[meaningful, index] - target_all[meaningful, index]).square()
                     * component_weights).sum().sqrt()
                ),
            }
        else:
            components[name] = None

    return {
        "points": int(mask.sum()),
        "direction_points": int(comparable.sum()),
        "cosine_mean": weighted_mean(cosine, direction_weight),
        "angle_median_deg": float(np.median(angle[comparable].cpu().numpy())) if comparable.any() else None,
        "angle_p95_deg": float(np.percentile(angle[comparable].cpu().numpy(), 95)) if comparable.any() else None,
        "positive_dot_fraction": weighted_mean((dot > 0).float(), direction_weight),
        "opposite_fraction": weighted_mean((cosine < 0).float(), direction_weight),
        "within_45_fraction": weighted_mean((angle <= 45).float(), direction_weight),
        "vector_rmse": float((vector_error * weights).sum().sqrt()),
        "speed_rmse": float((speed_error.square() * weights).sum().sqrt()),
        "speed_bias": weighted_mean(speed_error, weights),
        "components": components,
    }


def aggregate(rows):
    values = [row for row in rows if row]
    if not values:
        return None
    result = {}
    for key in ("cosine_mean", "angle_median_deg", "angle_p95_deg",
                "positive_dot_fraction", "opposite_fraction", "within_45_fraction",
                "vector_rmse", "speed_rmse", "speed_bias"):
        result[key] = float(np.mean([row[key] for row in values if row[key] is not None]))
    result["components"] = {}
    for name in ("u", "v", "w"):
        items = [row["components"][name] for row in values if row["components"][name]]
        result["components"][name] = None if not items else {
            key: float(np.mean([item[key] for item in items]))
            for key in ("sign_agreement", "component_rmse")
        }
    result["cases"] = len(values)
    return result


@torch.inference_mode()
def evaluate(args):
    device = torch.device(args.device)
    model = load(args.checkpoint, device).eval()
    files = []
    for split in args.split:
        files.extend(sorted(args.root.glob(f"{split}-*.npz")))
    by_family = defaultdict(list)
    for path in files:
        by_family[(path.stem.split("-", 1)[0], family(path))].append(path)

    limit = args.limit_per_family
    selected = []
    for key, group in sorted(by_family.items()):
        if limit and len(group) > limit:
            indices = np.linspace(0, len(group) - 1, limit, dtype=int)
            group = [group[index] for index in indices]
        selected.extend((key, path) for path in group)

    report = {"checkpoint": str(args.checkpoint), "splits": args.split,
            "limit_per_family": limit, "families": {}}
    summaries = defaultdict(lambda: defaultdict(list))
    processed = 0
    for (split, name), path in selected:
        case = Case(path, device, compact=True, model=model)
        if not case.steady:
            raise ValueError(f"Direction audit expects steady data: {path}")
        bound = model.bind(case.static)
        state = torch.zeros((len(model.xyz), model.width), device=device)
        step = model.step(state, bound, case.dt, noise_like(state, args.seed), steady=True)
        ids = sampled_indices(case, args.max_points, args.seed + processed)
        query = tuple(part[ids] for part in case.query)
        _, labels = case.fields(0)
        truth = labels[ids]
        candidate = model.query(step.next_state * model.latent_scale, bound, query)
        diffusion = model.query(step.query_state * model.latent_scale, bound, query)
        local = {
            "all": torch.ones(len(ids), dtype=torch.bool, device=device),
            "near_wall": case.near[ids],
            "wake": case.wake[ids],
        }
        measure = case.measure[ids]
        active = case.channel[:3]
        row = {"case": path.stem, "samples": len(ids), "regions": {}}
        for region, mask in local.items():
            row["regions"][region] = {
                "candidate": direction_metrics(candidate, truth, active, measure, mask),
                "diffusion": direction_metrics(diffusion, truth, active, measure, mask),
            }
        report["families"].setdefault(f"{split}-{name}", {"cases": []})["cases"].append(row)
        for region in local:
            for variant in ("candidate", "diffusion"):
                summaries[(f"{split}-{name}", region)][variant].append(
                    row["regions"][region][variant]
                )
        processed += 1
        if processed % 100 == 0:
            print(f"{processed}/{len(selected)}", flush=True)

    for (group, region), variants in summaries.items():
        report["families"][group].setdefault("aggregate", {}).setdefault(region, {})
        for variant in ("candidate", "diffusion"):
            report["families"][group]["aggregate"][region][variant] = aggregate(
                variants[variant]
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    compact = {
        group: {
            region: {
                variant: {
                    key: values[key]
                    for key in ("cases", "cosine_mean", "angle_median_deg",
                                "positive_dot_fraction", "opposite_fraction",
                                "within_45_fraction", "vector_rmse", "speed_rmse",
                                "speed_bias", "components")
                }
                for variant, values in variants.items()
            }
            for region, variants in regions.items()
        }
        for group, regions in (
            (group, report["families"][group].get("aggregate", {}))
            for group in report["families"]
        )
    }
    print(json.dumps(compact, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", nargs="+", choices=("train", "valid", "test", "diagnostic"),
                        default=("train", "valid", "test"))
    parser.add_argument("--limit-per-family", type=int, default=0)
    parser.add_argument("--max-points", type=int, default=1024)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()

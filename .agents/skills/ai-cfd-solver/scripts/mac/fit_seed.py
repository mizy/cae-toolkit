"""@entry Fine-tune the steady decoder on its deployed diffusion-corrected state."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ai_cfd import save_checkpoint
from mac.diffusion_steady import load_bank, load_refiner, load_rows
from mac.steady import Decoder, Encoder, digest, export_decoder, load


def topology(case, device):
    """Build masks in the same x-fast, periodic-z order as the MAC seed."""
    nx, ny, nz = case["grid_cells"]
    solid = np.zeros(nx * ny * nz, dtype=bool)
    for first, count in case["geometry"]["solid_runs"]:
        solid[first : first + count] = True
    solid = solid.reshape(nz, ny, nx)
    wall = np.roll(solid, 1, axis=0) | np.roll(solid, -1, axis=0)
    wall[:, 1:] |= solid[:, :-1]
    wall[:, :-1] |= solid[:, 1:]
    wall[:, :, 1:] |= solid[:, :, :-1]
    wall[:, :, :-1] |= solid[:, :, 1:]
    if case["wall"] == "no_slip":
        wall[:, [0, -1], :] = True
    # Narrow passages have solid faces both ways around the periodic span.
    distances = []
    for direction in (-1, 1):
        distance = np.full(solid.shape, nz + 1)
        for offset in range(min(3, nz - 1), 0, -1):
            distance[np.roll(solid, direction * offset, axis=0)] = offset
        distances.append(distance)
    wet = ~solid
    gap = wet & (distances[0] + distances[1] <= 4)
    indices = np.flatnonzero(wet)
    return tuple(
        torch.as_tensor(value, device=device)
        for value in (wet, indices, (wet & wall).ravel()[indices], gap[:, :, 1:] & gap[:, :, :-1])
    )


def face_components(velocity, wet):
    """Recreate macSeed's face averaging and close faces touching solid."""
    u, v, w = velocity.unbind(-1)
    x = .5 * (u[:, :, :-1] + u[:, :, 1:]) * (wet[:, :, :-1] & wet[:, :, 1:])
    y = .5 * (v[:, :-1] + v[:, 1:]) * (wet[:, :-1] & wet[:, 1:])
    z = .5 * (w + w.roll(-1, 0)) * (wet & wet.roll(-1, 0))
    return x, y, z


def physics_terms(velocity, truth, grid, wall, gap, gap_target):
    """Use dimensionless velocity and the prescribed uniform inlet."""
    x, y, z = face_components(velocity, grid)
    inlet = grid[:, :, 0].to(x.dtype)
    outlet = velocity[:, :, -1, 0] * grid[:, :, -1]
    x_ports = torch.cat((inlet[:, :, None], x, outlet[:, :, None]), dim=2)
    y_ports = torch.nn.functional.pad(y, (0, 0, 1, 1))
    divergence = x_ports.diff(dim=2) + y_ports.diff(dim=1) + z - z.roll(1, 0)
    section = (x_ports.sum((0, 1)) / inlet.sum() - 1).square().mean()
    gap_count = gap.sum((0, 1))
    gap_flux = ((x * gap).sum((0, 1)) - gap_target) / gap_count.clamp_min(1)
    gap_error = gap_flux.square().sum() / (gap_count > 0).sum().clamp_min(1)
    wall_error = ((velocity - truth).square() * wall[..., None]).sum() / (3 * wall.sum().clamp_min(1))
    return torch.stack((gap_error, wall_error, section, divergence.square().sum() / grid.sum()))


def paired_targets(folder, items, resolution):
    """Read verified alternate fields sampled on the existing coarse wet cells."""
    if not folder:
        return {}, {}
    by_name = {item["name"]: item for item in items}
    targets, provenance = {}, {}
    for path in sorted(folder.glob("*.json")):
        name = path.stem
        if name not in by_name:
            raise ValueError(f"Paired labels must belong to a training geometry: {name}")
        item = by_name[name]
        receipt = json.loads(path.read_text())
        original = json.loads((item["sample"] / "sample.json").read_text())
        if receipt["case"] != name or receipt["caseSha256"] != original["caseSha256"]:
            raise ValueError(f"Mismatched geometry or operating conditions for {name}")
        if not all(receipt["output"][r]["accepted"] for r in ("coarse", "fine")):
            raise ValueError(f"Paired labels must both pass their stability check: {name}")
        info = receipt["output"][resolution]
        field = folder / f"{name}-{resolution}.f32"
        if digest(field) != info["sha256"]:
            raise ValueError(f"Paired label checksum mismatch: {name}")
        values = np.fromfile(field, "<f4").reshape(-1, 4)
        if values.shape != item["volume"].shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid paired label field: {name}")
        targets[name] = torch.from_numpy(values)
        provenance[name] = {"resolution": resolution, **info}
    if not targets:
        raise ValueError("Expected at least one paired training label")
    return targets, provenance


def prepare(args, model, device):
    refiner, provenance = load_refiner(args.corrector, args.base, "cpu")
    ref_manifest = json.loads(args.manifest.read_text())
    if ref_manifest["source_corrector_sha256"] != digest(args.corrector):
        raise ValueError("Corrector and browser manifest disagree")
    noise = ref_manifest["initial_noise"]
    seed = noise["reference_seed"]
    if not torch.equal(
        torch.randn(refiner.scale.shape, generator=torch.Generator().manual_seed(seed)),
        torch.tensor(noise["reference_values"]),
    ):
        raise ValueError("The CPU generator does not reproduce the archived browser noise")
    rows = load_rows(args.data)
    groups = {row["maskHash"] for row in rows if row["split"] == "train"}
    if groups != set(provenance["train_groups"]) or groups & set(provenance["heldout_groups"]):
        raise ValueError("Seed training must use only the original geometry training groups")
    items = load_bank(args.data, rows, model.side, {"train"})
    pressure_scale = torch.cat([item["volume"][:, 3] for item in items]).square().mean().sqrt().clamp_min(1)
    targets, label_provenance = paired_targets(args.paired_labels, items, args.label_resolution)
    encoder = Encoder(model).eval()
    decoder = Decoder(model).eval()
    with torch.no_grad():
        for item in items:
            cfg = json.loads((item["sample"] / "sample.json").read_text())["sourceCase"]
            state = encoder(item["surface"], item["upper"], item["conditions"])
            corrected = refiner.correct(*state, item["surface"], item["conditions"], item["upper"],
                                        torch.Generator().manual_seed(seed))
            item["state"] = tuple(v.to(device) for v in (corrected, *state[1:]))
            grid, indices, wall_wet, gap = topology(cfg, device)
            if len(indices) != len(item["coords"]):
                raise ValueError("Case field and geometry indexing disagree")
            coords = ((item["coords"] * cfg["grid_cells"][1]) - .5).round().long()
            nx, ny, _ = cfg["grid_cells"]
            if not torch.equal((coords[:, 0] + nx * (coords[:, 1] + ny * coords[:, 2])).to(device), indices):
                raise ValueError("Training coordinates are not in MAC seed order")
            item["volume"] = targets.get(item["name"], item["volume"]).to(device)
            dense = torch.zeros((grid.numel(), 3), device=device)
            dense[indices] = item["volume"][:, :3]
            truth = dense.reshape(*grid.shape, 3)
            wall = torch.zeros(grid.numel(), dtype=torch.bool, device=device)
            wall[indices] = wall_wet
            gap_target = (face_components(truth, grid)[0] * gap).sum((0, 1))
            item["physics"] = (truth, grid, wall.reshape_as(grid), gap, gap_target)
            item["indices"] = indices
            if args.farfield_anchor:
                # Preserve the deployed decoder away from walls while learning local repairs.
                farfield = torch.where(item["features"][:, 3] >= 2.5 / ny)[0]
                anchor = decoder(corrected, *state[1:], item["upper"],
                                 item["coords"][farfield], item["features"][farfield])
                item["anchor"] = (farfield.to(device), anchor[:, :3].to(device))
            for key in ("upper", "coords", "features"):
                item[key] = item[key].to(device)
    return items, pressure_scale.to(device), label_provenance


def fit(args):
    device = torch.device(args.device)
    model = load(args.base).requires_grad_(False).eval()
    items, pressure_scale, label_provenance = prepare(args, model, device)
    model.to(device)
    layers = ("query_net", "local_geometry", "velocity", "pressure")
    for name in layers:
        getattr(model, name).requires_grad_(True)
    decoder = Decoder(model)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * .03,
    )
    generator = torch.Generator().manual_seed(42)
    weights = torch.tensor(args.weights, device=device)
    history = []
    start = perf_counter()
    for epoch in range(args.epochs):
        total = torch.zeros(6, device=device)
        for j in torch.randperm(len(items), generator=generator).tolist():
            item = items[j]
            target = item["volume"]
            output = decoder(*item["state"], item["upper"], item["coords"], item["features"])
            error = output - target
            supervised = torch.stack((error[:, :3].square().mean(), (error[:, 3] / pressure_scale).square().mean()))
            if any(args.weights):
                physics = item["physics"]
                dense = torch.zeros_like(physics[0]).reshape(-1, 3).index_copy(0, item["indices"], output[:, :3])
                terms = physics_terms(dense.reshape_as(physics[0]), *physics)
            else:
                terms = torch.zeros(4, device=device)
            loss = supervised[0] + .3 * supervised[1] + weights @ terms
            if "anchor" in item:
                farfield, anchor = item["anchor"]
                loss = loss + args.farfield_anchor * (
                    (output[farfield, :3] - anchor).square().sum() / max(1, anchor.numel())
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += torch.cat((supervised, terms)).detach()
        schedule.step()
        if epoch == 0 or (epoch + 1) % 8 == 0 or epoch + 1 == args.epochs:
            record = dict(zip(("velocity_mse", "scaled_cp_mse", "gap_flux_mse", "wall_mse",
                               "section_flux_mse", "continuity_mse"), (total / len(items)).tolist(), strict=True))
            record.update(epoch=epoch + 1, seconds=perf_counter() - start)
            history.append(record)
            print(json.dumps(record), flush=True)
    train_groups = sorted(item["maskHash"] for item in items)
    save_checkpoint(args.out, {
        "format": "ai-cfd-mac-seed-decoder-v1",
        "base_sha256": digest(args.base),
        "corrector_sha256": json.loads(args.manifest.read_text())["corrector_sha256"],
        "state": {key: value.detach().cpu() for key, value in model.state_dict().items()
                  if key.split(".")[0] in layers},
        "weights": args.weights,
        "farfield_anchor": args.farfield_anchor,
        "paired_labels": label_provenance,
        "train_groups": train_groups,
        "epochs": args.epochs,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "history": history,
    })


def export(args):
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if checkpoint["format"] != "ai-cfd-mac-seed-decoder-v1" or checkpoint["base_sha256"] != digest(args.base):
        raise ValueError("Incompatible seed decoder checkpoint")
    model = load(args.base).eval()
    model.load_state_dict(checkpoint["state"], strict=False)
    torch.backends.mha.set_fastpath_enabled(False)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "decoder.onnx"
    upper = torch.tensor([2.4, 1., .2])
    with torch.no_grad():
        state = Encoder(model)(torch.zeros(model.side**3, 10), upper, torch.tensor([1.4, 1., 0., 0., 0.]))
        export_decoder(Decoder(model), state, upper, path)
    manifest = {key: checkpoint[key] for key in ("format", "base_sha256", "corrector_sha256", "train_groups", "weights")}
    manifest.update(decoder_sha256=digest(path), checkpoint_sha256=digest(args.checkpoint),
                    farfield_anchor=checkpoint.get("farfield_anchor", 0),
                    paired_labels=checkpoint.get("paired_labels", {}))
    (args.out / "seed-decoder.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("fit")
    for arg in ("base", "corrector", "manifest", "data", "out"):
        train.add_argument(arg, type=Path)
    train.add_argument("--epochs", type=int, default=96)
    train.add_argument("--lr", type=float, default=.0006)
    train.add_argument("--device", default="cuda")
    train.add_argument("--weights", nargs=4, type=float, default=[3., 1.5, 2., 2.],
                       metavar=("GAP", "WALL", "SECTION", "CONTINUITY"))
    train.add_argument("--farfield-anchor", type=float, default=0)
    train.add_argument("--paired-labels", type=Path)
    train.add_argument("--label-resolution", choices=("coarse", "fine"))
    write = commands.add_parser("export")
    for arg in ("base", "checkpoint", "out"):
        write.add_argument(arg, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "export":
        export(args)
    else:
        if bool(args.paired_labels) != bool(args.label_resolution):
            parser.error("Specify both --paired-labels and --label-resolution")
        if (args.epochs < 1 or not math.isfinite(args.lr) or args.lr <= 0 or
                any(not math.isfinite(value) or value < 0 for value in (*args.weights, args.farfield_anchor))):
            parser.error("Expected positive epochs and learning rate, plus finite nonnegative weights")
        fit(args)


if __name__ == "__main__":
    main()

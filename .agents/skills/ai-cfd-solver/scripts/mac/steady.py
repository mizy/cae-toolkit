"""@entry Fine-tune or export the project's actual spatial LatentSolver for MAC steady seeds."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from latent_solver import CaseField, LatentSolver


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode_state(model, surface, upper, conditions, controls, *, geometry_offset=None):
    """@entry Bind the steady geometry and return the single coordinate-query state."""
    bounds = torch.stack((upper * 0, upper))
    # Load probes are unused in this volume-only prediction.
    empty = upper.new_empty((0, 3))
    field = model.bind_surface(
        surface, bounds, conditions, empty, empty, upper[:0], upper,
        geometry_offset=geometry_offset,
    )
    initial = field.start(upper.new_zeros(4))
    frame = initial.step(0.5, controls)
    return frame.z, field.geometry, field.a, field.b


class Encoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, surface, upper, conditions):
        return encode_state(
            self.model, surface, upper, conditions,
            conditions.new_tensor([1.0, 0.0, 0.0, 0.0, 0.0]),
        )


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def point_features(self, state, geometry, a, b, upper, xyz, detail):
        bounds = torch.stack((upper * 0, upper))
        empty = upper.new_empty((0, 3))
        field = CaseField(
            self.model, bounds, geometry, a, b, empty, empty, upper[:0], upper
        )
        ids, w = self.model.stencil(xyz, bounds)
        return field.interpolate_features(state, xyz, ids, w, detail)

    def decode_features(self, features, detail):
        velocity = self.model.velocity(features)
        if self.model.config.get("external_freestream"):
            # Residual velocity approaches the declared +X freestream at the physical box boundary.
            distance = detail[:, 14:15]
            velocity = velocity * (distance / 0.02).clamp(0, 1)
            velocity = velocity + velocity.new_tensor([1.0, 0.0, 0.0])
        return torch.cat((velocity, self.model.pressure(features)), dim=-1)

    def forward(self, state, geometry, a, b, upper, xyz, detail):
        features = self.point_features(state, geometry, a, b, upper, xyz, detail)
        return self.decode_features(features, detail)


def load(path):
    model = LatentSolver.from_checkpoint(path)
    if model.geometry_encoder is not None or not model.supervised["volume"].all():
        raise ValueError(
            "This Cartesian adapter needs a sampled-boundary trajectory checkpoint with all four volume channels"
        )
    return model


def export_decoder(decoder, state, upper, path):
    """Write the shared variable-length coordinate-query ONNX contract."""
    torch.onnx.export(
        decoder,
        (*state, upper, torch.full((3, 3), .1), torch.zeros(3, decoder.model.detail_width)),
        path,
        input_names=["state", "geometry", "a", "b", "upper", "xyz", "detail"],
        output_names=["volume"],
        dynamic_axes={"xyz": {0: "points"}, "detail": {0: "points"}, "volume": {0: "points"}},
        dynamo=False, opset_version=17, external_data=False,
    )


def export(args):
    model = load(args.checkpoint)
    side = model.side
    enc, dec = Encoder(model).eval(), Decoder(model).eval()
    top = torch.tensor([2.4, 1.0, 0.2])
    inp = (torch.zeros(side**3, model.surface_width), top, torch.tensor([1.4, 1.0, 0.0, 0.0, 0.0]))
    opts = {"dynamo": False, "opset_version": 17, "external_data": False}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        state = enc(*inp)
        torch.onnx.export(
            enc,
            inp,
            args.out / "encoder.onnx",
            input_names=["surface", "upper", "conditions"],
            output_names=["state", "geometry", "a", "b"],
            **opts,
        )
        export_decoder(dec, state, top, args.out / "decoder.onnx")
    meta = {
        "format": "ai-cfd-mac-steady-v1",
        "side": side,
        "source_sha256": digest(args.checkpoint),
        "encoder_sha256": digest(args.out / "encoder.onnx"),
        "decoder_sha256": digest(args.out / "decoder.onnx"),
        "latent_dt": 0.5,
        "reference_length": "domain_height",
        "reference_speed": "inlet_speed",
        "volume": ["u/U", "v/U", "w/U", "Cp"],
    }
    if model.config.get("external_freestream"):
        meta["boundary_profile"] = "external-freestream"
    (args.out / "model.json").write_text(json.dumps(meta, indent=2))


def read_sample(root, row, side, source=None):
    if Path(row["name"]).name != row["name"] or row["name"] in ("", ".", ".."):
        raise ValueError("Invalid feedback identifier")
    sample = source if source is not None else root / row["name"]
    audit = json.loads((sample / "sample.json").read_text())
    if (
        audit["status"] != "passed"
        or audit["split"] not in ("unassigned", row["split"])
        or audit["maskHash"] != row["maskHash"]
    ):
        raise ValueError(f"Unaccepted or mismatched feedback {sample}")
    if audit["side"] != side or audit["target_kind"] != "accepted_steady_volume":
        raise ValueError("Incompatible steady training sample")
    case = audit["sourceCase"]
    n = int(np.prod(case["grid_cells"]))
    mask = np.zeros(n, "<u4")
    for first, count in case["geometry"]["solid_runs"]:
        mask[first : first + count] = 1
    if hashlib.sha256(mask.tobytes()).hexdigest() != row["maskHash"]:
        raise ValueError("Feedback geometry differs from its group")
    policy, window = audit["policy"], audit["lastWindow"]
    if not (
        audit["maxDiv"] <= 0.0005
        and window["accurate"]
        and window["streak"] >= policy["streak"]
        and audit["step"] * audit["dt"] >= policy["minS"]
        and all(
            window["delta"][k] <= policy[k]
            for k in ("velocity", "pressure", "drop", "share")
        )
        and all(window[k] <= policy[k] for k in ("volumeError", "massImbalance"))
    ):
        raise ValueError("Feedback does not meet its MAC acceptance criteria")
    arrays = {}
    for name, width in [
        ("upper", 3),
        ("conditions", 5),
        ("surface", 10),
        ("coords", 3),
        ("features", 13),
        ("volume", 4),
    ]:
        path = sample / (name + ".f32")
        if digest(path) != audit["sha256"][name]:
            raise ValueError(f"Feedback checksum mismatch: {path}")
        a = torch.from_numpy(np.fromfile(path, "<f4").reshape(-1, width))
        if not a.isfinite().all():
            raise ValueError("Nonfinite feedback")
        arrays[name] = a.flatten() if name in ("upper", "conditions") else a
    if arrays["surface"].shape != (side**3, 10) or not (
        len(arrays["coords"])
        == len(arrays["features"])
        == len(arrays["volume"])
        == int((mask == 0).sum())
    ):
        raise ValueError("Feedback dimensions disagree")
    return arrays


def fit(args):
    from ai_cfd import save_checkpoint

    model = load(args.checkpoint)
    rows = json.loads((args.data / "cases.json").read_text())
    groups = {}
    for row in rows:
        if (
            row["split"] not in ("train", "validation", "test")
            or groups.setdefault(row["maskHash"], row["split"]) != row["split"]
        ):
            raise ValueError("Geometry groups overlap or have no partition")
    parent = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    previous = set(parent.get("train_groups", []))
    prior_validation = set(parent.get("validation_groups", []))
    if any(
        k in previous and v != "train" or k in prior_validation and v == "train"
        for k, v in groups.items()
    ):
        raise ValueError("Feedback partition conflicts with the parent checkpoint")
    train = [
        read_sample(args.data, r, model.side) for r in rows if r["split"] == "train"
    ]
    val = [
        read_sample(args.data, r, model.side)
        for r in rows
        if r["split"] == "validation"
    ]
    if not train or not val:
        raise ValueError("Need disjoint training and validation geometry groups")
    enc, dec = Encoder(model), Decoder(model)
    # Condition pressure-head optimization without changing the parent model at initialization.
    scale = (
        torch.cat([c["volume"][:, 3] for c in train])
        .square()
        .mean()
        .sqrt()
        .clamp(min=1)
        .item()
    )
    with torch.no_grad():
        model.pressure.weight.div_(scale)
        model.pressure.bias.div_(scale)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=args.lr * 0.02
    )
    units = torch.tensor([1.0, 1.0, 1.0, scale])

    def loss(case, ids):
        e = enc(case["surface"], case["upper"], case["conditions"])
        v = dec(*e, case["upper"], case["coords"][ids], case["features"][ids])
        return (v - case["volume"][ids] / units).square().mean()

    history = []
    best = float("inf")
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            for index in torch.randperm(len(train)):
                c = train[index]
                ids = torch.randint(len(c["coords"]), (512,))
                opt.zero_grad(set_to_none=True)
                err = loss(c, ids)
                err.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            schedule.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                score = float(
                    torch.stack([loss(c, slice(None, None, 4)) for c in val]).mean()
                )
            history.append([epoch, score])
            print(epoch, score, flush=True)
            if score < best:
                best = score
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                state["pressure.weight"] *= scale
                state["pressure.bias"] *= scale
                sup = {k: torch.zeros_like(v) for k, v in model.supervised.items()}
                sup["volume"][:] = True
                save_checkpoint(
                    args.out,
                    {
                        "format": "ai-cfd-model-v2",
                        "config": model.config,
                        "state": state,
                        "supervised": sup,
                        "task": "steady_mac_field",
                        "parent_sha256": digest(args.checkpoint),
                        "epoch": epoch,
                        "train_groups": sorted(
                            previous | {k for k, v in groups.items() if v == "train"}
                        ),
                        "validation_groups": sorted(
                            prior_validation
                            | {k for k, v in groups.items() if v == "validation"}
                        ),
                    },
                )
    args.out.with_suffix(".history.json").write_text(json.dumps(history))


def configure_cli(sub, short=False):
    for command in ["export", "fit"]:
        name = command if short else command + "-mac-steady"
        p = sub.add_parser(name)
        p.add_argument("checkpoint", type=Path)
        p.add_argument("out", type=Path)
        if command == "fit":
            p.add_argument("data", type=Path)
            p.add_argument("--epochs", type=int, default=160)
            p.add_argument("--lr", type=float, default=0.0015)


def run_command(args):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if args.command.startswith("export"):
        export(args)
    else:
        if args.epochs <= 0 or not np.isfinite(args.lr) or args.lr <= 0:
            raise ValueError("Expected positive epochs and learning rate")
        fit(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    configure_cli(parser.add_subparsers(dest="command", required=True), short=True)
    run_command(parser.parse_args())

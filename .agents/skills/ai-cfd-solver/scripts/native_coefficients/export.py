"""One-time interchange of a trusted V3 checkpoint and its immutable inputs with LibTorch."""

import argparse
import hashlib
import json
import os
import sys
import warnings
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adaptive_geometry import GeometryGrid
from batched_geometry import BatchedGeometryCode, layout
from coefficient_pretrain import load_surfaces, read_manifest
from latent_solver import LatentSolver


class Buffers(nn.Module):
    def forward(self, marker):
        return marker


class StaticGraph(nn.Module):
    def __init__(self, model, ratio):
        super().__init__()
        self.model = model
        self.ratio = ratio

    def forward(
        self,
        coarse_input,
        pad,
        fine_input,
        gather,
        reverse,
        destinations,
        active,
        child_rows,
        origin,
        shape,
        pitch,
        bounds,
        conditions,
        surface,
        areas,
        reference,
    ):
        enc = self.model.geometry_encoder
        coarse = enc.coarse_embed(coarse_input)
        fine = enc.local(enc.fine_embed(fine_input))
        windows = fine.flatten(0, 1)[gather.clamp_min(0)]
        attended = enc.shifted(windows, src_key_padding_mask=gather < 0)
        fine = attended.flatten(0, 1)[reverse].reshape_as(fine)
        hint = enc.hint(torch.cat((fine.mean(1), fine.std(1, unbiased=False)), -1))
        coarse = (
            coarse.flatten(0, 1)
            .index_add(0, destinations, hint * active[:, None])
            .reshape_as(coarse)
        )
        coarse = enc.global_block(coarse, src_key_padding_mask=pad)
        code = BatchedGeometryCode(
            coarse, pad, fine, child_rows, origin, shape, pitch, self.ratio
        )
        xyz, normals = surface.split(3, dim=-1)
        samples = bounds.new_zeros((bounds.shape[0], self.model.side**3, 10))
        field = self.model.bind_surface(
            samples,
            bounds,
            conditions,
            xyz,
            normals,
            areas,
            reference,
            geometry_code=code,
        )
        return field.coefficients(field.static_state(), self.model.stencil(xyz, bounds))


def graph_inputs(batch, ratio, samples, device):
    zeros = torch.zeros
    cells, parents = 128, 128
    n = ratio**3
    bounds = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]]).repeat(batch, 1, 1)
    arrays = (
        zeros(batch, cells, 17),
        zeros(batch, cells, dtype=torch.bool),
        zeros(parents, n, 17),
        torch.arange(parents * n).reshape(parents, n),
        torch.arange(parents * n),
        zeros(parents, dtype=torch.long),
        torch.ones(parents, dtype=torch.bool),
        zeros(batch, cells, dtype=torch.long),
        zeros(batch, 3),
        torch.full((batch, 3), 4),
        torch.ones(batch),
        bounds,
        zeros(batch, 5),
        zeros(batch, samples, 6),
        torch.ones(batch, samples),
        zeros(batch, 7),
    )
    return tuple(v.to(device) for v in arrays)


def save_buffers(path, buffers):
    carrier = Buffers()
    for key, value in buffers.items():
        carrier.register_buffer(key, torch.as_tensor(value))
    torch.jit.trace(carrier, (torch.zeros(1),)).save(str(path))


def export_graphs(model, state, best_state, micro, ratio, samples, out):
    device = "mps"
    model.restore_weights(state)
    graph = StaticGraph(model.to(device), ratio).train()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        scripted = torch.jit.trace(
            graph,
            graph_inputs(micro, ratio, samples, device),
            check_trace=False,
        )
    # Tracing Python scalar expressions can encode float64 zero-dimensional
    # tensors even for an FP32 model. Metal requires FP32 scalar constants.
    for submodule in scripted.modules():
        for method in submodule._c._method_names():
            for node in submodule._c._get_method(method).graph.nodes():
                if (
                    node.kind() == "prim::Constant"
                    and node.hasAttribute("value")
                    and node.kindOf("value") == "t"
                ):
                    value = node.t("value")
                    if value.dtype == torch.float64:
                        value = value.float()
                        node.t_("value", value)
                        node.output().setType(
                            torch._C.TensorType.create_from_tensor(value)
                        )
    scripted.save(str(out / "initial.pt"))
    scripted.model.load_state_dict(best_state)
    scripted.save(str(out / "initial-best.pt"))


def export(args):
    """@entry Convert existing data once. The native executable owns each training epoch."""
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    s = torch.load(args.resume, map_location="cpu", weights_only=True)
    best = s["best_checkpoint"]
    if best["format"] != "ai-cfd-static-pretrain-v3" or not s["job"]["resample"]:
        raise ValueError(
            "Expected a restartable adaptive coefficient run with native surface draws"
        )
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "dataset.pt").exists():
        raise FileExistsError("Use an empty native export directory")
    rows, digest = read_manifest(args.manifest, args.meshes)
    rows = [r for r in rows if r["split"] in ("train", "val")]
    meta = json.loads((args.meshes / "source.json").read_bytes())
    if (
        digest != s["job"]["manifest"]
        or s["job"]["cache"]
        != hashlib.sha256((args.meshes / "source.json").read_bytes()).hexdigest()
        or s["job"]["order_state_sha256"]
        != hashlib.sha256(args.order_state.read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Manifest, draw cache or order generator differs from checkpoint"
        )
    config = best["config"]
    model = LatentSolver(**config)
    # Reuse the original case conversion for conditions, axes, bounds and labels.
    sampled = LatentSolver(**{**config, "adaptive_geometry": False})
    pool = load_surfaces(rows, args.meshes, sampled, s["job"]["domain_bounds"])
    arrays, row_geometries, conditions, refs, labels = pool
    labels[:, ~best["static_supervised"]] = torch.nan
    bounds, areas = arrays[1].clone(), arrays[4].clone()
    del arrays, pool, sampled
    keys = list(dict.fromkeys(r["geometry_hash"] for r in rows))
    tkeys, vkeys = (
        {k: i for i, k in enumerate(meta["geometry_keys"][part])}
        for part in ("training", "validation")
    )
    origin = []
    shape = []
    pitch = []
    index = []
    ratio = None
    with ExitStack() as stack:
        names = ("coarse", "fine", "gather", "reverse", "parents", "nominal")
        files = {k: stack.enter_context((out / (k + ".bin")).open("wb")) for k in names}
        nc = nf = nw = 0
        for key in keys:
            with np.load(args.meshes / (key + ".npz")) as raw:
                grid = GeometryGrid.from_archive(raw)
                if (
                    grid is None
                    or grid.ratio not in (2, 4)
                    or ratio not in (None, grid.ratio)
                ):
                    raise ValueError(
                        "The native batch format requires a uniform refinement ratio of 2 or 4"
                    )
                ratio = grid.ratio
                c, f, g, r = layout(grid)
                nominal = np.concatenate([raw["xyz"], raw["normals"]], axis=-1)
                for name, value in zip(
                    names,
                    (
                        c.numpy(),
                        f.numpy(),
                        g.numpy(),
                        r.numpy(),
                        grid.parents.numpy(),
                        nominal,
                    ),
                    strict=True,
                ):
                    np.ascontiguousarray(value).tofile(files[name])
                wins = len(g) // ratio**3
                index.append(
                    (
                        nc,
                        len(c),
                        nf,
                        len(f),
                        nw,
                        wins,
                        tkeys.get(key, -1),
                        vkeys.get(key, -1),
                    )
                )
                nc += len(c)
                nf += len(f)
                nw += wins
                origin.append(grid.origin)
                shape.append(grid.shape)
                pitch.append(grid.pitch)
    train_ids = torch.tensor(
        [
            i
            for i, r in enumerate(rows)
            if r["split"] == "train" and torch.isfinite(labels[i]).any()
        ]
    )
    val_ids = torch.tensor([i for i, r in enumerate(rows) if r["split"] == "val"])
    wheel = torch.tensor(
        [i for i in val_ids.tolist() if keys[int(row_geometries[i])] in vkeys]
    )
    rng = torch.Generator().set_state(
        torch.load(args.order_state, map_location="cpu", weights_only=True)
    )
    epochs = s["job"]["epochs"]
    orders = torch.stack(
        [
            train_ids[torch.randperm(len(train_ids), generator=rng)]
            for _ in range(epochs)
        ]
    )
    draw_settings = []
    for name in ("training", "validation"):
        path = (args.meshes / (name + ".npy")).resolve()
        draw = np.load(path, mmap_mode="r")
        if (
            draw.dtype != np.float32
            or not draw.flags.c_contiguous
            or draw.shape[2:] != (meta["samples"], 6)
        ):
            raise ValueError("Expected contiguous float32 native surface draws")
        link = out / (name + ".npy")
        if not link.exists():
            link.symlink_to(os.path.relpath(path, out))
        draw_settings.extend([draw.offset, *draw.shape[:2]])
    epoch = len(s["history"])
    micro = args.microbatch
    if micro <= 0 or s["job"]["batch"] % micro:
        raise ValueError("A positive microbatch must divide the optimizer batch")
    group = s["optimizer"]["param_groups"]
    if len(group) != 1 or any(
        group[0].get(k, False)
        for k in ("amsgrad", "maximize", "capturable", "differentiable")
    ):
        raise ValueError("Expected one standard AdamW parameter group")
    group = group[0]
    moments = {}
    names = []
    for (name, _), pid in zip(model.named_parameters(), group["params"], strict=True):
        state = s["optimizer"]["state"].get(pid)
        if state:
            i = len(names)
            names.append("model." + name)
            for k in ("step", "exp_avg", "exp_avg_sq"):
                moments[k + str(i)] = state[k]
    (out / "optimizer-names.txt").write_text("".join(name + "\n" for name in names))
    save_buffers(out / "moments.pt", moments)
    export_graphs(model, s["state"], best["state"], micro, ratio, meta["samples"], out)
    order_hash = hashlib.sha256(orders.numpy().tobytes()).hexdigest()
    (out / "rows.json").write_text(json.dumps([r["case_id"] for r in rows]))
    (out / "export.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "manifest_sha256": digest,
                "training_order_sha256": order_hash,
                "start_epoch": epoch,
                "source_checkpoint_sha256": hashlib.sha256(
                    args.resume.read_bytes()
                ).hexdigest(),
                "geometry_cache_sha256": s["job"]["cache"],
                "initial_best_epoch": best["epoch"],
                "seed": s["job"]["seed"],
                "ratio": ratio,
                "samples": meta["samples"],
                "microbatch": micro,
                "checkpoint": str(args.resume.resolve()),
            },
            indent=2,
        )
    )
    save_buffers(
        out / "dataset.pt",
        {
            "index": torch.tensor(index),
            "origins": torch.stack(origin),
            "shapes": torch.stack(shape),
            "pitches": torch.tensor(pitch),
            "bounds": bounds,
            "areas": areas,
            "row_geometry": row_geometries,
            "conditions": conditions,
            "reference": refs,
            "labels": labels,
            "scale": best["train_target_scale"],
            "orders": orders,
            "validation_rows": val_ids,
            "wheel_rows": wheel,
            "train_rows": train_ids,
            "offsets": torch.tensor(meta["seed_offsets"]["validation"]),
            "settings": torch.tensor(
                [
                    epoch,
                    epochs,
                    s["job"]["batch"],
                    micro,
                    ratio,
                    meta["samples"],
                    best["epoch"],
                    *draw_settings,
                ]
            ),
            "settings_f": torch.tensor(
                [
                    best["validation_standardized_mse"],
                    s["schedule"]["base_lrs"][0],
                    s["schedule"]["eta_min"],
                    *group["betas"],
                    group["eps"],
                    group["weight_decay"],
                ],
                dtype=torch.float64,
            ),
        },
    )
    print(
        f"Exported {len(rows)} records, {len(keys)} native meshes, checkpoint epoch {epoch}.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "meshes", "resume", "order_state", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--microbatch", type=int, default=4)
    export(parser.parse_args())

"""@entry Convert the registered public steady-field corpus for joint latent training."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

from latent_loop.data import (
    axes, condition, freestream_frame, geometry_data, local_geometry,
)
from latent_loop.network import GRID, PROFILES


def planar_surface(kind, sdf):
    solid = (kind == 1) & (sdf <= 0)
    boundary = solid & ~binary_erosion(solid)
    shape = np.asarray(solid.shape)
    anchor = np.argwhere(boundary) / (shape - 1)
    lookup = cKDTree(anchor)
    normal = np.stack(np.gradient(sdf, *(1 / (shape - 1))), axis=-1)[boundary]
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-8)

    def evaluate(q):
        distance, index = lookup.query(q[:, :2])
        cells = np.rint(q[:, :2] * (shape - 1)).astype(int).clip(0, shape - 1)
        sign = np.where(solid[tuple(cells.T)], -1., 1.)
        return distance * sign, np.column_stack((anchor[index], q[:, 2])), np.pad(normal[index], ((0, 0), (0, 1)))

    return evaluate


def sampled_surface(queries, anchors, normals, tags):
    # The prepared corpora retain nearest boundary samples rather than watertight meshes.
    # Give rounded centroid duplicates one vote. Derive outward orientation from wet samples.
    internal_wall = (tags == 1) & ((anchors > .008) & (anchors < .992)).all(axis=1)
    select = (tags == 0) | internal_wall
    if not select.any():
        def evaluate(q):
            return np.ones(len(q)), q, np.zeros_like(q)
        return evaluate

    center = anchors[select]
    qn = normals[select]
    qn *= np.where(((queries[select] - center) * qn).sum(1, keepdims=True) >= 0, 1., -1.)
    _, keep = np.unique(np.round(center, 5), axis=0, return_index=True)
    center, qn = center[keep], qn[keep]
    tree = cKDTree(center)
    fluid = cKDTree(queries)

    def evaluate(q):
        distance, index = tree.query(q)
        near, normal = center[index], qn[index]
        # Reject inferred solids when nearby samples show that the region is wet.
        signed_plane = ((q - near) * normal).sum(1)
        inside = (signed_plane < -.002) & (fluid.query(q)[0] > .55 * distance)
        return np.where(inside, -distance, distance), near, normal

    return evaluate


def convert(path, score_holdout=False, obstacle=None, grid=GRID):
    with np.load(path, allow_pickle=False) as raw:
        upper = raw["upper"].astype("f8")
        cfg = raw["conditions"]
        physical = raw["xyz"]
        data = raw["values"]
        detail = raw["detail"]
        speed = float(raw["U"])
        scope = raw["holdout"] if score_holdout else np.ones(len(data), dtype=bool)
        generic = obstacle is None and cfg[4] == 1
        vehicle = cfg[4] == 2 or "windsor" in path.stem
    if score_holdout:
        # Keep calibration and scoring arrays for this spatial holdout separate from its fit file.
        physical, data, detail = physical[scope], data[scope], detail[scope]
    frame = freestream_frame(cfg[1:4])
    query = .5 + (physical / upper - .5) @ frame.T
    anchors = .5 + ((physical - detail[:, :3]) / upper - .5) @ frame.T
    normals = (detail[:, 4:7] * upper) @ frame.T
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-8)
    tags = detail[:, 7:].argmax(1)
    if obstacle is not None and not np.array_equal(frame, np.eye(3)):
        raise ValueError("Planar source must use its declared +X frame")
    evaluate = planar_surface(*obstacle) if obstacle is not None else sampled_surface(query, anchors, normals, tags)
    geometry = local_geometry(evaluate)
    static = geometry_data(evaluate, geometry, query, grid)
    if not static["wet"].any():
        raise ValueError(f"No fluid latent sites in {path.name}")
    distance, index = cKDTree(query).query(axes(grid), k=4)
    weights = 1 / distance.clip(1e-6)
    weights /= weights.sum(1, keepdims=True)
    velocity_mask = np.isfinite(data[:, :3]).all(0)
    channels = np.r_[velocity_mask, np.isfinite(data[:, 3]).all(), False].astype("f4")
    if not channels[:2].all():
        raise ValueError(f"Missing in-plane velocity in {path.name}")
    values = np.zeros((1, len(data), 5), dtype="f4")
    finite = np.where(np.isfinite(data), data, 0)
    values[0, :, :3] = finite[:, :3] @ frame.T
    values[0, :, 3] = finite[:, 3]
    channels[:3] = abs(frame) @ channels[:3]
    # Derive six face labels from documented planar/vehicle conditions and
    # actual nearest boundary types for the remaining prepared fields.
    box_tags = [1, 2, 3, 3, 4, 4] if obstacle is not None else [1, 2, 4, 4, 3, 4] if vehicle else [0] * 6
    if obstacle is None and not vehicle:
        type_map = [0, 3, 1, 2, 4, 0]
        for axis in range(3):
            for face in (0, 1):
                at = (abs(anchors[:, axis] - face) < .035) & (tags != 0)
                if at.any():
                    box_tags[2 * axis + face] = type_map[np.bincount(tags[at], minlength=6).argmax()]
    cond = condition(speed, abs(frame) @ upper, True, box_tags, np.exp(float(cfg[0])))
    cond[12] = float(obstacle is not None or generic)
    body = anchors[tags == 0]
    wake = np.zeros(len(query), dtype=bool)
    if len(body):
        low, high = body.min(0), body.max(0)
        width = (high - low).clip(.02)
        wake = ((query[:, 0] >= high[0]) & (query[:, 0] <= high[0] + 2 * width[0]) &
                ((query[:, 1:] >= low[1:] - .25 * width[1:]) &
                 (query[:, 1:] <= high[1:] + .25 * width[1:])).all(axis=1))
    return dict(**static, source=values, qsource=np.arange(len(data)), sample_ids=index,
                sample_weights=weights.astype("f4"), measure=np.ones(len(data), "f4"),
                near=abs(static["wall"][:, 0]) < .05, wake=wake, probe=-1, channels=channels,
                condition=cond, dt=0., seconds=0., speed=speed, steady=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("foundation", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validation-count", type=int, default=30)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="c")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()
    root, out = args.foundation, args.output
    grid = PROFILES[args.profile]["grid"]
    out.mkdir(parents=True, exist_ok=True)
    records = json.loads((args.baseline / "sources.json").read_text())
    if args.skip_baseline:
        records = []
    else:
        for row in records:
            name = row["name"] + ".npz"
            if not (out / name).exists():
                (out / name).hardlink_to(args.baseline / name)

    def write(path, family, split, obstacle=None):
        name = f"{split}-{family}-{path.stem}"
        target = out / (name + ".npz")
        if not target.exists():
            data = convert(path, score_holdout=split == "diagnostic", obstacle=obstacle, grid=grid)
            np.savez_compressed(target, **data)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        return dict(name=name, reference=family, input=str(path), sha256=digest)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for group, directory in (("aerozoo", root / "aero-cases/train"),
                                 ("ahmedml", root / "vehicle-cases/ahmed/train"),
                                 ("windsorml", root / "vehicle-cases/windsor/train"),
                                 ("flow360", root / "flow-cases/train")):
            files = sorted(directory.glob("*.npz"))
            if group == "aerozoo":
                # The two finer training bindings already appear in the baseline.
                files = [p for p in files if int(p.stem.split("-")[1]) not in (509, 1382, 2201)]
            if group in ("ahmedml", "windsorml"):
                inventory = json.loads((directory.parent / "inventory.json").read_text())
                if any(p.stem not in inventory["train"] or p.stem in inventory["val"] + inventory["test"] for p in files):
                    raise ValueError("Vehicle geometry split crosses train and heldout")
            records.extend(pool.map(lambda p: write(p, group, "train"), files))
            print(group, len(files), flush=True)
        records.append(write(root / "flow-cases/test/flow360-block.npz", "flow360", "diagnostic"))

        import h5py

        for split in ("train", "val", "test", "ood_blockage", "ood_rotation", "ood_position"):
            with h5py.File(root / f"planar/{split}.h5") as source:
                names = source["case_name"].asstr()[:]
                eligible = np.arange(len(names)) if split == "train" else np.linspace(
                    0, len(names) - 1, min(args.validation_count, len(names)), dtype=int)
                for start in range(0, len(eligible), args.workers * 3):
                    block = eligible[start:start + args.workers * 3]
                    tasks = [(root / f"planar-fine-cases/{split}/{names[i]}.npz", source["fields"][i, 4:6]) for i in block]

                    def planar(item):
                        path, masks = item
                        return write(path, "mscofd" if split == "train" else f"mscofd-{split}",
                                     "train" if split == "train" else "valid" if split == "val" else "test",
                                     tuple(masks))

                    records.extend(pool.map(planar, tasks))
                    if start == 0 or start // (args.workers * 3) % 50 == 0:
                        print("MS-COFD", split, start + len(block), "/", len(eligible), flush=True)
    (out / "sources.json").write_text(json.dumps(records, indent=2) + "\n")
    print(dict(Counter(row["name"].split("-")[0] for row in records)), flush=True)


if __name__ == "__main__":
    main()

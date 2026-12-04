"""Prepare independent epoch draws from native triangles and fixed diagnostic draws on validation meshes."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from prepare_coefficient_meshes import (
    add_native_grid,
    geometry_draws,
    geometry_jobs,
    load_json,
    write_surface,
)


@lru_cache(maxsize=2)
def draw_file(path):
    return np.load(path, mmap_mode="r+")


def prepare_draws(item, grid_spec=None):
    job, split, index, offsets = item
    key, *_, out = job
    path = out / (key + ".npz")
    if path.exists():
        return
    # Draw zero is always canonical. Only train meshes get epoch draws.
    draws = geometry_draws(job, offsets, grid_spec)
    canonical = next(draws)
    if grid_spec is not None:
        add_native_grid(job, canonical, grid_spec)
    if split is not None:
        array = draw_file(out / (split + ".npy"))
        if split == "validation":
            array[0, index] = np.concatenate(
                (canonical["xyz"], canonical["normals"]), axis=-1
            )
        start = int(split == "validation")
        for i, geometry in enumerate(draws, start):
            array[i, index] = np.concatenate(
                (geometry["xyz"], geometry["normals"]), axis=-1
            )
    # The canonical file also marks all draws for this geometry as complete.
    write_surface(path, canonical)


def main():
    """@entry Prepare per-epoch training samples and repeatable validation perturbations."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--source-root", type=Path, required=True)
    ap.add_argument("--geometry-grid", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--validation-source", default="drivaerrim")
    args = ap.parse_args()
    if min(args.epochs, args.samples, args.workers) < 1:
        ap.error("Expected positive epochs, samples and workers")
    rec = [
        r for r in load_json(args.manifest)["cases"] if r["split"] in {"train", "val"}
    ]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    jobs = geometry_jobs(rec, args.source_root.resolve(), out, args.samples)
    keys = {
        "training": list(
            dict.fromkeys(r["geometry_hash"] for r in rec if r["split"] == "train")
        ),
        "validation": list(
            dict.fromkeys(
                r["geometry_hash"]
                for r in rec
                if r["split"] == "val" and r["source"] == args.validation_source
            )
        ),
    }
    offsets = {
        "training": [10000 + 10 * i for i in range(args.epochs)],
        "validation": [0, 100, 200, 300, 400, 500],
    }
    files = {p for job in jobs.values() for p, _ in job[1]}
    stamp = {
        "quadrature_version": 1,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "samples": args.samples,
        "geometry_keys": keys,
        "seed_offsets": offsets,
        "validation_source": args.validation_source,
        "unique_geometry": len(jobs),
        "source_files": len(files),
        "files_stat_sha256": hashlib.sha256(
            repr(
                sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
            ).encode()
        ).hexdigest(),
        "recipe_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
            + Path(__file__).with_name("prepare_coefficient_meshes.py").read_bytes()
        ).hexdigest(),
    }
    plan = out / "draw-plan.json"
    grid_spec = load_json(args.geometry_grid) if args.geometry_grid else None
    if grid_spec is not None:
        stamp["geometry_grid"] = grid_spec
        stamp["voxel_recipe_sha256"] = hashlib.sha256(
            Path(__file__).with_name("prepare_voxels.py").read_bytes()
        ).hexdigest()
    if plan.exists():
        prior = load_json(plan)
        prior.setdefault("quadrature_version", 1)
        if prior.get("geometry_grid") != grid_spec or any(
            prior.get(k) != v for k, v in stamp.items() if k != "recipe_sha256"
        ):
            raise ValueError("Draw plan differs from the existing cache")
        if prior["recipe_sha256"] != stamp["recipe_sha256"] and (
            not (out / "source.json").is_file()
            or not all((out / (key + ".npz")).is_file() for key in jobs)
        ):
            raise ValueError("Incomplete draw cache was built with a different sampler")
        stamp = prior
    else:
        if any(out.iterdir()):
            raise ValueError("Use an empty directory for a new draw plan")
        plan.write_text(json.dumps(stamp, indent=2))
    work = []
    for split, geometry_keys in keys.items():
        if not geometry_keys:
            raise ValueError(f"No {split} geometry")
        shape = (len(offsets[split]), len(geometry_keys), args.samples, 6)
        path = out / (split + ".npy")
        if path.exists():
            if np.load(path, mmap_mode="r").shape != shape:
                raise ValueError("Incorrect draw bank shape")
        else:
            if any((out / (key + ".npz")).exists() for key in geometry_keys):
                raise ValueError("Draw bank missing for already prepared geometry")
            del_array = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.float32, shape=shape
            )
            del del_array
        draws = tuple(offsets[split])
        if split == "training":
            draws = (0, *draws)
        work.extend(
            (jobs.pop(key), split, i, draws) for i, key in enumerate(geometry_keys)
        )
    work.extend((job, None, None, (0,)) for job in jobs.values())
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(
            pool.map(partial(prepare_draws, grid_spec=grid_spec), work, chunksize=4), 1
        ):
            if i % 200 == 0:
                print(f"{i}/{len(work)} meshes", flush=True)
    (out / "source.json").write_text(json.dumps(stamp, indent=2))
    print(f"Ready: {len(work)} meshes, {args.samples} points per draw", flush=True)


if __name__ == "__main__":
    main()

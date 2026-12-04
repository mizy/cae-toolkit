"""Prepare surface quadrature directly from the legacy coefficient catalogue's STL/VTP files."""

import argparse
import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
from prepare_voxels import prepare_voxels

VEHICLE_MANIFESTS = {
    "ahmedml": "public-data/ahmedml/full-source.json",
    "windsorml": "public-data/windsorml/full-source-deduplicated.json",
    "drivaerml": "public-data/drivaerml/full-training_manifest.json",
    "builtin_assumed": "all-builtin-training/run26-upright/source.json",
}
RIM_FIXED = (
    "Car_Body",
    "WheelHouse_FL",
    "WheelHouse_RL",
    "WheelSupport_FL",
    "WheelSupport_RL",
)


def load_json(path):
    return json.loads(path.read_bytes())


def triangles(path):
    if path.suffix.lower() == ".stl":
        with path.open("rb") as stream:
            header = stream.read(84)
        count = int.from_bytes(header[80:84], "little")
        if 84 + count * 50 == path.stat().st_size:
            dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            return np.memmap(path, mode="r", offset=84, dtype=dtype, shape=(count,))[
                "v"
            ]
        import pyvista as pv
        from vtkmodules.vtkIOGeometry import vtkSTLReader

        reader = vtkSTLReader()
        reader.SetFileName(str(path))
        reader.MergingOff()
        reader.Update()
        mesh = pv.wrap(reader.GetOutput())
    else:
        import pyvista as pv

        mesh = pv.read(path).triangulate()
    if not mesh.is_all_triangles:
        raise ValueError(f"Expected triangles in {path}")
    return np.asarray(mesh.points)[mesh.regular_faces]


def sample_part_draws(path, samples, offsets):
    tri = triangles(path)
    if not len(tri) or not np.isfinite(tri).all():
        raise ValueError(f"Invalid mesh {path}")
    bounds = np.stack((tri.min(axis=(0, 1)), tri.max(axis=(0, 1))))
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    double_area = np.linalg.norm(cross, axis=1)
    cumulative = np.cumsum(double_area, dtype=np.float64)
    if not cumulative[-1] > 0:
        raise ValueError(f"Mesh has no positive-area triangles: {path}")
    draws = []
    for offset in offsets:
        rng = np.random.default_rng(4201 + offset)
        ids = cumulative.searchsorted(
            (np.arange(samples) + rng.random(samples)) * (cumulative[-1] / samples),
            side="right",
        )
        selected = tri[ids]
        bary = rng.random((samples, 2))
        bary = np.where(bary.sum(axis=1, keepdims=True) > 1, 1 - bary, bary)
        xyz = selected[:, 0] + (
            bary[..., None] * (selected[:, 1:] - selected[:, :1])
        ).sum(axis=1)
        draws.append(
            (xyz, cross[ids] / double_area[ids, None], bounds, cumulative[-1] / 2)
        )
    return draws


shared_rim_draws = lru_cache(maxsize=len(RIM_FIXED))(sample_part_draws)


def canonical_basis(front, up):
    eye = np.eye(3)

    def axis(label):
        return eye["xyz".index(label[1])] * (1 if label[0] == "+" else -1)

    x, z = -axis(front), axis(up)
    return np.stack((x, np.cross(z, x), z))


def assemble_surface(
    parts, front, up, clearance, unit, samples, offset, grid_spec=None
):
    xyzs, normals, bounds, masses = [], [], [], []
    for (xyz, normal, box, area), mirror in parts:
        for sign in (1, -1) if mirror else (1,):
            scale = np.array([1, sign, 1])
            xyzs.append(xyz * scale)
            normals.append(normal * scale)
            bounds.extend(box * scale)
            masses.append(area)
    basis = canonical_basis(front, up)
    limits = np.asarray(bounds) @ basis.T
    low, high = limits.min(0), limits.max(0)
    length = high[0] - low[0]
    origin = np.array([*(0.5 * (high + low))[:2], low[2]])
    if grid_spec is not None:
        if ("frame_origin_m" in grid_spec) != ("frame_length_m" in grid_spec):
            raise ValueError("Specify frame_origin_m and frame_length_m together")
        if "frame_origin_m" in grid_spec:
            origin = np.asarray(grid_spec["frame_origin_m"], dtype=float) / unit
            length = float(grid_spec["frame_length_m"]) / unit
        if (
            origin.shape != (3,)
            or not np.isfinite(origin).all()
            or not np.isfinite(length)
        ):
            raise ValueError("Invalid reference frame")
    if length <= 0:
        raise ValueError("Surface assembly has zero body length")
    rng = np.random.default_rng(4202 + offset)
    # Select from components in proportion to physical area, including mirrored copies.
    mass = np.repeat(np.asarray(masses) / samples, samples)
    ids = mass.cumsum().searchsorted(
        (np.arange(samples) + rng.random(samples)) * (mass.sum() / samples)
    )
    xyz = (np.concatenate(xyzs)[ids] @ basis.T - origin) / length
    xyz[:, 2] += clearance / (length * unit)
    normal = np.concatenate(normals)[ids] @ basis.T
    extents = (high - low) / length
    # A body-centred encoding box in length units. It is not a simulated CFD domain.
    box = np.stack(
        (
            [-0.6, -extents[1] / 2 - 0.1, -0.1],
            [0.6, extents[1] / 2 + 0.1, extents[2] + clearance / (length * unit) + 0.1],
        )
    )
    if grid_spec and "frame_origin_m" in grid_spec:
        box = (np.stack((low, high)) - origin) / length + [
            0,
            0,
            clearance / (length * unit),
        ]
        box += np.array([[-0.1], [0.1]])
    return {
        "xyz": xyz.astype("f4"),
        "normals": normal.astype("f4"),
        "areas": np.full(samples, sum(masses) / length**2 / samples, dtype="f4"),
        "bounds": box.astype("f4"),
        "length_m": length * unit,
        "body_length_m": (high[0] - low[0]) * unit,
        "extents": extents,
        "frame_origin_m": origin * unit,
    }


def geometry_draws(job, offsets, grid_spec=None):
    _, parts, front, up, clearance, unit, samples, _ = job
    sampled = []
    for file, mirror in parts:
        sampler = shared_rim_draws if file.stem in RIM_FIXED else sample_part_draws
        sampled.append((sampler(file, samples, offsets), mirror))
    for i, offset in enumerate(offsets):
        yield assemble_surface(
            [(draws[i], mirror) for draws, mirror in sampled],
            front,
            up,
            clearance,
            unit,
            samples,
            offset,
            grid_spec,
        )


def add_native_grid(job, surface, grid_spec):
    """Voxel geometry and load quadrature use exactly the same physical transform."""
    _, parts, front, up, clearance, unit, _, _ = job
    basis = canonical_basis(front, up)
    options = dict(grid_spec)
    options.pop("frame_origin_m", None)
    options.pop("frame_length_m", None)
    bounds = options.pop("bounds", surface["bounds"])
    geometry = []
    for path, mirror in parts:
        tri = triangles(path)
        for sign in (1, -1) if mirror else (1,):
            points = (tri * np.array([1, sign, 1], dtype=tri.dtype)) @ basis.astype(
                tri.dtype
            ).T
            points *= unit
            points -= surface["frame_origin_m"].astype(points.dtype)
            points /= surface["length_m"]
            points[:, :, 2] += clearance / surface["length_m"]
            geometry.append(points)
    combined = np.concatenate(geometry)
    geometry.clear()
    surface.update(prepare_voxels(combined, bounds, **options))


def write_surface(path, surface):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        np.savez(stream, **surface)
    os.replace(tmp, path)


def prepare_geometry(job, grid_spec=None):
    key = job[0]
    path = job[-1] / (key + ".npz")
    if not path.exists():
        surface = next(geometry_draws(job, (0,), grid_spec))
        if grid_spec is not None:
            add_native_grid(job, surface, grid_spec)
        write_surface(path, surface)
    return key


def geometry_jobs(records, root, out, samples):
    paths = {}
    for source, rel in VEHICLE_MANIFESTS.items():
        p = root / "predict-vehicle-cd" / rel
        paths[source] = {
            r["case_id"]: dict(r["geometry"], path=p.parent / r["geometry"]["path"])
            for r in load_json(p)["cases"]
        }
    rim = root / "aerodynamic-expansion-20261109/raw/drivaerrim/Geometry"
    jobs = {}
    owners = {}
    for c in records:
        s, key = c["source"], c["geometry_hash"]
        if owners.setdefault(key, c["split"]) != c["split"]:
            raise ValueError(f"Geometry {key} crosses splits")
        if key in jobs:
            continue
        original = c["case_id"].split("__", 1)[1]
        front, up, clearance, unit = "-x", "+z", 0.0, 1.0
        if s in paths:
            g = paths[s][original]
            front, up, clearance, unit = (
                g["front_axis"],
                g["up_axis"],
                g.get("ground_clearance_m", 0.0),
                g["unit_scale_to_m"],
            )
            parts = [(g["path"], False)]
        elif s == "drivaerrim":
            gid = original.split("-")[-1]
            parts = [(rim / k / (k + ".stl"), k != "Car_Body") for k in RIM_FIXED]
            parts += [
                (rim / k / f"{k}_{gid}.stl", True) for k in ("Wheel_FL", "Wheel_RL")
            ]
        elif s in {"hilift", "cocoanet"}:
            parts = [(Path(c["source_evidence"]["source_mesh"]), s == "hilift")]
            unit = 0.0254 if s == "hilift" else 0.001
        else:
            raise ValueError(f"Unsupported mesh source {s}")
        jobs[key] = (key, parts, front, up, clearance, unit, samples, out)
    return jobs


def main():
    """@entry Resolve full geometry assemblies and prepare each unique mesh once."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument(
        "--source-root", type=Path, required=True, help="Legacy outputs directory"
    )
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=256)
    ap.add_argument(
        "--geometry-grid",
        type=Path,
        help="JSON voxel resolution and optional shared reference frame",
    )
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if min(args.samples, args.workers) <= 0:
        ap.error("samples and workers must be positive")
    root = args.source_root.resolve()
    data = load_json(args.manifest)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    jobs = geometry_jobs(data["cases"], root, out, args.samples)
    grid_spec = load_json(args.geometry_grid) if args.geometry_grid else None
    files = {p for job in jobs.values() for p, _ in job[1]}
    stamp = {
        "quadrature_version": 1,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "samples": args.samples,
        "unique_geometry": len(jobs),
        "source_files": len(files),
        "recipe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "files_stat_sha256": hashlib.sha256(
            repr(
                sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in files)
            ).encode()
        ).hexdigest(),
    }
    lock = out / "source.json"
    if grid_spec is not None:
        stamp["geometry_grid"] = grid_spec
        stamp["voxel_recipe_sha256"] = hashlib.sha256(
            Path(__file__).with_name("prepare_voxels.py").read_bytes()
        ).hexdigest()
    if lock.exists():
        stored = load_json(lock)
        # Early v1 caches recorded the exact source file hash only. Keep that provenance.
        stored.setdefault("quadrature_version", 1)
        if stored.get("geometry_grid") != grid_spec or any(
            stored.get(k) != v for k, v in stamp.items() if k != "recipe_sha256"
        ):
            raise ValueError(
                "Mesh inputs or quadrature version changed; use a fresh cache directory"
            )
    else:
        if any(out.glob("*.npz")):
            raise ValueError("Mesh cache is missing its source manifest")
        lock.write_text(json.dumps(stamp, indent=2))
    with ProcessPoolExecutor(args.workers) as pool:
        for count, _ in enumerate(
            pool.map(
                partial(prepare_geometry, grid_spec=grid_spec),
                jobs.values(),
                chunksize=4,
            ),
            1,
        ):
            if count % 100 == 0:
                print(f"{count}/{len(jobs)} meshes", flush=True)
    print(json.dumps(stamp), flush=True)


if __name__ == "__main__":
    main()

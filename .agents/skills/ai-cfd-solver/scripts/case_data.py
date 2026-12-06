"""NPZ data contract for nondimensional CFD observations on fixed geometry."""

from pathlib import Path

import numpy as np
import torch
from adaptive_geometry import GeometryGrid

CHANNELS = {"volume": 4, "wall": 4, "coefficients": 2}


def read_case(path):
    with np.load(path, allow_pickle=False) as archive:
        if np.asarray(archive["schema"]).item() != "ai-cfd-case-v1":
            raise ValueError("Unsupported case schema")
        case = {}
        grid = GeometryGrid.from_archive(archive)
        if grid is not None:
            case["voxel_grid"] = grid
        has_uniform = "initial_uniform" in archive
        if has_uniform and ("initial_xyz" in archive or "initial_values" in archive):
            raise ValueError("Supply either uniform or sampled initial conditions")
        initial = (
            ("initial_uniform",) if has_uniform else ("initial_xyz", "initial_values")
        )
        for name in (
            "bounds",
            "boundary_xyz",
            "normals",
            "tags",
            "areas",
            "load_mask",
            "conditions",
            "reference",
            *initial,
            "times",
            "controls",
            "volume_xyz",
            "wall_xyz",
        ):
            if name in ("volume_xyz", "wall_xyz") and name not in archive:
                case[name] = torch.empty((0, 3))
                continue
            raw = archive[name]
            if name == "tags":
                if raw.dtype.kind not in "iu":
                    raise ValueError("Boundary tags must be integers")
                dtype = torch.int64
            elif name == "load_mask":
                if not np.isin(raw, (0, 1)).all():
                    raise ValueError("load_mask must contain boolean flags")
                dtype = torch.bool
            else:
                dtype = torch.float32
            case[name] = torch.as_tensor(raw, dtype=dtype)
        if "patch_ids" in archive or "patch_names" in archive:
            if not {"patch_ids", "patch_names"} <= set(archive.files):
                raise ValueError("Supply both patch_ids and patch_names")
            names = archive["patch_names"]
            if names.ndim != 1 or names.dtype.kind != "U":
                raise ValueError("patch_names must be a vector of strings")
            case["patch_names"] = tuple(names.tolist())
        for name in ("patch_ids", "wall_patch_ids"):
            if name in archive:
                if archive[name].dtype.kind not in "iu":
                    raise ValueError(f"{name} must contain integer patch indices")
                case[name] = torch.as_tensor(archive[name], dtype=torch.long)
        if not all(
            torch.isfinite(v).all()
            for v in case.values()
            if isinstance(v, torch.Tensor)
        ):
            raise ValueError("Nonfinite case inputs")
        for name in (*CHANNELS, *("mean_" + k for k in CHANNELS)):
            if name in archive:
                labels = torch.as_tensor(archive[name], dtype=torch.float32)
                if torch.isinf(labels).any():
                    raise ValueError(f"Unexpected infinity in {name} labels")
                case[name] = labels
        if "time_invariant_cp_cl" in archive:
            flag = archive["time_invariant_cp_cl"]
            if flag.shape != () or flag.dtype != np.bool_:
                raise ValueError("time_invariant_cp_cl must be a scalar boolean")
            case["time_invariant_cp_cl"] = bool(flag)
        if "mean_window" in archive:
            window = archive["mean_window"]
            if window.shape != (2,) or window.dtype.kind not in "iu":
                raise ValueError("mean_window must contain two integer indices")
            case["mean_window"] = tuple(int(i) for i in window)
    validate(case)
    return case


def near_wake(case, xyz):
    """Select the slab from the body's trailing edge to two body lengths downstream."""
    surfaces = case["boundary_xyz"][case["load_mask"]]
    low, high = surfaces.amin(0), surfaces.amax(0)
    span = (high - low).clamp_min(0.15)
    return (
        (xyz[:, 0] >= high[0])
        & (xyz[:, 0] < high[0] + 2 * span[0])
        & ((xyz[:, 1:] > low[1:] - 0.5 * span[1:])
           & (xyz[:, 1:] < high[1:] + 0.5 * span[1:])).all(dim=1)
    )


def validate(c):
    n, v, w, t = (
        len(c[k]) for k in ("boundary_xyz", "volume_xyz", "wall_xyz", "times")
    )
    shapes = {
        "bounds": (2, 3),
        "boundary_xyz": (n, 3),
        "normals": (n, 3),
        "tags": (n,),
        "areas": (n,),
        "load_mask": (n,),
        "conditions": (5,),
        "reference": (7,),
        "times": (t,),
        "controls": (t - 1, 5),
        "volume_xyz": (v, 3),
        "wall_xyz": (w, 3),
        "volume": (t, v, 4),
        "wall": (t, w, 4),
        "coefficients": (t, 2),
    }
    if "initial_uniform" in c:
        shapes["initial_uniform"] = (4,)
    else:
        shapes["initial_xyz"] = (len(c["initial_xyz"]), 3)
        shapes["initial_values"] = (len(c["initial_xyz"]), 4)
        if not len(c["initial_xyz"]):
            raise ValueError("Missing initial observations")
    if "patch_ids" in c:
        names = c["patch_names"]
        shapes["patch_ids"] = (n,)
        if (
            c["patch_ids"].shape != (n,)
            or not all(names)
            or len(set(names)) != len(names)
            or set(c["patch_ids"].tolist()) != set(range(len(names)))
        ):
            raise ValueError("Expected nonempty uniquely named boundary patches")
    if "wall_patch_ids" in c:
        shapes["wall_patch_ids"] = (w,)
        if (
            "patch_ids" not in c
            or not (
                (0 <= c["wall_patch_ids"])
                & (c["wall_patch_ids"] < len(c["patch_names"]))
            ).all()
        ):
            raise ValueError("Invalid wall query patch indices")
    for name in CHANNELS:
        shapes["mean_" + name] = shapes[name][1:]
    if any("mean_" + name in c for name in CHANNELS) and "mean_window" not in c:
        raise ValueError("Explicit mean labels require mean_window")
    if "mean_window" in c:
        lo, hi = c["mean_window"]
        if not 0 <= lo <= hi < t:
            raise ValueError("mean_window outside snapshot times")
    for name, shape in shapes.items():
        if name in c and tuple(c[name].shape) != shape:
            raise ValueError(f"{name}: expected {shape}, got {tuple(c[name].shape)}")
    if c.get("time_invariant_cp_cl", False):
        if not torch.equal(c["controls"], c["controls"][:1].expand_as(c["controls"])):
            raise ValueError(
                "Static Cp/Cl readout requires fixed controls for this case contract"
            )
        for name, component in (("volume", 3), ("wall", 0), ("coefficients", 1)):
            if name in c:
                labels = c[name][..., component]
                high = labels.nan_to_num(nan=-torch.inf).amax(0)
                low = labels.nan_to_num(nan=torch.inf).amin(0)
                if ((high - low) > (1e-6 + 1e-5 * high.abs())).any():
                    raise ValueError(
                        "Declared Cp/Cl invariant contradicts observed labels"
                    )
    if not n or t < 1 or (c["times"].diff() <= 0).any():
        raise ValueError(
            "Need boundary and initial samples, and strictly increasing times"
        )
    bounds = c["bounds"]
    if (bounds[1] <= bounds[0]).any():
        raise ValueError("Domain bounds must have three positive spans")
    for name in ("boundary_xyz", "initial_xyz", "volume_xyz", "wall_xyz"):
        if name in c and ((c[name] < bounds[0]) | (c[name] > bounds[1])).any():
            raise ValueError(f"{name} lies outside declared bounds")
    if (c["areas"] <= 0).any() or not c["load_mask"].any():
        raise ValueError("Positive areas and a nonempty force surface are required")
    if not c["tags"].ge(0).logical_and(c["tags"].lt(6)).all():
        raise ValueError("Boundary tags must lie in [0, 5]")
    if not torch.allclose(c["normals"].norm(dim=1), torch.ones(n), atol=1e-4):
        raise ValueError("Boundary normals must be unit length")
    ref = c["reference"]
    axes = ref[1:].reshape(2, 3)
    if ref[0] <= 0 or not torch.allclose(axes @ axes.T, torch.eye(2), atol=1e-4):
        raise ValueError("Expected positive reference area and orthonormal force axes")


def create_channel(path, height=1.0, amplitude=0.45, re=24.0):
    """@entry Sample an exact transient parallel-plate solution on a finite box."""
    if min(height, re) <= 0 or not np.isfinite([height, amplitude, re]).all():
        raise ValueError("Expected finite parameters and positive height/Re")
    extent = np.array([2.0, 1.0, height])
    coordinates, normals, areas, tags, selected = [], [], [], [], []
    mid = (np.arange(6) + 0.5) / 6
    uv = np.array(np.meshgrid(mid, mid, indexing="ij")).reshape(2, -1).T
    for axis in range(3):
        free = [d for d in range(3) if d != axis]
        for side in range(2):
            xyz = np.zeros((len(uv), 3))
            xyz[:, axis] = extent[axis] * side
            xyz[:, free] = uv * extent[free]
            normal = np.zeros_like(xyz)
            normal[:, axis] = 1 - 2 * side
            coordinates.extend(xyz)
            normals.extend(normal)
            areas.extend(np.full(len(uv), extent[free].prod() / len(uv)))
            tags.extend([((5, 5), (5, 5), (0, 1))[axis][side]] * len(uv))
            selected.extend([axis == 2 and side == 0] * len(uv))
    xyz = np.array(coordinates)
    wall = xyz[np.array(tags) < 2]
    xs, ys, zs = np.meshgrid(
        (np.arange(9) + 0.5) / 9,
        (np.arange(4) + 0.5) / 4,
        (np.arange(8) + 0.5) / 8,
        indexing="ij",
    )
    volume = np.stack((xs, ys, zs), axis=-1).reshape(-1, 3) * extent
    times = np.array([0.0, 0.16, 0.4, 0.72, 1.1, 1.55])
    # U_ref=L_ref=rho=1. periodic velocity in x with imposed pressure drop, Cp=2p.
    gradient = 8 / (re * height**2)

    def pressure(points):
        return 2 * gradient * (extent[0] - points[:, 0])

    vol_fields, wall_fields, loads = [], [], []
    for t in times:
        a = amplitude * np.exp(-(np.pi**2) * t / (re * height**2))
        z = volume[:, 2] / height
        velocity = 4 * z * (1 - z) + a * np.sin(np.pi * z)
        zero = np.zeros_like(z)
        vol_fields.append(np.column_stack((velocity, zero, zero, pressure(volume))))
        # Both plates see downstream traction; outward solid normals have opposite signs.
        shear = 2 * (4 + a * np.pi) / (re * height)
        zero = np.zeros(len(wall))
        wall_fields.append(np.column_stack((pressure(wall), zero + shear, zero, zero)))
        loads.append([shear, -gradient * extent[0]])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_npz(
        path,
        schema="ai-cfd-case-v1",
        time_invariant_cp_cl=True,
        bounds=[np.zeros(3), extent],
        boundary_xyz=xyz,
        normals=normals,
        areas=areas,
        tags=tags,
        load_mask=selected,
        reference=[extent[0] * extent[1], 1, 0, 0, 0, 0, 1],
        conditions=[np.log(re), 0, 0, 0, 0],
        times=times,
        controls=np.tile([0.0, 0.0, 0.0, 0.0, gradient], (len(times) - 1, 1)),
        initial_xyz=volume,
        initial_values=vol_fields[0],
        volume_xyz=volume,
        wall_xyz=wall,
        volume=vol_fields,
        wall=wall_fields,
        coefficients=loads,
    )


def write_npz(path, validator=None, **arrays):
    """Atomic publication for readers and concurrent output writers."""
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temp = Path(file.name)
        try:
            np.savez_compressed(file, **arrays)
            file.close()
            if validator is not None:
                validator(temp)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

"""@entry Register a prepared field array or a native VTI series for workbench playback."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np


def write_result(
    folder,
    name,
    view,
    indices,
    variants,
    *,
    reference=None,
    detail="",
    surface=None,
    order=100,
):
    folder = Path(folder)
    indices = np.asarray(indices)
    dims = np.asarray(view["dims"])
    times = np.asarray(view["times_s"], dtype=float)
    if (
        dims.shape != (3,)
        or dims.min() < 1
        or len(times) < 1
        or not np.isfinite(times).all()
        or (np.diff(times) <= 0).any()
        or not len(indices)
        or np.any(indices < 0)
        or np.any(indices >= dims.prod())
        or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Invalid field coordinates or time axis")
    channels = 5 if view.get("phase_model") == "water-air" else 4
    shape = (len(times), len(indices), channels)
    names = set()
    for key, label, values in variants:
        if not re.fullmatch(r"[a-z][a-z0-9-]*", key) or key in names or not label:
            raise ValueError(f"Invalid or repeated result ID {key}")
        names.add(key)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(
                f"{key} must contain finite values with dimensions {shape}"
            )
    if not variants or (reference and reference not in names):
        raise ValueError("Expected a field and an available comparison reference")
    ref = next(
        (values for key, _, values in variants if key == reference), variants[0][2]
    )
    sample = ref[:: max(1, len(times) // 25), :: max(1, len(indices) // 4000)]
    speed = np.linalg.norm(sample[..., :3], axis=-1) * view["velocity_scale_m_s"]
    pressure = np.quantile(sample[..., 3], [0.01, 0.99]).tolist()
    view = dict(
        view,
        times_s=times.tolist(),
        display_ranges={
            "speed": [0.0, max(1e-6, float(np.quantile(speed, 0.99)))],
            **({"cp": pressure} if pressure[0] < pressure[1] else {}),
        },
    )
    folder.mkdir(parents=True, exist_ok=True)
    indices.astype("<u4").tofile(folder / "wet-indices.u32")
    for key, _, values in variants:
        np.asarray(values, dtype="<f4").tofile(folder / f"{key}.f32")
    if surface:
        shutil.copyfile(surface, folder / "surface.stl")
    descriptor = {
        "format": "ai-cfd-workbench-result-v1",
        "name": name,
        "detail": detail,
        "order": order,
        "view": view,
        "points": len(indices),
        "reference": reference,
        "surface": bool(surface),
        "variants": [{"id": key, "name": label} for key, label, _ in variants],
    }
    temp = folder / "result.tmp"
    temp.write_text(
        json.dumps(descriptor, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(folder / "result.json")


def pack_vti(args):
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[3] / "lightweight-cfd/scripts")
    )
    from check_field_export import read_field

    timeline, frames = [], []
    view = None
    for path in args.fields:
        if path.suffix.lower() != ".vti":
            raise ValueError("Select uniform VTI snapshots in physical time order")
        meta, fields = read_field(path)
        coords = {key: meta[key] for key in ("origin_m", "spacing_m")}
        coords["dims"] = meta["grid_cells"]
        mask = np.asarray(fields["solid_mask"]).ravel().astype(bool)
        wet = np.flatnonzero(~mask)
        if view is None:
            view, indices = coords, wet
        elif view != coords or not np.array_equal(indices, wet):
            raise ValueError("Snapshots must use the same volume grid and fluid mask")
        pressure = fields["pressure_pa"].ravel()[wet]
        frames.append(
            np.column_stack((fields["velocity_m_s"].reshape(-1, 3)[wet], pressure))
        )
        timeline.append(meta["time_s"])
    view.update(times_s=timeline, velocity_scale_m_s=1.0, pressure_label="Pa")
    write_result(
        args.output,
        args.name,
        view,
        indices,
        [("reference", "CFD 结果", np.stack(frames))],
        reference="reference",
        detail=args.detail,
        surface=args.surface,
    )


def pack_grid(args):
    view = json.loads(args.view.read_text())
    with np.load(args.archive, allow_pickle=False) as source:
        variants = [(key, name, source[array]) for key, name, array in args.series]
        if args.time_key:
            view["times_s"] = source[args.time_key]
        write_result(
            args.output,
            args.name,
            view,
            np.fromfile(args.indices, "<u4"),
            variants,
            detail=args.detail,
            reference=args.reference,
            surface=args.surface,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    vti = sub.add_parser("vti")
    vti.add_argument("fields", nargs="+", type=Path)
    grid = sub.add_parser("grid")
    grid.add_argument("view", type=Path)
    grid.add_argument("indices", type=Path)
    grid.add_argument("archive", type=Path)
    grid.add_argument(
        "--series",
        action="append",
        nargs=3,
        required=True,
        metavar=("ID", "LABEL", "ARRAY"),
    )
    grid.add_argument("--reference")
    grid.add_argument("--time-key")
    for command in (vti, grid):
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--name", required=True)
        command.add_argument("--detail", default="")
        command.add_argument(
            "--surface",
            type=Path,
            help="Binary STL in metres in the field coordinate system",
        )
    args = parser.parse_args()
    (pack_vti if args.command == "vti" else pack_grid)(args)


if __name__ == "__main__":
    main()

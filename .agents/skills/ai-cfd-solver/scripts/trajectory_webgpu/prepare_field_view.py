"""Prepare a Cartesian viewing grid and matching CFD samples for a trajectory."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyvista as pv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_data import read_case, write_npz


def prepare(archive, snapshots, output, *, length, speed, stride):
    """@entry Bind query coordinates to a downsampled mask and physical grid."""
    with np.load(archive, allow_pickle=False) as handle:
        case = dict(handle)
    if len(snapshots) != len(case["times"]):
        raise ValueError("Supply one CFD snapshot for each trajectory frame")
    if min(length, speed, stride) <= 0:
        raise ValueError("Reference scales and stride must be positive")
    values = []
    time_s = case["times"] * length / speed
    for index, source in enumerate(snapshots):
        field = pv.read(source)
        meta = json.loads(bytes(field.field_data["manifest_utf8"].ravel()))
        if (
            meta["format"] != "lightweight-cfd-field-v1"
            or meta["sampling"] != "instantaneous"
            or not np.isclose(meta["time_s"], time_s[index], rtol=1e-5, atol=1e-8)
        ):
            raise ValueError(
                f"Snapshot format or time differs from the trajectory: {source}"
            )
        shape = np.asarray(field.dimensions) - 1
        solid = np.asarray(field.cell_data["solid_mask"], bool)
        if index == 0:
            origin, spacing, dims, mask = (
                np.asarray(field.origin),
                np.asarray(field.spacing),
                shape,
                solid,
            )
            if (dims[:2] % stride).any():
                raise ValueError(
                    "Horizontal stride must divide both horizontal dimensions"
                )
            nx, ny, nz = dims
            nx_view, ny_view = nx // stride, ny // stride
            tiles = (nz, ny_view, stride, nx_view, stride)
            # Keep only blocks that are fluid throughout for interpolation and traces.
            wet = ~mask.reshape(tiles).any(axis=(2, 4)).ravel()
            if not wet.any():
                raise ValueError("No fluid points at the requested viewing resolution")
        elif (
            not np.array_equal(shape, dims)
            or not np.array_equal(solid, mask)
            or not np.allclose(field.origin, origin)
            or not np.allclose(field.spacing, spacing)
        ):
            raise ValueError(f"Snapshot grid or solid mask differs: {source}")
        velocity = np.asarray(field.cell_data["velocity_m_s"]) / speed
        cp = 2 * np.asarray(field.cell_data["kinematic_pressure_m2_s2"]) / speed**2
        channels = np.column_stack((velocity, cp))
        values.append(channels.reshape(*tiles, 4).mean(axis=(2, 4)).reshape(-1, 4)[wet])

    spacing_view = spacing * [stride, stride, 1]
    z, y, x = np.indices((nz, ny_view, nx_view))
    centers = np.stack((x, y, z), axis=-1).reshape(-1, 3) + 0.5
    case["volume_xyz"] = ((origin + centers[wet] * spacing_view) / length).astype(
        np.float32
    )
    case["volume"] = np.stack(values)
    case.pop("mean_volume", None)
    output.mkdir(parents=True, exist_ok=True)
    write_npz(output / "field-case.npz", validator=read_case, **case)
    np.flatnonzero(wet).astype("<u4").tofile(output / "wet-indices.u32")
    view = {
        "dims": [int(nx_view), int(ny_view), int(nz)],
        "origin_m": origin.tolist(),
        "spacing_m": spacing_view.tolist(),
        "times_s": time_s.tolist(),
        "velocity_scale_m_s": speed,
        "pressure_label": "Cp",
        "reference": "Mean of the native fluid cell centers in each horizontal block",
    }
    (output / "view.json").write_text(json.dumps(view, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("snapshots", type=Path, nargs="+")
    parser.add_argument("--length-m", type=float, required=True)
    parser.add_argument("--speed-m-s", type=float, required=True)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()
    prepare(
        args.archive,
        args.snapshots,
        args.output,
        length=args.length_m,
        speed=args.speed_m_s,
        stride=args.stride,
    )


if __name__ == "__main__":
    main()

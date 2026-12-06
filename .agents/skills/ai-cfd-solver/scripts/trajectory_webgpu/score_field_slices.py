"""Compare aligned CFD and AI fields on representative XY, XZ and YZ slices."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_bundle(path):
    manifest = json.loads((path / "manifest.json").read_text())
    view = json.loads((path / "view.json").read_text())
    nx, ny, nz = view["dims"]
    count = nx * ny * nz
    cells = np.fromfile(path / "wet-indices.u32", "<u4")
    if (
        len(cells) != manifest["points"]
        or len(np.unique(cells)) != len(cells)
        or np.any(cells >= count)
    ):
        raise ValueError("Invalid fluid-cell indices")

    def dense(name):
        values = np.fromfile(path / name, "<f4").reshape(
            manifest["frames"], len(cells), 4
        )
        packed = np.full((len(values), count, 4), np.nan, dtype=np.float32)
        packed[:, cells] = values
        return packed.reshape(len(values), nz, ny, nx, 4)

    return view, dense("reference.f32"), dense("truth.f32")


def sections(truth):
    nz, ny, nx = truth.shape[1:4]
    solid = np.argwhere(~np.isfinite(truth[0, ..., 3]))
    if len(solid):
        lo, hi = solid.min(axis=0), solid.max(axis=0)
        wake_x = min(nx - 1, hi[2] + max(1, hi[2] - lo[2]))
        middle_y = (hi[1] + lo[1]) // 2
        middle_z = (hi[0] + lo[0]) // 2
    else:
        wake_x, middle_y, middle_z = nx // 2, ny // 2, nz // 2
    return {"XY": (0, middle_z), "XZ": (1, middle_y), "YZ": (2, wake_x)}


def scores(view, field, truth, cuts):
    result = {}
    for name, (axis, index) in cuts.items():
        error = np.take(field - truth, index, axis=axis + 1)
        if not np.isfinite(error).any():
            raise ValueError(f"No wet cells in slice {name}")
        physical_axis = 2 - axis
        coordinate = (
            view["origin_m"][physical_axis]
            + (index + 0.5) * view["spacing_m"][physical_axis]
        )
        result[name] = {
            "coordinate_m": coordinate,
            "points_per_frame": int(np.isfinite(error[0, ..., 0]).sum()),
            "future_rmse": np.sqrt(np.nanmean(error[1:] ** 2, axis=(0, 1, 2))).tolist(),
            "frame_20_rmse": np.sqrt(np.nanmean(error[-1] ** 2, axis=(0, 1))).tolist(),
        }
    return result


def plot(path, view, baseline, tuned, truth, cuts):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row, index = cuts["XY"]
    origin = view["origin_m"]
    span = np.array(view["dims"]) * np.array(view["spacing_m"])
    extent = [origin[0], origin[0] + span[0], origin[1], origin[1] + span[1]]
    fields = [np.take(array[-1], index, axis=row) for array in (truth, baseline, tuned)]
    fig, axes = plt.subplots(
        2, 3, figsize=(11, 5.0), sharex=True, sharey=True, layout="constrained"
    )
    for r, (label, cmap) in enumerate(
        (("Speed (m/s)", "viridis"), ("Pressure coefficient", "coolwarm"))
    ):
        quantities = [
            np.linalg.norm(array[..., :3], axis=-1) * view["velocity_scale_m_s"]
            if r == 0
            else array[..., 3]
            for array in fields
        ]
        limits = [np.nanmin(quantities), np.nanmax(quantities)]
        palette = matplotlib.colormaps[cmap].with_extremes(bad="#80878b")
        for column, (axis, quantity) in enumerate(
            zip(axes[r], quantities, strict=True)
        ):
            image = axis.imshow(
                quantity,
                origin="lower",
                extent=extent,
                vmin=limits[0],
                vmax=limits[1],
                cmap=palette,
                interpolation="nearest",
            )
            axis.set_title(
                ("Lightweight CFD", "Original C", "Multigeometry C")[column]
                if r == 0
                else ""
            )
            if column == 0:
                axis.set_ylabel("y (m)")
            if r == 1:
                axis.set_xlabel("x (m)")
        fig.colorbar(image, ax=axes[r], fraction=0.035, label=label)
    fig.suptitle(f"XY slice at {view['times_s'][-1]:.2f} s")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    """@entry Measure and optionally render synchronized slices."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("tuned", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    view, baseline, truth = read_bundle(args.baseline)
    other_view, tuned, other_truth = read_bundle(args.tuned)
    if view != other_view or not np.array_equal(truth, other_truth, equal_nan=True):
        raise ValueError(
            "Only compare predictions against identical CFD coordinates and values"
        )
    cuts = sections(truth)
    report = {
        "channels": ["u/U", "v/U", "w/U", "Cp"],
        "baseline": scores(view, baseline, truth, cuts),
        "tuned": scores(view, tuned, truth, cuts),
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.plot:
        plot(args.plot, view, baseline, tuned, truth, cuts)


if __name__ == "__main__":
    main()

"""Compare a trajectory's center-span wake with matched native VTI fields."""

import argparse
import json
from pathlib import Path

import numpy as np
from score_live_rollout import read_vti

BACKFLOW = -0.02


def load_frames(bundle, live):
    manifest = json.loads((bundle / "manifest.json").read_text())
    view = json.loads((bundle / "view.json").read_text())
    if manifest["channels"] != ["u/U", "v/U", "w/U", "Cp"]:
        raise ValueError("Unexpected model channels")
    cells = np.fromfile(bundle / "wet-indices.u32", "<u4")
    points = manifest["points"]
    shape = tuple(reversed(view["dims"]))
    if len(cells) != points or np.any(cells >= np.prod(shape)):
        raise ValueError("Wet indices do not match the export")
    if live:
        capture, case_id = live
        capture = Path(capture)
        inference = json.loads((capture / "inference.json").read_text())
        case = next(row for row in inference["cases"] if row["id"] == case_id)
        if case["manifest"] != manifest:
            raise ValueError("Load the exact bundle used by the browser capture")
        frames = [
            (
                row["time_s"],
                np.fromfile(
                    capture / case_id / f"{row['step']:04d}.f32", "<f4"
                ).reshape(points, 4),
            )
            for row in case["frames"]
        ]
        archived = None
    else:
        size = (manifest["frames"], points, 4)
        predicted = np.fromfile(bundle / "reference.f32", "<f4").reshape(size)
        archived = np.fromfile(bundle / "truth.f32", "<f4").reshape(size)
        frames = list(zip(view["times_s"], predicted, strict=True))
    if not frames or not all(np.isfinite(values).all() for _, values in frames):
        raise ValueError("No finite model trajectory to score")
    return view, cells, frames, archived, manifest


class Reference:
    """Align instantaneous native cell centers and the exported query grid."""

    def __init__(self, folders, view, cells):
        self.paths = {}
        for folder in folders:
            for path in folder.glob("*.vti"):
                if path.stem.isdecimal():
                    self.paths.setdefault(int(path.stem), []).append(path)
        if not self.paths:
            raise ValueError("Supply numbered native snapshot VTI files")
        field, meta = read_vti(self.paths[min(self.paths)][0])
        self.reference_scale = view["velocity_scale_m_s"]
        self.case = meta["run"]["case"]
        self.dt = self.case["time_step_s"]
        self.cells = cells
        self.spacing = np.asarray(field.spacing)
        self.origin = np.asarray(field.origin)
        self.shape = tuple(size - 1 for size in reversed(field.dimensions))
        self.wet = ~np.asarray(field.cell_data["solid_mask"], bool).reshape(self.shape)
        np.testing.assert_allclose(self.origin, view["origin_m"])
        nz, ny, nx = self.shape
        qx, qy, qz = view["dims"]
        stride = nx // qx
        if (nx, ny, nz) != (qx * stride, qy * stride, qz) or stride < 1:
            raise ValueError("Expected uniform XY coarsening of the native grid")
        self.tiles = (nz, qy, stride, qx, stride)
        self.grid_shape = (qz, qy, qx)
        self.grid_spacing = self.spacing * [stride, stride, 1]
        np.testing.assert_allclose(self.grid_spacing, view["spacing_m"])
        np.testing.assert_array_equal(
            cells, np.flatnonzero(self.wet.reshape(self.tiles).all(axis=(2, 4)))
        )
        self.sources = set()

    def at(self, time):
        step = round(time / self.dt)
        if step not in self.paths:
            raise ValueError(f"No native VTI source for frame at {time:.6f} s")
        reference = None
        run = None
        for source in self.paths[step]:
            field, meta = read_vti(source)
            if (
                meta["format"] != "lightweight-cfd-field-v1"
                or meta["sampling"] != "instantaneous"
                or meta["run"]["case"] != self.case
                or meta["step"] != step
                or not np.isclose(meta["time_s"], time, atol=1e-7, rtol=0)
                or tuple(size - 1 for size in reversed(field.dimensions)) != self.shape
                or (run is not None and meta["run"] != run)
            ):
                raise ValueError(f"Invalid or unsynchronized native snapshot: {source}")
            np.testing.assert_allclose(field.origin, self.origin)
            np.testing.assert_allclose(field.spacing, self.spacing)
            np.testing.assert_array_equal(
                ~np.asarray(field.cell_data["solid_mask"], bool).reshape(self.shape),
                self.wet,
            )
            speed = self.reference_scale
            velocity = np.asarray(field.cell_data["velocity_m_s"]) / speed
            cp = 2 * np.asarray(field.cell_data["kinematic_pressure_m2_s2"]) / speed**2
            channels = np.column_stack((velocity, cp))
            if reference is not None:
                np.testing.assert_array_equal(channels, reference)
            reference = channels
            run = meta["run"]
            self.sources.add((meta["device"], meta["solver_revision"]))
        averages = reference.reshape(*self.tiles, 4).mean(axis=(2, 4)).reshape(-1, 4)
        native = reference.reshape(*self.shape, 4)
        native[~self.wet] = np.nan
        return meta["accepted_inlet_m_s"] / speed, native, averages[self.cells]

    def dense(self, values):
        field = np.full((np.prod(self.grid_shape), 4), np.nan, dtype=values.dtype)
        field[self.cells] = values
        return field.reshape(*self.grid_shape, 4)


def wake_regions(shape, origin, spacing, bounds):
    nx, ny, nz = reversed(shape)
    x, y, z = [
        start + (np.arange(size) + 0.5) * cell
        for size, start, cell in zip((nx, ny, nz), origin, spacing, strict=True)
    ]
    low, high = bounds
    d = high[0] - low[0]
    center_y, center_z = bounds.mean(axis=0)[1:]
    # Choose the upper center cell when the body center lies at a grid face.
    grid_index = (center_z - origin[2]) / spacing[2]
    cut = int(np.clip(np.floor(grid_index + 1e-6), 0, nz - 1))
    xd, yd = (x[None, :] - high[0]) / d, (y[:, None] - center_y) / d
    half_width = np.abs(yd) <= 1
    regions = {
        "near": (xd >= 0) & (xd < 1) & half_width,
        "mid": (xd >= 1) & (xd < 3) & half_width,
    }
    return cut, z[cut], regions


def vorticity(field, spacing, diameter):
    """Centered d(v/U)/dx - d(u/U)/dy, scaled by D and masked at walls."""
    curl = np.full(field.shape[:2], np.nan)
    dx, dy = spacing[:2]
    curl[1:-1, 1:-1] = (
        (field[1:-1, 2:, 1] - field[1:-1, :-2, 1]) / (2 * dx)
        - (field[2:, 1:-1, 0] - field[:-2, 1:-1, 0]) / (2 * dy)
    ) * diameter
    curl[~np.isfinite(field[..., 0])] = np.nan
    return curl


def wake_statistics(field, curl, region, inlet):
    mask = region & np.isfinite(field[..., 0])
    u, v = field[mask, :2].T
    omega = curl[mask & np.isfinite(curl)]
    return {
        "wet_cells": len(u),
        "min_u_over_u_ref": float(u.min()),
        "mean_deficit_over_u_ref": float(inlet - u.mean()),
        "backflow_fraction": float(np.mean(u < BACKFLOW)),
        "min_v_over_u_ref": float(v.min()),
        "max_v_over_u_ref": float(v.max()),
        "vorticity_rms_omega_z_d_over_u_ref": float(np.sqrt(np.mean(omega**2))),
    }


def vector_rmse(error):
    return float(np.sqrt(np.mean(np.sum(error[..., :3] ** 2, axis=-1))))


def wake_error(predicted, truth, pred_curl, truth_curl, region):
    valid = region & np.isfinite(truth[..., 0])
    predicted_backflow = predicted[..., 0][valid] < BACKFLOW
    true_backflow = truth[..., 0][valid] < BACKFLOW
    overlap = (predicted_backflow & true_backflow).sum()
    union = (predicted_backflow | true_backflow).sum()
    curl_delta = (pred_curl - truth_curl)[valid]
    vortices = valid & (np.abs(truth_curl) >= 0.5) & np.isfinite(pred_curl)
    return {
        "vector_rmse_over_u_ref": vector_rmse((predicted - truth)[valid]),
        "backflow_iou": float(overlap / union) if union else None,
        "vorticity_rmse_omega_z_d_over_u_ref": float(
            np.sqrt(np.nanmean(curl_delta**2))
        ),
        "vorticity_sign_agreement_abs_truth_at_least_0_5": (
            float(
                np.mean(np.sign(pred_curl[vortices]) == np.sign(truth_curl[vortices]))
            )
            if vortices.any()
            else None
        ),
    }


def plot(path, chosen, reference, bounds, z):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import CenteredNorm

    low, high = bounds
    d = high[0] - low[0]
    center_y = (low[1] + high[1]) / 2
    x0, y0, _ = reference.origin
    nx, ny, _ = reversed(reference.grid_shape)
    dx, dy, _ = reference.grid_spacing
    extent = [x0, x0 + nx * dx, y0, y0 + ny * dy]
    fig, axes = plt.subplots(
        len(chosen),
        4,
        figsize=(13, 3 * len(chosen)),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    quantities = (
        ("CFD", "AI", r"$u / U_\mathrm{ref}$", 1.5),
        ("CFD", "AI", r"$\omega_z D / U_\mathrm{ref}$", 4),
    )
    palette = plt.colormaps["RdBu_r"].with_extremes(bad="#424952")
    for i, (time, fields) in enumerate(chosen):
        for pair, (left, right, quantity, limit) in enumerate(quantities):
            first = 2 * pair
            for axis, label, data in zip(
                axes[i, first : first + 2],
                (left, right),
                fields[first : first + 2],
                strict=True,
            ):
                image = axis.imshow(
                    data,
                    origin="lower",
                    extent=extent,
                    cmap=palette,
                    norm=CenteredNorm(halfrange=limit),
                    interpolation="nearest",
                )
                axis.set_xlim(low[0] - 0.35 * d, high[0] + 3.15 * d)
                axis.set_ylim(center_y - 1.3 * d, center_y + 1.3 * d)
                axis.set_title(f"{label}  |  {quantity}")
            fig.colorbar(
                image, ax=axes[i, first : first + 2], shrink=0.78, extend="both"
            )
        axes[i, 0].set_ylabel(f"{time:.2f} s\ny (m)")
    for axis in axes[-1, :]:
        axis.set_xlabel("x (m)")
    fig.suptitle(f"Center-span wake at z = {z:.3f} m  |  Same grid and fixed scales")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    """@entry Score all available paired frames and optionally plot selected times."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="Trajectory export and query grid")
    parser.add_argument(
        "snapshots", type=Path, nargs="+", help="Native VTI directories"
    )
    parser.add_argument("--live", nargs=2, metavar=("CAPTURE", "CASE_ID"))
    parser.add_argument("--freeze-at", type=float)
    parser.add_argument("--plot-times", type=float, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    view, cells, frames, archived, manifest = load_frames(args.bundle, args.live)
    ref = Reference(args.snapshots, view, cells)
    bounds = np.asarray(ref.case["source_mesh"]["bounds_m"])
    diameter = bounds[1, 0] - bounds[0, 0]
    cut, z, regions = wake_regions(ref.grid_shape, ref.origin, ref.grid_spacing, bounds)
    native_cut, native_z, native_regions = wake_regions(
        ref.shape, ref.origin, ref.spacing, bounds
    )
    times = np.array([time for time, _ in frames])
    chosen = []
    for requested in args.plot_times:
        match = np.flatnonzero(np.isclose(times, requested, atol=1e-7, rtol=0))
        if len(match) != 1:
            raise ValueError(f"Expected one captured frame at {requested} s")
        chosen.append(int(match[0]))
    frozen_time, frozen = None, None
    if args.freeze_at is not None:
        match = np.flatnonzero(np.isclose(times, args.freeze_at, atol=1e-7, rtol=0))
        if len(match) != 1:
            raise ValueError(f"Expected one captured frame at {args.freeze_at} s")
        frozen_time, frozen = frames[match[0]]
    rows, panels = [], {}
    for i, (time, values) in enumerate(frames):
        inlet, native, matched = ref.at(time)
        if archived is not None:
            np.testing.assert_allclose(matched, archived[i], atol=1e-6, rtol=1e-6)
        truth, predicted = ref.dense(matched)[cut], ref.dense(values)[cut]
        native = native[native_cut]
        pred_curl = vorticity(predicted, ref.grid_spacing, diameter)
        truth_curl = vorticity(truth, ref.grid_spacing, diameter)
        native_curl = vorticity(native, ref.spacing, diameter)
        wake = {
            name: {
                "native": wake_statistics(
                    native, native_curl, native_regions[name], inlet
                ),
                "matched_cfd": wake_statistics(truth, truth_curl, region, inlet),
                "ai": wake_statistics(predicted, pred_curl, region, inlet),
                "error": wake_error(predicted, truth, pred_curl, truth_curl, region),
            }
            for name, region in regions.items()
        }
        rows.append(
            {
                "time_s": time,
                "accepted_inlet_over_u_ref": inlet,
                "full_grid_velocity_vector_rmse_m_s": (
                    vector_rmse(values - matched) * ref.reference_scale
                ),
                "full_grid_frozen_velocity_vector_rmse_m_s": (
                    vector_rmse(frozen - matched) * ref.reference_scale
                    if frozen is not None and time >= frozen_time
                    else None
                ),
                "full_grid_cp_rmse": float(
                    np.sqrt(np.mean((values[:, 3] - matched[:, 3]) ** 2))
                ),
                "wake": wake,
            }
        )
        if i in chosen:
            panels[i] = (
                time,
                (truth[..., 0], predicted[..., 0], truth_curl, pred_curl),
            )
    report = {
        "checkpoint_sha256": manifest["checkpoint_sha256"],
        "case_sha256": manifest["case_sha256"],
        "reference_sources_device_revision": sorted(ref.sources),
        "reference_speed_m_s": ref.reference_scale,
        "body_diameter_or_streamwise_extent_m": diameter,
        "reference_native_grid_xyz": list(reversed(ref.shape)),
        "reference_native_spacing_m": ref.spacing.tolist(),
        "view_grid_xyz": view["dims"],
        "view_spacing_m": view["spacing_m"],
        "wall": ref.case["wall"],
        "nominal_reynolds_based_on_extent": (
            ref.case["inlet_speed_m_s"]
            * diameter
            / ref.case["kinematic_viscosity_m2_s"]
        ),
        "native_xy_z_m": native_z,
        "view_xy_z_m": z,
        "wake_reference": "body's rear x and lateral midpoint from native STL bounds",
        "wake_x_downstream_from_rear_over_d": {"near": [0, 1], "mid": [1, 3]},
        "wake_y_from_body_center_over_d": [-1, 1],
        "backflow_u_over_u_ref_less_than": BACKFLOW,
        "frozen_prediction_time_s": args.freeze_at,
        "frames": rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "wake.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    if chosen:
        plot(args.output / "wake.png", [panels[i] for i in chosen], ref, bounds, z)


if __name__ == "__main__":
    main()

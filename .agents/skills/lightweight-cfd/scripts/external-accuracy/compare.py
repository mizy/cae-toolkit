"""@entry Register native MAC time means against independent block FEM and Ahmed LDV measurements."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator


def read_run(folder):
    run = json.loads((folder / "run.json").read_text())
    nx, ny, nz = run["case"]["grid_cells"]
    frames = [
        np.fromfile(folder / f"window-{w}.f32", dtype="<f4")
        .reshape(nz, ny, nx, 4)
        .astype(float)
        for w in range(2)
    ]
    if not all(np.isfinite(a).all() for a in frames):
        raise ValueError(f"nonfinite MAC time mean: {folder}")
    return run, frames


def section(f, x, h):
    right = round(x / h)
    return 0.5 * (f[:, :, right - 1] + f[:, :, right])


def block_outputs(
    f,
    wet,
    h,
    inlet,
    quadratic_wall=False,
    *,
    block_y=(0.16, 0.26),
    clearance=0.01,
    scheme="linear",
):
    """QOIs at registered sections of the block. quadratic_wall replays span-wall.patch."""
    a, c = (section(f, x, h) for x in (0.1, 0.86))
    # Invert FaceGrid::cell_values from the known uniform inlet, including blocked faces.
    # Linear reconstruction commutes with the time mean. Check roundoff against mass and mask.
    nz, ny, nx = wet.shape
    uface = np.full((nz, ny, nx + 1), inlet)
    for i in range(nx):
        uface[:, :, i + 1] = 2 * f[:, :, i, 0] - uface[:, :, i]
    np.testing.assert_allclose(uface.mean(axis=(0, 1)), inlet, rtol=1e-5)
    blocked = ~(wet[:, :, 1:] & wet[:, :, :-1])
    np.testing.assert_allclose(uface[:, :, 1:-1][blocked], 0.0, atol=1e-7)
    split = uface[:, :, round(0.48 / h)]
    solid = ~wet
    pdrag = 0.0
    shear = 0.0
    for sign in (1, -1):
        face = wet & np.roll(solid, -sign, axis=2)
        pdrag += sign * h**2 * f[face, 3].sum()
        for dim in (0, 1):
            face = wet & np.roll(solid, -sign, axis=dim)
            shear += 2 * 0.002 * h * f[face, 0].sum()
    z, y = (np.indices(wet.shape[:2]) + 0.5) * h
    in_span_gap = (z < clearance) | (z > 0.08 - clearance)
    gap = in_span_gap & (y > block_y[0]) & (y < block_y[1])
    bottom = ~in_span_gap & (y < block_y[0])
    if scheme == "quadratic":
        # Integrate the viscous loss on open x-face duals against adjacent solid pairs.
        # A partial panel contributes half of the first-order wall gradient (already in shear).
        u = uface[:, :, 1:-1]
        pair = solid[:, :, 1:] & solid[:, :, :-1]
        for axis in (0, 1):
            for side in (-1, 1):
                idx = np.arange(wet.shape[axis])
                # Span is periodic; at the y slip boundary extend the next value evenly.
                mode = "wrap" if axis == 0 else "clip"
                adjacent = np.take(pair, idx + side, axis=axis, mode=mode)
                free = ~np.take(blocked, idx - side, axis=axis, mode=mode)
                active = ~blocked & adjacent & free
                other = np.take(u, idx - side, axis=axis, mode=mode)
                shear += 0.002 * h * (1.5 * u - 0.5 * other)[active].sum()
    diagnostics = {}
    if quadratic_wall:
        # Equal/opposite x-momentum added by span-wall.patch to each eligible dual face.
        u = uface[:, :, 1:-1]
        solid_pair = solid[:, :, 1:] & solid[:, :, :-1]
        extra_shear = 0.0
        for side in (-1, 1):
            active = (
                ~blocked
                & np.roll(solid_pair, -side, axis=0)
                & ~np.roll(blocked, side, axis=0)
            )
            extra_shear += 0.002 * h * (u - np.roll(u, side, axis=0) / 3)[active].sum()
        diagnostics["wall_flux_adjusted_drag_n"] = float(pdrag + shear + extra_shear)
    return {
        **diagnostics,
        "dp_pa": float(np.mean(a[..., 3] - c[..., 3])),
        "share": float(split[:, : ny // 2].sum() / split.sum()),
        "lower_passage_m3_s": float(uface[:, :, round(0.39 / h)][bottom].sum() * h**2),
        "gap_flow_m3_s": float(uface[:, :, round(0.39 / h)][gap].sum() * h**2),
        "pressure_drag_n": float(pdrag),
        "viscous_drag_n": float(shear),
        "control_volume_drag_n": float(
            h**2 * np.sum(a[..., 3] - c[..., 3] + a[..., 0] ** 2 - c[..., 0] ** 2)
        ),
    }


def errors(a, b, mask, pscale):
    diff = (a - b)[mask]
    return {
        "sites": int(mask.sum()),
        "u_rms_pct_inlet": (
            100 * np.sqrt(np.mean(diff[:, :3] ** 2, axis=0)) / 0.02
        ).tolist(),
        "vector_rms_pct_inlet": float(
            100 * np.sqrt(np.mean(np.sum(diff[:, :3] ** 2, axis=1))) / 0.02
        ),
        "p_rms_pct_dp": float(100 * np.sqrt(np.mean(diff[:, 3] ** 2)) / pscale),
    }


def block(root):
    levels = sorted(root.glob("fem-*/results.json"))
    refs = [json.loads(p.read_text()) for p in levels]
    ref = refs[-1]
    summary = {"fem_levels": refs, "mac": {}}
    grids = [(f"block-{mm}mm", mm, "mac") for mm in (10, 5)]
    for mm in (10, 5):
        if (root / f"block-wall-{mm}mm" / "run.json").exists():
            grids.append((f"block-wall-{mm}mm", mm, "span_wall_candidate"))
    for folder, mm, variant in grids:
        h = mm / 1000
        run, frames = read_run(root / folder)
        fem = np.load(levels[-1].parent / f"centers-{mm}mm.npy")
        prev = np.load(levels[-2].parent / f"centers-{mm}mm.npy")
        wet = np.isfinite(fem[..., 0])
        mask = np.zeros(wet.size, bool)
        for start, length in run["case"]["geometry"]["solid_runs"]:
            mask[start : start + length] = True
        np.testing.assert_array_equal(mask.reshape(wet.shape), ~wet)
        metrics = []
        for i, f in enumerate(frames):
            m = block_outputs(
                f,
                wet,
                h,
                run["case"]["inlet_speed_m_s"],
                variant == "span_wall_candidate",
            )
            m.update(run["windows"][i])
            np.testing.assert_allclose(
                m["pressure_drag_n"] + m["viscous_drag_n"], m["mean_drag_n"], rtol=5e-6
            )
            metrics.append(m)
        # Common pressure datum at the downstream section; record QOIs before the shift.
        for f in (*frames, fem, prev):
            f[..., 3] -= section(f, 0.86, h)[..., 3].mean()
        z, y, x = (np.indices(wet.shape) + 0.5) * h
        d = np.sqrt(
            sum(
                np.maximum(np.maximum(lo - a, a - hi), 0) ** 2
                for a, lo, hi in [(x, 0.32, 0.46), (y, 0.16, 0.26), (z, 0.01, 0.07)]
            )
        )
        regions = {
            "fluid": wet,
            "near_wall_20mm": wet & (d < 0.02),
            "gap": wet & (x > 0.32) & (x < 0.46) & (y > 0.16) & (y < 0.26),
            "wake": wet & (x > 0.46) & (x < 0.70) & (y > 0.12) & (y < 0.30),
        }
        f = frames[-1]
        summary.setdefault(variant, {})[str(mm)] = {
            "revision": run["solver_revision"],
            "windows": metrics,
            "field": {k: errors(f, fem, m, ref["dp_pa"]) for k, m in regions.items()},
            "fem_last_refinement_field": errors(fem, prev, wet, ref["dp_pa"]),
            "mac_window_field_drift": errors(f, frames[0], wet, ref["dp_pa"]),
        }
        if mm == 5 and variant == "mac":
            fig, axes = plt.subplots(2, 3, figsize=(12, 4.8), constrained_layout=True)
            k = int(0.04 / h) - 1
            for row, channel, unit, scale in [
                (0, 0, "Axial speed (mm/s)", 1000),
                (1, 3, "Gauge pressure (mPa)", 1000),
            ]:
                fields = [
                    np.where(wet[k], v[k, :, :, channel] * scale, np.nan)
                    for v in (fem, f)
                ]
                limits = (
                    min(np.nanmin(v) for v in fields),
                    max(np.nanmax(v) for v in fields),
                )
                residual = fields[1] - fields[0]
                lim = np.nanmax(np.abs(residual))
                for col, a in enumerate([*fields, residual]):
                    ax = axes[row, col]
                    im = ax.imshow(
                        a,
                        origin="lower",
                        extent=(0, 0.96, 0, 0.4),
                        cmap="RdBu_r" if col == 2 else "viridis",
                        vmin=-lim if col == 2 else limits[0],
                        vmax=lim if col == 2 else limits[1],
                    )
                    ax.set_facecolor("#777777")
                    ax.set_xlabel("x (m)")
                    if col == 0:
                        ax.set_ylabel("y (m)")
                    ax.set_title(["Body-fitted FEM", "5 mm MAC", "MAC minus FEM"][col])
                    fig.colorbar(
                        im,
                        ax=ax,
                        orientation="horizontal",
                        shrink=0.85,
                        pad=0.04,
                        label=unit,
                    )
            fig.suptitle(f"Finite-span block | z = {(k + 0.5) * h * 1000:g} mm")
            fig.savefig(root / "block-fields.png", dpi=160)
            plt.close(fig)
    return summary


def trap_weights(axis):
    gaps = np.diff(axis)
    return 0.5 * np.r_[gaps[0], gaps[:-1] + gaps[1:], gaps[-1]]


def weighted_rms(error, norm):
    return np.sqrt(np.sum(norm[..., None] * error**2, axis=(0, 1))).tolist()


def wake_metrics(v, weights):
    # Integrals over the measured rectangle. Reverse fraction uses signs at survey nodes.
    w = weights / weights.sum()
    return {
        "mean_deficit_m_s": float(np.sum(w * (40 - v[..., 0]))),
        "reverse_area_pct": float(100 * np.sum(w * (v[..., 0] < 0))),
        "min_u_m_s": float(v[..., 0].min()),
    }


def ahmed(root, measurements):
    run, halves = read_run(root / "ahmed")
    axes = [(np.array(e[1:]) + e[:-1]) / 2 for e in run["case"]["cell_edges_m"]]
    interps = [RegularGridInterpolator(axes[::-1], f[..., :3]) for f in halves]
    summary = {
        "revision": run["solver_revision"],
        "windows": run["windows"],
        "planes": {},
    }
    fig, panels = plt.subplots(
        3, 3, figsize=(12.6, 8), constrained_layout=True, sharex=True, sharey=True
    )
    for row, station in enumerate([80, 200, 500]):
        path = measurements / f"ahmed-25-xp{station:03}-yz.dat"
        raw = np.loadtxt(path)
        np.testing.assert_array_equal(raw[:, 0], station)
        assert np.isfinite(raw[:, :6]).all()
        lat, height = np.unique(raw[:, 1]), np.unique(raw[:, 2])
        order = np.lexsort((raw[:, 1], raw[:, 2]))
        obs = raw[order, 3:6].reshape(len(height), len(lat), 3)
        y, z = np.meshgrid(lat, height)
        np.testing.assert_array_equal(raw[order, 1:3], np.c_[y.ravel(), z.ravel()])
        pts = np.stack(
            (0.935 + y / 1000, z / 1000, np.full(y.shape, 3.132 + station / 1000)),
            axis=-1,
        )
        # Experiment (x,lateral,up) -> solver (+x,+z,+y); restore measurement component order.
        pred_halves = [interp(pts)[..., [0, 2, 1]] for interp in interps]
        pred = 0.5 * (pred_halves[0] + pred_halves[1])
        weights = np.outer(trap_weights(height), trap_weights(lat))
        norm = weights / weights.sum()

        sym = np.flatnonzero(lat == 0).item()
        ilow = np.flatnonzero(height == 78).item()
        summary["planes"][str(station)] = {
            "points": len(raw),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "area_m2": float(weights.sum() * 1e-6),
            "area_weighted_rms_UVW_m_s": weighted_rms(pred - obs, norm),
            "half_window_rms_U_m_s": [
                weighted_rms(a - obs, norm)[0] for a in pred_halves
            ],
            # Each band's contribution uses the full plane area in the denominator.
            # The three values sum to the squared area-weighted U error.
            "u_mse_contribution_m2_s2": {
                label: float(np.sum((norm * (pred[..., 0] - obs[..., 0]) ** 2)[rows]))
                for label, rows in (
                    ("below_100mm", height < 100),
                    ("100_to_250mm", (height >= 100) & (height < 250)),
                    ("250mm_and_above", height >= 250),
                )
            },
            "sample_rms_UVW_m_s": np.sqrt(
                np.mean((pred - obs) ** 2, axis=(0, 1))
            ).tolist(),
            "centerline_u_rms_m_s": float(
                np.sqrt(np.mean((pred[:, sym, 0] - obs[:, sym, 0]) ** 2))
            ),
            "centerline_78mm_U_m_s": {
                "mac": float(pred[ilow, sym, 0]),
                "experiment": float(obs[ilow, sym, 0]),
            },
            "window_drift_rms_UVW_m_s": weighted_rms(
                pred_halves[0] - pred_halves[1], norm
            ),
            "experiment": wake_metrics(obs, weights),
            "mac": wake_metrics(pred, weights),
            "mac_halves": [wake_metrics(a, weights) for a in pred_halves],
        }
        for col, a in enumerate(
            (obs[..., 0], pred[..., 0], pred[..., 0] - obs[..., 0])
        ):
            ax = panels[row, col]
            m = ax.pcolormesh(
                y,
                z,
                a,
                shading="gouraud",
                cmap="RdBu_r" if col == 2 else "viridis",
                vmin=-36 if col == 2 else -15,
                vmax=36 if col == 2 else 45,
            )
            if col < 2 and a.min() < 0 < a.max():
                ax.contour(y, z, a, levels=[0], linewidths=1.3, colors="white")
            if row == 0:
                ax.set_title(
                    ["Wind tunnel", "MAC time mean", "MAC minus measurement"][col]
                )
            if col == 0:
                ax.set_ylabel(f"x = +{station} mm\nHeight (mm)")
            if row == 2:
                ax.set_xlabel("Lateral position (mm)")
            ax.set_aspect("equal")
            if row == 2:
                fig.colorbar(
                    m,
                    ax=panels[:, col],
                    location="bottom",
                    shrink=0.8,
                    label="Axial velocity (m/s)" if col < 2 else "Difference (m/s)",
                )
    path = measurements / "ahmed-25-y000-whole.dat"
    raw = np.loadtxt(path)
    summary["centerplane_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    summary["selected_centerplane_profiles"] = {}
    solid = np.zeros(halves[0].shape[:3], dtype=bool)
    for start, length in run["case"]["geometry"]["solid_runs"]:
        solid.ravel()[start : start + length] = True
    solid_fraction = RegularGridInterpolator(axes[::-1], solid.astype(float))
    for station in [-1442, -1062, -962, -862, -562, -262, -162, -112, -62, -12, 38, 188, 538]:
        profile = raw[raw[:, 0] == station]
        assert np.all(profile[:, 1] == 0)
        pts = np.column_stack(
            (
                0.935 + profile[:, 1] / 1000,
                profile[:, 2] / 1000,
                3.132 + profile[:, 0] / 1000,
            )
        )
        half_u = np.stack([interp(pts)[:, 0] for interp in interps])
        axial = half_u.mean(axis=0)
        lowest = np.argmin(profile[:, 2])
        metrics = {
            "sites": len(axial),
            "sites_with_solid_in_stencil": int(np.count_nonzero(solid_fraction(pts) > 1e-8)),
            "rms_u_m_s": float(np.sqrt(np.mean((axial - profile[:, 3]) ** 2))),
            "lowest_height_mm": float(profile[lowest, 2]),
            "lowest_experiment_u_m_s": float(profile[lowest, 3]),
            "lowest_mac_halves_u_m_s": half_u[:, lowest].tolist(),
        }
        if profile[lowest, 2] == 28:
            metrics["height_28mm_experiment_u_m_s"] = float(profile[lowest, 3])
            metrics["height_28mm_mac_u_m_s"] = float(axial[lowest])
        summary["selected_centerplane_profiles"][str(station)] = metrics
    q_area = (
        0.5
        * run["case"]["density_kg_m3"]
        * run["case"]["inlet_speed_m_s"] ** 2
        * (0.389 * 0.288)
    )
    summary["mean_cd"] = float(
        np.mean([w["mean_drag_n"] for w in run["windows"]]) / q_area
    )
    fig.suptitle(
        "25° Ahmed body | downstream wake at the LDV measurement sites | white line: U = 0"
    )
    fig.savefig(root / "ahmed-wake.png", dpi=160)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("measurements", type=Path)
    ap.add_argument("--case", choices=("ahmed","block","both"), default="both")
    args = ap.parse_args()
    if args.case in ("block", "both"):
        (args.root / "block-comparison.json").write_text(
            json.dumps(block(args.root), indent=2, allow_nan=False) + "\n"
        )
    if args.case in ("ahmed", "both"):
        (args.root / "ahmed-comparison.json").write_text(
            json.dumps(ahmed(args.root, args.measurements), indent=2, allow_nan=False) + "\n"
        )

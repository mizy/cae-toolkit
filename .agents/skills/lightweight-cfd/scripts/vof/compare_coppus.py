"""@entry Generate the single-bubble validation cases or compare their accepted fields with Coppus (1977)."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

ROOT = Path(__file__).resolve().parents[2]
LEVELS = {"coarse": [32, 52, 32], "medium": [48, 78, 48], "fine": [64, 104, 64]}
# Appendix A.II, stationary-held bubbles, first row. Finite-tunnel U_b.
EXPERIMENT = {
    "diameter_m": 0.0404,
    "rise_m_s": 0.425,
    "width_m": 0.0714,
    "height_m": 0.0160,
}
WINDOW = (0.25, 0.50)
CUTOFF_M = 0.33


def make_case(grid, dt):
    case = json.loads((ROOT / "web/samples/vof-degas.json").read_text())
    case.update(
        grid=grid,
        size_m=[0.25, 0.40, 0.25],
        water_density=990.0,
        dt_s=dt,
        water_box_m=[[0, 0, 0], [0.25, 0.38, 0.25]],
        entrainment={
            "monitor_height_m": CUTOFF_M,
            "air_pockets": [{"center_m": [0.125, 0.070, 0.125], "radius_m": 0.0202}],
        },
    )
    return case


def read_frame(path, case, level=0.5):
    nx, ny, nz = case["grid"]
    dx, dy, dz = np.array(case["size_m"]) / case["grid"]
    air = 1.0 - np.fromfile(path, dtype="<f4").reshape(nz, ny, nx).astype(float)
    # Leave the open headspace out of the analysis; check there is clear water at the crop.
    air = air[:, (np.arange(ny) + 0.5) * dy < CUTOFF_M, :]
    if np.max(air[:, -1, :]) >= 0.01:
        raise ValueError(f"gas intersects analysis ceiling in {path}")
    labels, count = ndimage.label(air >= level)
    if not count:
        raise ValueError(f"no resolved bubble in {path}")
    volumes = np.bincount(labels.ravel(), weights=air.ravel())
    volumes[0] = 0.0
    main_label = np.argmax(volumes)
    # The main component and its one-cell outer shell supply the local 0.5 crossing.
    obj = ndimage.find_objects(labels)[main_label - 1]
    region = tuple(
        slice(max(0, s.start - 2), min(n, s.stop + 2)) for s, n in zip(obj, air.shape)
    )
    main = labels[region] == main_label
    local = np.where(
        ndimage.binary_dilation(main) & ((labels[region] == 0) | main), air[region], 0.0
    )
    verts, _, _, _ = marching_cubes(local, level=level, spacing=(dz, dy, dx))
    verts += (np.array([s.start for s in region]) + 0.5) * [dz, dy, dx]
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    widths = hi - lo
    all_gas = air.sum()
    centre = ((np.arange(air.shape[1]) + 0.5) * dy) @ air.sum(axis=(0, 2)) / all_gas
    # Quantify how much the choice of an interface threshold changes tube/fragment connectivity.
    shares = {}
    for threshold in (0.25, 0.75):
        regions, _ = ndimage.label(air >= threshold)
        sizes = np.bincount(regions.ravel(), weights=air.ravel())[1:]
        shares[str(threshold)] = float(sizes.max() / sizes.sum()) if sizes.size else 0.0
    return {
        "other_threshold_main_shares": shares,
        "core_volume_share": volumes.sum() / all_gas,
        "apex_m": hi[1],
        "centroid_m": centre,
        "width_m": widths[2],
        "depth_m": widths[0],
        "height_m": widths[1],
        "gas_volume_m3": all_gas * dx * dy * dz,
        "main_share": volumes[main_label] / volumes.sum(),
        "components": count,
    }


def summarize(rows):
    time = np.array([r["time_s"] for r in rows])
    win = (time >= WINDOW[0] - 1e-6) & (time <= WINDOW[1] + 1e-6)
    metrics = {}

    def slope(key, mask):
        vals = np.array([r[key] for r in rows])
        return np.polyfit(time[mask], vals[mask], 1)[0]

    metrics["rise_m_s"] = slope("apex_m", win)
    metrics["early_centroid_m_s"] = slope(
        "centroid_m", win & (time <= np.mean(WINDOW) + 1e-6)
    )
    metrics["late_centroid_m_s"] = slope(
        "centroid_m", win & (time >= np.mean(WINDOW) - 1e-6)
    )
    metrics["early_rise_m_s"] = slope("apex_m", win & (time <= np.mean(WINDOW) + 1e-6))
    metrics["late_rise_m_s"] = slope("apex_m", win & (time >= np.mean(WINDOW) - 1e-6))
    metrics["centroid_rise_m_s"] = slope("centroid_m", win)
    for key in ("width_m", "height_m", "depth_m", "main_share"):
        vals = np.array([r[key] for r in rows])[win]
        metrics[key] = vals.mean()
        metrics[key + "_span"] = [vals.min(), vals.max()]
    metrics["alternate_threshold_mean_shares"] = {
        k: np.mean(
            [r["other_threshold_main_shares"][k] for r, w in zip(rows, win) if w]
        )
        for k in ("0.25", "0.75")
    }
    metrics["submerged_gas_max_relative_volume_change"] = max(
        abs(r["gas_volume_m3"] / rows[0]["gas_volume_m3"] - 1) for r in rows
    )
    metrics["centroid_difference_pct"] = 100 * (
        metrics["centroid_rise_m_s"] / EXPERIMENT["rise_m_s"] - 1
    )
    metrics["signed_error_percent"] = {
        k: 100 * (metrics[k] / EXPERIMENT[k] - 1)
        for k in ("rise_m_s", "width_m", "height_m")
    }
    return metrics


def load_run(raw, directory, expected):
    run = json.loads((raw / directory / "run.json").read_text())
    # Rust serializes the case as f32, so compare physical inputs with f32 precision.
    for key in (
        "size_m",
        "grid",
        "dt_s",
        "gravity_y",
        "water_density",
        "air_density",
        "water_viscosity_pa_s",
        "air_viscosity_pa_s",
        "water_box_m",
        "max_div_dt",
        "initial_velocity",
    ):
        np.testing.assert_allclose(run["case"][key], expected[key], rtol=2e-7, atol=0)
    pockets = run["case"]["entrainment"]["air_pockets"]
    assert (
        len(pockets) == 1
        and not run["case"]["periodic_xz"]
        and run["case"]["obstacle_m"] is None
    )
    for key in ("radius_m", "center_m"):
        np.testing.assert_allclose(
            pockets[0][key], expected["entrainment"]["air_pockets"][0][key], rtol=2e-7
        )
    assert np.isclose(run["case"]["entrainment"]["monitor_height_m"], CUTOFF_M)
    rows = []
    for sample in run["samples"]:
        frame = read_frame(raw / directory / sample["file"], run["case"])
        rows.append(dict(time_s=sample["time_s"], **frame))
    np.testing.assert_allclose(
        [r["time_s"] for r in rows], np.linspace(0, 0.5, 21), atol=1e-7
    )
    initial_volume = np.pi * EXPERIMENT["diameter_m"] ** 3 / 6
    assert abs(rows[0]["gas_volume_m3"] / initial_volume - 1) < 0.005
    assert rows[0]["main_share"] == 1
    record = {k: v for k, v in run.items() if k != "samples"}
    record.update(summary=summarize(rows), samples=rows)
    return record


def plot_metrics(runs, dest):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8), layout="constrained")
    for level, run in runs.items():
        data = run["samples"]
        ts = np.array([r["time_s"] for r in data])
        centers = [r["centroid_m"] for r in data]
        label = " × ".join(map(str, LEVELS[level]))
        axes[0].plot(
            (ts[1:] + ts[:-1]) / 2, np.diff(centers) / np.diff(ts), label=label
        )
        axes[1].plot(ts, [r["width_m"] * 1000 for r in data])
        axes[2].plot(ts, [r["main_share"] * 100 for r in data])
    for ax, ylabel in zip(
        axes,
        (
            "Gas centroid speed (m/s)",
            "Largest component width (mm)",
            "Largest share of resolved gas (%)",
        ),
    ):
        ax.axvspan(*WINDOW, color="#88969c", alpha=0.10)
        ax.grid(alpha=0.2)
        ax.set(xlabel="Time since release (s)", ylabel=ylabel, xlim=(0, 0.5))
    for ax, reference in zip(
        axes[:2], (EXPERIMENT["rise_m_s"], EXPERIMENT["width_m"] * 1000)
    ):
        ax.hlines(
            reference,
            *WINDOW,
            color="black",
            linestyle="--",
            label="Held cap, measured",
        )
    axes[0].legend(fontsize=8)
    fig.savefig(dest / "coppus.png", dpi=160)
    plt.close(fig)


def plot_fields(raw, runs, dest):
    # Orthographic shadow in the x-y plane: a ray sees gas if it intersects the 0.5 contour.
    fig, axes = plt.subplots(
        3, 3, figsize=(8.1, 6.8), sharex=True, sharey=True, layout="constrained"
    )
    for row, (level, run) in enumerate(runs.items()):
        cfg = run["case"]
        nx, ny, nz = cfg["grid"]
        dx, dy, _ = np.array(cfg["size_m"]) / cfg["grid"]
        for col, t in enumerate((0.10, 0.25, 0.40)):
            step = round(t / cfg["dt_s"])
            path = raw / (level + "-half") / f"alpha-{step:05}.f32"
            air = 1.0 - np.fromfile(path, dtype="<f4").reshape(nz, ny, nx)
            proj = air.max(axis=0)
            y = (np.arange(ny) + 0.5) * dy
            keep = y < CUTOFF_M
            ax = axes[row, col]
            ax.contourf(
                (np.arange(nx) + 0.5) * dx * 100,
                y[keep] * 100,
                proj[keep],
                levels=[0.5, 1.01],
                colors=["#25788c"],
            )
            ax.set(aspect="equal", xlim=(4, 21), ylim=(5, 23))
            ax.grid(alpha=0.13)
            if row == 0:
                ax.set_title(f"{t:.2f} s")
            if row == 2:
                ax.set_xlabel("x (cm)")
            if col == 0:
                ax.set_ylabel(f"{nx} × {ny} × {nz}\ny (cm)")
    fig.savefig(dest / "coppus-fields.png", dpi=160)
    plt.close(fig)


def laplace_check(raw):
    # Pressure datum cancels. Sample away from mixed interface cells and walls.
    run = json.loads((raw / "laplace-run.json").read_text())
    c = run["case"]
    assert c["gravity_y"] == 0 and c["initial_velocity"] == [0, 0, 0]
    nx, ny, nz = c["grid"]
    dx, dy, dz = np.array(c["size_m"]) / c["grid"]
    field = np.fromfile(raw / "laplace.f32", dtype="<f4").reshape(2, nz, ny, nx, 4)
    a, p = field[0, ..., 3], field[1, ..., 0]
    z, y, x = np.ogrid[:nz, :ny, :nx]
    sphere = c["entrainment"]["air_pockets"][0]
    (cx, cy, cz), r = sphere["center_m"], sphere["radius_m"]
    dist = np.sqrt(
        ((x + 0.5) * dx - cx) ** 2
        + ((y + 0.5) * dy - cy) ** 2
        + ((z + 0.5) * dz - cz) ** 2
    )
    gas = (dist < 0.7 * r) & (a < 0.05)
    liquid = (dist > 1.25 * r) & (dist < 1.75 * r) & (a > 0.95)
    assert gas.any() and liquid.any()
    return {
        "revision": run["revision"],
        "step": run["history"][-1]["step"],
        "sigma_reference_N_m": 0.0726,
        "expected_Pa": 2 * 0.0726 / r,
        "measured_Pa": float(p[gas].mean() - p[liquid].mean()),
        "gas_cells": int(gas.sum()),
        "liquid_cells": int(liquid.sum()),
    }


def analyze(raw, dest):
    result = {
        "reference": "Coppus 1977 Appendix A.II, stationary-held free bubble, 22 C water, row 1",
        "reference_url": "https://doi.org/10.6100/IR146257",
        "pdf_sha256": "58599832c0f15ed94a5c1aacffd8de11606306be1d6602c66698da58815d2150",
        "reference_values": EXPERIMENT,
        "window_s": WINDOW,
        "runs": {},
        "time_step_check": {},
    }
    for level, grid in LEVELS.items():
        result["runs"][level] = load_run(raw, level + "-half", make_case(grid, 0.0001))
        if (raw / level / "run.json").exists():
            trial = load_run(raw, level, make_case(grid, 0.0002))
            result["time_step_check"][level] = trial["summary"]
        elif (raw / (level + ".log")).exists():
            result["time_step_check"][level] = {
                "error": (raw / (level + ".log")).read_text().strip()
            }
    dest.mkdir(parents=True, exist_ok=True)
    result["laplace"] = laplace_check(raw)
    plot_metrics(result["runs"], dest)
    plot_fields(raw, result["runs"], dest)
    (dest / "coppus.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "analyze"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        args.raw.mkdir(parents=True, exist_ok=True)
        for label, grid in LEVELS.items():
            for suffix, dt in (("", 0.0002), ("-half", 0.0001)):
                (args.raw / (label + suffix + ".json")).write_text(
                    json.dumps(make_case(grid, dt), indent=2) + "\n"
                )
        laplace = make_case(LEVELS["medium"], 0.0001)
        laplace["gravity_y"] = 0
        (args.raw / "laplace.json").write_text(json.dumps(laplace, indent=2) + "\n")
    else:
        if not args.out:
            parser.error("analyze requires --out")
        analyze(args.raw, args.out)

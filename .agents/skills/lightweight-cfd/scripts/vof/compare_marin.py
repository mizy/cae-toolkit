"""@entry Compare accepted SI water heights and front pressure against SPHERIC test 2."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np
import xlrd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def arrival(t, values, threshold):
    for i in range(1, len(t)):
        if values[i - 1] < threshold <= values[i]:
            fraction = (threshold - values[i - 1]) / (values[i] - values[i - 1])
            return float(t[i - 1] + fraction * (t[i] - t[i - 1]))
    return None


def compare(experiment, runs, end, *, include_series=False):
    sheet = xlrd.open_workbook(experiment).sheet_by_index(0)
    assert sheet.cell_value(0, 0) == "Time (s)" and sheet.cell_value(0, 1) == "P1 (Pa)"
    assert sheet.row_values(0)[10:14] == [f"H{i} (m)" for i in range(1, 5)]
    t = np.array(sheet.col_values(0, 1))
    assert np.all(np.diff(t) > 0)
    keep = t <= end
    t = t[keep]
    sensors = np.array([sheet.col_values(i, 1) for i in (10, 11, 12, 13, 1)]).T[keep]
    baseline = sensors[t < 0.12, 4].mean()
    sensors[:, 4] -= baseline
    fig, axes = plt.subplots(
        3, 1, figsize=(8.1, 7), sharex=True, constrained_layout=True
    )
    plotted = (1, 3, 4)
    for ax, j in zip(axes, plotted):
        ax.plot(t, sensors[:, j], color="#30373e", label="MARIN", lw=1)
        ax.set_ylabel(["H1 (m)", "H2 (m)", "H3 (m)", "H4 (m)", "P1 (Pa)"][j])
        ax.grid(alpha=0.2)
    ref_arrival = [arrival(t, sensors[:, j], 0.02) for j in range(3)]
    result = {
        "reference_sha256": hashlib.sha256(experiment.read_bytes()).hexdigest(),
        "time_window_s": [float(t[0]), float(t[-1])],
        "arrival_threshold_m": 0.02,
        "experiment_arrival_s_H1_H2_H3": ref_arrival,
        "experiment_P1_peak_pa": float(max(sensors[:, 4])),
        "experiment_P1_peak_time_s": float(t[np.argmax(sensors[:, 4])]),
        "experiment_P1_pressure_impulse_pa_s": float(np.trapezoid(sensors[:, 4], t)),
        "runs": [],
    }
    if include_series:
        # Downsample only the displayed traces. All error metrics use every measured time.
        indices = np.unique(np.r_[np.arange(0, len(t), 8), len(t) - 1])

        def traces(samples):
            series = {}
            for key, j in zip(("h2", "h4", "p1"), plotted):
                column = samples[:, j]
                stamps = np.unique(np.r_[indices, column.argmin(), column.argmax()])
                series[key] = np.column_stack((t[stamps], column[stamps])).tolist()
            return series

        result["series"] = traces(sensors)
    for path in runs:
        run = json.loads(path.read_text())
        cfg, hist = run["case"], run["history"]
        tt = np.array([m["time_s"] for m in hist])
        assert tt[0] == 0 and tt[-1] >= t[-1] and np.all(np.diff(tt) > 0)
        height = np.array([v["heights_m"] for v in hist])
        pressure = np.array([v["front_pressure_pa"] for v in hist])
        pressure -= np.interp(t[t < 0.12], tt, pressure).mean()
        pred = np.stack([np.interp(t, tt, c) for c in (*height.T, pressure)], axis=1)
        events = [arrival(t, pred[:, j], 0.02) for j in range(3)]
        scheme = cfg.get("momentum_scheme", "upwind")
        label = " × ".join(map(str, cfg["grid"])) + (" MUSCL" if scheme == "muscl_minmod" else " upwind")
        for ax, j in zip(axes, plotted):
            ax.plot(t, pred[:, j], label=label, lw=1.4)
        result["runs"].append(
            {
                "revision": run["revision"],
                "grid": cfg["grid"],
                "momentum_scheme": scheme,
                "dt_s": cfg["dt_s"],
                "completed_s": float(tt[-1]),
                "wall_s": run["wall_s"],
                "allocated_gpu_bytes": run["gpu_buffer_bytes"],
                "rms_height_m_H1_H2_H3_H4": np.sqrt(
                    np.mean((pred[:, :4] - sensors[:, :4]) ** 2, axis=0)
                ).tolist(),
                "arrival_s_H1_H2_H3": events,
                "H1_H3_alternate_mapping_rms_m": [
                    float(np.sqrt(np.mean((pred[:, j] - sensors[:, 2 - j]) ** 2)))
                    for j in (0, 2)
                ],
                "arrival_error_pct": [
                    100 * (m / e - 1) if m is not None and e is not None else None
                    for m, e in zip(events, ref_arrival)
                ],
                "P1_peak_pa": float(max(pred[:, 4])),
                "P1_peak_time_s": float(t[np.argmax(pred[:, 4])]),
                "P1_pressure_impulse_pa_s": float(np.trapezoid(pred[:, 4], t)),
                "P1_rms_pa": float(np.sqrt(np.mean((pred[:, 4] - sensors[:, 4]) ** 2))),
                "max_abs_water_budget_error": max(
                    abs(m["water_relative_error"]) for m in hist
                ),
                "max_div_dt": max(m["max_div_dt"] for m in hist),
            }
        )
        if include_series:
            result["runs"][-1]["series"] = traces(pred)
    axes[0].legend(loc="upper left", ncols=3)
    axes[-1].set_xlabel("Physical time (s)")
    fig.suptitle("Three-dimensional dam break | same stations and physical times")
    return result, fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_xls", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--end", type=float, default=1.0)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    summary, figure = compare(opt.reference_xls, opt.runs, opt.end)
    opt.out.mkdir(parents=True, exist_ok=True)
    (opt.out / "marin-comparison.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    figure.savefig(opt.out / "marin-comparison.png", dpi=145)

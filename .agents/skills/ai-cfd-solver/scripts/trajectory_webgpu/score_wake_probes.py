"""Compare signed wake trajectories at fixed probes in synchronized WebGPU runs."""

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from score_wake import Reference, load_frames


def summarize(times, values, minimum_cycle_amplitude):
    rising = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
    crossings = times[rising] - values[rising] * np.diff(times)[rising] / (
        values[rising + 1] - values[rising]
    )
    intervals = np.diff(crossings)
    amplitudes = np.asarray(
        [np.ptp(values[start + 1 : end + 1]) / 2 for start, end in pairwise(rising)]
    )
    # Isolated crossings, unresolved cycles, and tiny oscillations do not give a period.
    resolved = (
        len(intervals) >= 2
        and np.all(np.diff(rising) >= 6)
        and np.all(amplitudes >= minimum_cycle_amplitude)
        and np.max(np.abs(intervals / intervals.mean() - 1)) <= 0.2
    )
    return {
        "min_v_m_s": float(values.min()),
        "max_v_m_s": float(values.max()),
        "mean_v_m_s": float(values.mean()),
        "half_peak_to_peak_m_s": float(np.ptp(values) / 2),
        "positive_zero_crossings_s": crossings.tolist(),
        "cycle_intervals_s": intervals.tolist(),
        "cycle_half_peak_to_peak_m_s": amplitudes.tolist(),
        "period_s": float(intervals.mean()) if resolved else None,
    }


def compare(times, native, candidates):
    native_amplitude = float(np.ptp(native) / 2)
    threshold = max(1e-6, 0.1 * native_amplitude)
    truth = summarize(times, native, threshold)
    models = {}
    for label, values in candidates.items():
        item = summarize(times, values, threshold)
        period, native_period = item["period_s"], truth["period_s"]
        item["half_peak_to_peak_ratio_to_native"] = (
            item["half_peak_to_peak_m_s"] / native_amplitude
            if native_amplitude
            else None
        )
        item["period_relative_error"] = (
            (period - native_period) / native_period
            if period is not None and native_period is not None
            else None
        )
        item["v_rmse_m_s"] = float(np.sqrt(np.mean((values - native) ** 2)))
        item["v_correlation"] = (
            float(np.corrcoef(values, native)[0, 1])
            if np.ptp(values) > 1e-12 and native_amplitude > 1e-12
            else None
        )
        models[label] = item
    return {
        "minimum_cycle_amplitude_m_s": threshold,
        "matched_cfd": truth,
        "predictions": models,
    }


def draw(path, times, signals, starts):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Use the same native range across probes and candidates. Include the raw CSV.
    limit = 1.15 * max(np.max(np.abs(native)) for _, native, _ in signals.values())
    limit = max(0.05, np.ceil(limit / 0.05) * 0.05)
    fig, axes = plt.subplots(
        len(signals),
        1,
        figsize=(9.5, 3.2 * len(signals)),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for axis, (position, (xyz, native, models)) in zip(
        axes[:, 0], signals.items(), strict=True
    ):
        axis.axvspan(starts[0], starts[1], color="#b9cad5", alpha=0.16)
        axis.axhline(0, color="#6c7780", linewidth=0.8)
        axis.plot(times, native, linewidth=2, color="#233c52", label="Lightweight CFD")
        for label, values in models.items():
            count = np.count_nonzero(np.abs(values) > limit)
            name = f"{label} ({count} samples beyond axis)" if count else label
            axis.plot(times, values, linewidth=1.3, label=name)
        station = ", ".join(f"{coord:.3f}" for coord in xyz)
        axis.set_title(f"{position:g}D behind body rear  |  (x, y, z) = ({station}) m")
        axis.set_ylabel("Crossflow v (m/s)")
        axis.set_ylim(-limit, limit)
        axis.set_xlim(times[0], times[-1])
        axis.legend(loc="upper left")
    axes[-1, 0].set_xlabel("Time (s)")
    fig.savefig(path, dpi=175)
    plt.close(fig)


def main():
    """@entry Validate complete paired live captures before scoring their wake traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshots", type=Path, help="Dense numbered native VTI directory"
    )
    parser.add_argument(
        "--capture",
        nargs=4,
        action="append",
        required=True,
        metavar=("LABEL", "BUNDLE", "LIVE", "CASE_ID"),
    )
    parser.add_argument("--window", nargs=2, default=[1.2, 2.4], type=float)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    captures, hashes = {}, {}
    for label, bundle, live, case_id in args.capture:
        if (
            not label
            or "," in label
            or "\n" in label
            or label in captures
            or label == "CFD"
        ):
            raise ValueError(f"Invalid or duplicate capture label: {label}")
        view, cells, frames, _, manifest = load_frames(Path(bundle), (live, case_id))
        time = np.array([t for t, _ in frames])
        if not captures:
            ref = Reference([args.snapshots], view, cells)
            steps = np.rint(time / ref.dt).astype(int)
            np.testing.assert_array_equal(steps, sorted(ref.paths))
            times = time
            first = view
        else:
            np.testing.assert_allclose(time, times, atol=1e-7, rtol=0)
            np.testing.assert_array_equal(cells, ref.cells)
            if any(
                view[key] != first[key]
                for key in ("dims", "origin_m", "spacing_m", "velocity_scale_m_s")
            ):
                raise ValueError(
                    "All captures must use the same grid and reference speed"
                )
        captures[label] = (
            np.stack([row[:, 1] for _, row in frames]) * ref.reference_scale
        )
        hashes[label] = manifest["checkpoint_sha256"]
    spacing = ref.grid_spacing
    low, high = np.asarray(ref.case["source_mesh"]["bounds_m"])
    d = high[0] - low[0]
    center_yz = (low[1:] + high[1:]) / 2
    stations = {}
    for distance in (2.5, 3.5):
        xyz = np.r_[high[0] + distance * d, center_yz]
        ix = np.floor((xyz - ref.origin) / spacing + 1e-6).astype(int)
        flat = np.ravel_multi_index(ix[::-1], ref.grid_shape)
        row = np.searchsorted(ref.cells, flat)
        if row >= len(ref.cells) or ref.cells[row] != flat:
            raise ValueError(f"Probe {distance:g}D falls on a masked cell")
        stations[distance] = (row, ref.origin + (ix + 0.5) * spacing)
    native = np.stack([ref.at(time)[2][:, 1] for time in times]) * ref.reference_scale
    start, end = args.window
    window = (times >= start - 1e-7) & (times <= end + 1e-7)
    sampled = times[window]
    if len(sampled) < 3 or not np.allclose(
        sampled[[0, -1]], args.window, atol=1e-7, rtol=0
    ):
        raise ValueError(
            "The comparison window needs two captured endpoints and interior samples"
        )
    report = {
        "checkpoint_sha256": hashes,
        "reference_sources_device_revision": sorted(ref.sources),
        "window_s": args.window,
        "samples_in_window": len(sampled),
        "period_criterion": (
            "At least two complete rising-crossing intervals with at least six samples "
            "each, periods within 20% of their mean, and each cycle half peak-to-peak "
            "above 10% of the matched CFD window amplitude."
        ),
        "probes_x_behind_body_over_d": {},
    }
    signals = {}
    columns, labels = [times], ["time_s"]
    for distance, (row, xyz) in stations.items():
        truth = native[:, row]
        models = {label: velocity[:, row] for label, velocity in captures.items()}
        signals[distance] = xyz, truth, models
        statistics = compare(
            sampled, truth[window], {k: v[window] for k, v in models.items()}
        )
        report["probes_x_behind_body_over_d"][str(distance)] = {
            "cell_center_xyz_m": xyz.tolist(),
            **statistics,
        }
        for label, signal in {"CFD": truth, **models}.items():
            columns.append(signal)
            labels.append(f"{distance:g}D {label} v_m_s")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "probes.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    np.savetxt(
        args.output / "probes.csv",
        np.column_stack(columns),
        delimiter=",",
        header=",".join(labels),
        comments="",
    )
    draw(args.output / "probes.png", times, signals, args.window)


if __name__ == "__main__":
    main()

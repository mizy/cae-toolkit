"""Check an exported axial dipole waveform and PSD against NumPy and SciPy."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import periodogram


def receiver_spectrum(force, settings, dt):
    offset = settings["axial_offset_m"]
    speed = settings["sound_speed_m_s"]
    derivative = np.correlate(force, [1, -8, 0, 8, -1], mode="valid") / (12 * dt)
    pressure = -np.sign(offset) * derivative / (4 * np.pi * abs(offset) * speed)
    freq, psd = periodogram(
        pressure, fs=1 / dt, window="hann", detrend="constant", scaling="density"
    )
    return pressure, freq, psd


def verify(report):
    if report["format"] != "lightweight-cfd-axial-dipole-v1":
        raise ValueError("expected an exported axial-dipole report")
    settings, signal = report["observer"], report["signal"]
    dt = float(np.float32(report["source_run"]["case"]["time_step_s"]))
    offset = settings["axial_offset_m"]
    speed = settings["sound_speed_m_s"]
    pressure, freq, psd = receiver_spectrum(
        np.array(report["streamwise_drag_n"]), settings, dt
    )
    np.testing.assert_allclose(pressure, signal["pressure_pa"], rtol=1e-9, atol=2e-17)
    np.testing.assert_allclose(
        psd, signal["spectrum"]["hann_psd_pa2_per_hz"], rtol=1e-7, atol=1e-25
    )
    np.testing.assert_allclose(freq[1], signal["spectrum"]["bin_width_hz"])
    np.testing.assert_allclose(
        settings["first_step"] * dt + abs(offset) / speed,
        signal["receiver_first_time_s"],
    )
    np.testing.assert_allclose(
        pressure.std(), signal["ac_rms_pa"], rtol=1e-10, atol=1e-16
    )
    if band := report.get("band"):
        low, high = band["limits_hz"]
        np.testing.assert_allclose(
            band["hann_band_rms_pa"],
            np.sqrt(psd[(freq >= low) & (freq <= high)].sum() * freq[1]),
            rtol=1e-8,
        )
    return {
        "samples": len(pressure),
        "peak_hz": freq[1 + np.argmax(psd[1:])] if psd[1:].any() else None,
        "rms_pa": pressure.std(),
        "max_abs_psd_difference": np.max(
            np.abs(psd - signal["spectrum"]["hann_psd_pa2_per_hz"])
        ),
    }


def reference_force(run, first, count):
    """Recompute the matched total streamwise load window with the spatial FP64 solve."""
    from check_volume_reference import rollout

    case = run["case"].copy()
    if case["geometry"]["type"] != "voxel_body" or (case.get("thermal") or {}).get(
        "buoyancy"
    ):
        raise ValueError(
            "independent load verification requires a voxel body without buoyancy"
        )
    case.pop("thermal", None)
    span = 8 * float(np.float32(case["cell_size_m"]))
    speeds = {
        c["step"]: c["inlet_speed_m_s"]
        for c in run.get("changes", [])
        if "inlet_speed_m_s" in c
    }
    return np.array(
        [
            frame["drag_n_per_m"] * span
            for frame in rollout(
                case, range(first, first + count), inlet_changes=speeds
            )
        ]
    )


def compare_source(report, force):
    run = report["source_run"]
    dt = float(np.float32(run["case"]["time_step_s"]))
    saved = np.asarray(report["streamwise_drag_n"])
    settings = report["observer"]
    pressure, freq, psd = receiver_spectrum(force, settings, dt)
    error = np.linalg.norm(saved - force)
    scale = np.linalg.norm(force)
    out = {
        "relative_force_l2": float(error / scale) if scale else None,
        "reference_ac_rms_pa": float(pressure.std()),
        "reference_peak_hz": float(freq[1 + np.argmax(psd[1:])])
        if psd[1:].any()
        else None,
    }
    signal = np.asarray(report["signal"]["pressure_pa"])
    ac = pressure - pressure.mean()
    delta = (signal - signal.mean()) - ac
    ac_norm = np.linalg.norm(ac)
    out["relative_ac_waveform_l2"] = (
        float(np.linalg.norm(delta) / ac_norm) if ac_norm else None
    )
    if band := report.get("band"):
        low, high = band["limits_hz"]
        mask = (freq >= low) & (freq <= high)
        window = np.hanning(len(ac) + 1)[:-1]
        target = np.fft.rfft(window * ac)[mask]
        difference = np.fft.rfft(window * delta)[mask]
        scale = np.linalg.norm(target)
        out["relative_complex_band_l2"] = (
            float(np.linalg.norm(difference) / scale) if scale else None
        )
        rms = np.sqrt(psd[(freq >= low) & (freq <= high)].sum() * freq[1])
        out["reference_band_rms_pa"] = float(rms)
        actual = band["hann_band_rms_pa"]
        out["band_level_error_db"] = (
            float(20 * np.log10(actual / rms)) if rms and actual else None
        )
    return out


def check_cpu_load(report):
    force = reference_force(
        report["source_run"],
        report["force_first_step"],
        len(report["streamwise_drag_n"]),
    )
    return compare_source(report, force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--cpu-load",
        action="store_true",
        help="recompute the entire force window using the independent same-grid FP64 pressure solve",
    )
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    result = verify(report)
    if args.cpu_load:
        result["independent_source"] = check_cpu_load(report)
    print(json.dumps(result, indent=2, allow_nan=False))

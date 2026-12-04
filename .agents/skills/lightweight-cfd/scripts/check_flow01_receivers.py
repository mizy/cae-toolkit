"""Prepare the FLOW-01 receiver excerpt and evaluate a two-component compact dipole.
The reference uses original-rate samples and SciPy's Welch independent of Rust.
"""

import argparse
import hashlib
import io
import itertools
import json
import urllib.request
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly, welch

URL = "https://zenodo.org/records/19398265/files/soundpressure_6mm_diameter_M0074.csv"
RATE = 51200
ANGLES = np.arange(40, 131, 10)
BAND = (650.0, 1050.0)
PREFIX_SHA = "80a56e30329917156fc499d63a11aa5454d6b3e25fb5eb12b6a962cb3dd587d4"


def compare(data, rate):
    # Reference angles 50° and 130° are symmetric about broadside.
    a, b = data[:, 1], data[:, 9]
    px = (a - b) / (2 * np.cos(np.deg2rad(50)))
    py = (a + b) / (2 * np.sin(np.deg2rad(50)))

    def metrics(trace):
        f, psd = welch(
            trace,
            fs=rate,
            window="hann",
            nperseg=rate * 16 // 100,
            detrend="constant",
            scaling="density",
        )
        band = (f >= BAND[0]) & (f <= BAND[1])
        return np.sum(psd[band]) * (f[1] - f[0]), f[band][np.argmax(psd[band])]

    results = []
    for i, angle in enumerate(ANGLES):
        if angle in (50, 130):
            continue
        r = np.deg2rad(angle)
        measured = data[:, i]
        predicted = np.cos(r) * px + np.sin(r) * py
        observed, peak = metrics(measured)
        estimate, estimate_peak = metrics(predicted)
        residual, _ = metrics(predicted - measured)
        results.append(
            {
                "angle_deg": int(angle),
                "measured_peak_hz": peak,
                "predicted_peak_hz": estimate_peak,
                "measured_spl_db": 10 * np.log10(observed / (20e-6) ** 2),
                "predicted_spl_db": 10 * np.log10(estimate / (20e-6) ** 2),
                "error_db": 10 * np.log10(estimate / observed),
                "waveform_relative_l2": np.sqrt(residual / observed),
            }
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        type=Path,
        help="local full CSV or prefix containing the first complete second",
    )
    parser.add_argument(
        "--asset",
        type=Path,
        help="write little-endian float32 sample-major viewer excerpt at 6400 Hz",
    )
    args = parser.parse_args()
    source = (
        args.csv.open("rb")
        if args.csv
        else urllib.request.urlopen(
            urllib.request.Request(URL, headers={"Range": "bytes=0-6291455"}),
            timeout=90,
        )
    )
    with source:
        raw = b"".join(itertools.islice(source, RATE))
    digest = hashlib.sha256(raw).hexdigest()
    if digest != PREFIX_SHA:
        raise ValueError(
            f"first 51200 records differ from the calibrated source: {digest}"
        )
    data = np.loadtxt(io.BytesIO(raw), delimiter=",")
    if data.shape != (RATE, len(ANGLES)) or not np.isfinite(data).all():
        raise ValueError("expected 1 s of ten simultaneous calibrated channels")
    # Symmetric anti-alias FIR and identical timing across all channels.
    excerpt = resample_poly(data, 1, 8, axis=0).astype("<f4")
    if args.asset:
        args.asset.write_bytes(excerpt.tobytes())
    print(
        json.dumps(
            {
                "source": URL,
                "first_record": 0,
                "count": RATE,
                "raw_prefix_sha256": digest,
                "asset_sha256": hashlib.sha256(excerpt.tobytes()).hexdigest(),
                "full_rate": compare(data, RATE),
                "viewer_rate": compare(excerpt.astype(float), RATE // 8),
            },
            indent=2,
            allow_nan=False,
        )
    )


# @entry Regenerate the example and the independent full-rate receiver comparison.
if __name__ == "__main__":
    main()

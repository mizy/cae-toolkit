#!/usr/bin/env python3
"""Digitize the seven ABS traces in the native raster of McCann et al. Figure 13."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image


SOURCE = "https://doi.org/10.3390/app14177673"
FIGURE_PDF_PAGE = 16
SATURATION_CUTOFFS = {"nominal": 95, "lighter": 70, "core": 120}
# These displacements separate the individual traces from legend lines and
# unrelated colored pixels at the end of the plot.
LAST_MM = {"EHS18": 4.5, "EHS19": 3.05, "EHS20": 4.2, "EHS21": 13.5,
           "EHS22": 4.7, "EHS23": 4.35, "EHS24": 6.0}


def plot_axes(rgb):
    """Locate the centers of the long black plot frame edges."""
    black = np.all(rgb < 70, axis=2)
    centers = []
    for axis, extent in ((0, black.shape[0]), (1, black.shape[1])):
        positions = np.flatnonzero(black.sum(axis=axis) > .75 * extent)
        groups = np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)
        if len(groups) != 2 or any(not len(group) for group in groups):
            raise ValueError("Figure 13 did not contain two continuous frame edges on each axis")
        centers.append(tuple(float(np.mean(group)) for group in groups))
    (left, right), (top, bottom) = centers
    return left, right, top, bottom


def trace_masks(hsv, travel, force, saturation):
    """Separate shared-color curves with cuts between their visible branches."""
    hue = hsv[..., 0]
    colored = (hsv[..., 1] >= saturation) & (hsv[..., 2] >= 100)
    red = colored & ((hue <= 3) | (hue >= 252))
    orange = colored & (hue >= 10) & (hue <= 29)
    green = colored & (hue >= 49) & (hue <= 78)
    blue = colored & (hue >= 135) & (hue <= 165)
    # Figure 13 uses different blue strokes for the two specimens.
    blue_high = force > np.interp(travel, [0., .55, 1., 1.5, 2., 3., 4.2],
                                  [0., 440., 1040., 1800., 2630., 4470., 6700.])
    blue_early = travel < .65
    orange_high = force > np.minimum(1670 * travel, 2600)
    green_high = force > np.minimum(1380 * travel, 2700)
    return {
        "EHS18": red,
        "EHS19": blue & np.where(blue_early, hue >= 151, ~blue_high),
        "EHS20": blue & np.where(blue_early, hue < 151, blue_high),
        "EHS21": green & ~green_high,
        "EHS22": green & green_high,
        "EHS23": orange & ~orange_high,
        "EHS24": orange & orange_high,
    }


def digitize(figure, peaks):
    limits = plot_axes(np.asarray(figure.convert("RGB")))
    left, right, top, bottom = limits
    mm_per_pixel = 14 / (right - left)
    n_per_pixel = 8000 / (bottom - top)
    height, width = figure.height, figure.width
    x = (np.arange(width) - left) * mm_per_pixel
    y = (bottom - np.arange(height)) * n_per_pixel
    variants = {}
    hsv = np.asarray(figure.convert("HSV"))
    for label, cutoff in SATURATION_CUTOFFS.items():
        masks = trace_masks(hsv, x[None, :], y[:, None], cutoff)
        cases = {}
        for name, mask in masks.items():
            mask &= (x >= 0) & (x <= LAST_MM[name])
            mask &= (y[:, None] >= 0) & (y[:, None] <= 8000)
            columns = np.flatnonzero(np.any(mask, axis=0))
            loads = np.array([np.median(y[mask[:, col]]) for col in columns])
            peak = float(loads.max())
            nearest = min(abs(value - peaks[name]) for other, value in peaks.items() if other != name)
            tolerance_n = min(8 * n_per_pixel, nearest / 2)
            if abs(peak - peaks[name]) > tolerance_n:
                raise ValueError(f"could not identify {name} uniquely from its raster trace and Table 8 peak")
            cases[name] = {"force_n": loads.tolist(), "platen_displacement_mm": x[columns].tolist(),
                           "plot_peak_n": peak, "published_peak_n": peaks[name]}
        variants[label] = cases
    return {"plot_edges_px_left_right_top_bottom": list(limits), "mm_per_pixel": mm_per_pixel,
            "n_per_pixel": n_per_pixel, "trace_variants": variants}


def main():
    """@entry Reconstruct the plotted ABS traces and record the image calibration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    digest = sha256(args.pdf.read_bytes()).hexdigest()
    if reference["source"] != SOURCE or reference["pdf_sha256"] != digest:
        raise ValueError("the reference and the source PDF must refer to the same experiment")
    peaks = {name: row["published_peak_n"] for name, row in reference["cases"].items() if row["batch"] == "ABS"}
    with TemporaryDirectory(prefix="abs-figure13-") as folder:
        prefix = Path(folder) / "plot"
        page = str(FIGURE_PDF_PAGE)
        subprocess.run(["pdfimages", "-f", page, "-l", page, "-png", str(args.pdf), str(prefix)], check=True)
        image_path, = Path(folder).glob("plot-*.png")
        image_hash = sha256(image_path.read_bytes()).hexdigest()
        with Image.open(image_path) as image:
            data = digitize(image, peaks)
    result = {"source": SOURCE, "source_pdf_sha256": digest, "raster_png_sha256": image_hash,
              "figure": "13", "raster_page_one_based": FIGURE_PDF_PAGE, "saturation_cutoffs": SATURATION_CUTOFFS,
              **data}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()

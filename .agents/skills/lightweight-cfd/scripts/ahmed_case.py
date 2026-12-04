"""@entry Rasterize a full-size 25-degree Ahmed reference body on graded Cartesian cells."""

import argparse
import json
from pathlib import Path

import numpy as np


def graded(length, cells, density):
    x = np.linspace(0.0, length, 8193)
    spacing = np.interp(x, *np.array(density).T)
    measure = np.r_[
        0.0, np.cumsum(0.5 * (1 / spacing[1:] + 1 / spacing[:-1]) * np.diff(x))
    ]
    return np.interp(np.linspace(0, measure[-1], cells + 1), measure, x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--align-clearance",
        action="store_true",
        help="place the nearest vertical face exactly on the 50 mm underbody floor",
    )
    args = parser.parse_args()
    length, height, width, clearance = 1.044, 0.288, 0.389, 0.050
    nose, aft, center = 2 * length, 3 * length, 0.935
    slant = 0.222 * np.cos(np.deg2rad(25))
    axes = [
        graded(
            8 * length,
            96,
            [
                (0, 0.38),
                (nose - 0.45, 0.12),
                (nose - 0.08, 0.025),
                (nose + 0.10, 0.025),
                (nose + 0.35, 0.08),
                (aft - slant - 0.13, 0.04),
                (aft - slant, 0.016),
                (aft + 0.11, 0.016),
                (aft + 0.48, 0.032),
                (aft + 0.90, 0.060),
                (aft + 1.9, 0.18),
                (8 * length, 0.6),
            ],
        ),
        graded(
            1.4,
            40,
            [
                (0, 0.009),
                (0.055, 0.009),
                (0.12, 0.024),
                (0.24, 0.016),
                (0.338, 0.010),
                (0.38, 0.012),
                (0.49, 0.035),
                (0.72, 0.095),
                (1.4, 0.18),
            ],
        ),
        graded(
            1.87,
            64,
            [
                (0, 0.12),
                (0.48, 0.065),
                (0.65, 0.025),
                (0.74, 0.009),
                (0.79, 0.013),
                (center, 0.031),
                (1.08, 0.013),
                (1.13, 0.009),
                (1.22, 0.025),
                (1.39, 0.065),
                (1.87, 0.12),
            ],
        ),
    ]
    if args.align_clearance:
        y_edges = axes[1]
        old = y_edges[np.argmin(np.abs(y_edges - clearance))]
        anchor = y_edges[np.searchsorted(y_edges, 0.12)]
        below = y_edges <= anchor
        y_edges[below] = np.interp(
            y_edges[below], [0.0, old, anchor], [0.0, clearance, anchor]
        )
    x, y, z = [0.5 * (a[1:] + a[:-1]) for a in axes]
    Z, Y, X = np.meshgrid(z - center, y - clearance, x - nose, indexing="ij")
    body = (X > 0) & (X < length) & (abs(Z) < width / 2) & (Y >= 0) & (Y < height)
    r = 0.1
    front = np.sqrt(np.maximum(0, r * r - np.maximum(0, r - X) ** 2))
    body &= (X >= r) | (
        (abs(Z) <= width / 2 - r + front) & (Y >= r - front) & (Y <= height - r + front)
    )
    body &= Y <= height - np.maximum(0, X - (length - slant)) * np.tan(np.deg2rad(25))
    flips = np.flatnonzero(np.diff(np.r_[False, body.ravel(), False]))
    runs = np.column_stack([flips[::2], flips[1::2] - flips[::2]])
    h = float(min(np.diff(a.astype("f")).min() for a in axes))
    dt = 0.00005
    case = {
        "version": 1,
        "grid_cells": [96, 40, 64],
        "cell_edges_m": [a.tolist() for a in axes],
        "cell_size_m": h,
        "time_step_s": dt,
        "max_fractional_volume_imbalance_per_step": dt * 1.5,
        "geometry": {"type": "voxel_body", "solid_runs": runs.tolist()},
        "density_kg_m3": 1.225,
        "kinematic_viscosity_m2_s": 0.000015,
        "inlet_speed_m_s": 40.0,
        "inlet": "uniform",
        "wall": "ground",
        "span": "full",
        "outlet_pressure_pa": 0.0,
        "pressure": "learned",
    }
    args.output.write_text(json.dumps(case, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

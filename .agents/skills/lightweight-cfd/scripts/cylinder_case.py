"""@entry Rasterize a span-periodic circular cylinder for the 0.96 m preview tunnel."""

import argparse
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fine", action="store_true")
    args = parser.parse_args()
    f = 2 if args.fine else 1
    nx, ny, nz = 96 * f, 40 * f, 8 * f
    h = 0.01 / f
    # Small fixed offset relative to both the tunnel and voxel lattice.
    cx, cy, r = 0.232, 0.192, 0.04
    runs = []
    for k in range(nz):
        for j in range(ny):
            xs = [
                i
                for i in range(nx)
                if math.hypot((i + 0.5) * h - cx, (j + 0.5) * h - cy) < r
            ]
            if xs:
                runs.append([xs[0] + nx * (j + ny * k), len(xs)])
    case = {
        "version": 1,
        "grid_cells": [nx, ny, nz],
        "geometry": {"type": "voxel_body", "solid_runs": runs},
        "cell_size_m": h,
        "time_step_s": 0.0025 / f,
        "max_fractional_volume_imbalance_per_step": 0.0002 / f,
        "density_kg_m3": 1,
        "kinematic_viscosity_m2_s": 0.0008,
        "inlet_speed_m_s": 1,
        "inlet": "uniform",
        "wall": "slip",
        "span": "full",
        "outlet_pressure_pa": 0,
        "pressure": "learned",
    }
    args.output.write_text(json.dumps(case, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

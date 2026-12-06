"""@entry Redistribute a stock Ahmed grid around the floor gap, base and wake center.

Designed for the 96 x 40 x 64 reference case. Keep the voxel body's physical
boundary exactly fixed so a change in its shape cannot explain the result.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def wake_grid(case):
    nx, ny, nz = case["grid_cells"]
    if (nx, ny, nz) != (96, 40, 64) or case["geometry"]["type"] != "voxel_body":
        raise ValueError("expected the 96 x 40 x 64 voxel Ahmed case")
    solid = np.zeros(nx * ny * nz, dtype=bool)
    for start, length in case["geometry"]["solid_runs"]:
        solid[start : start + length] = True
    solid = solid.reshape(nz, ny, nx)

    # Indices refer to stock faces to remove and stock cells to bisect.
    # Only merge slabs with identical solid occupancy.
    changes = [
        ([22, 24, 26, 28, 30, 72, 74, 76, 78, 80, 82, 84], range(42, 54)),
        ([11, 28], []),
        ([24, 26, 38, 40], [30, 31, 32, 33]),
    ]
    axes = []
    parents = []
    for axis, (remove, split) in enumerate(changes):
        edge = np.asarray(case["cell_edges_m"][axis])
        slab = np.moveaxis(solid, 2 - axis, 0)
        if not np.array_equal(slab[np.array(remove) - 1], slab[remove]):
            raise ValueError("removing a face would change the voxel boundary")
        mid = (edge[1:] + edge[:-1]) / 2
        refined = np.sort(np.r_[np.delete(edge, remove), mid[split]])
        if axis == 1:
            if slab[:5].any():
                raise ValueError("expected five unobstructed floor layers")
            refined = np.r_[np.linspace(0, edge[5], 8)[:-1], refined[5:]]
        axes.append(refined)
        parents.append(np.searchsorted(edge, (refined[1:] + refined[:-1]) / 2) - 1)
    mask = solid[np.ix_(*parents[::-1])].ravel()
    flips = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    runs = np.column_stack([flips[::2], flips[1::2] - flips[::2]])
    return {
        **case,
        "geometry": {"type": "voxel_body", "solid_runs": runs.tolist()},
        "cell_edges_m": [e.tolist() for e in axes],
        "cell_size_m": float(min(np.diff(e.astype("f")).min() for e in axes)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    case = wake_grid(json.loads(args.stock.read_text()))
    args.output.write_text(json.dumps(case, separators=(",", ":")) + "\n")

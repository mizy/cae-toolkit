"""@entry Bisect every x and y cell of a Windsor case for the refined-volume build.

The voxel body is copied from parent cells, so the geometry is unchanged and only the
resolution doubles. The time step and the per-step volume imbalance halve together,
which keeps the CFL number and the divergence rate limit of the parent case.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from windsor_wake_cases import fingerprint, write_case


def bisect(case):
    x, y, z = (np.asarray(axis) for axis in case["cell_edges_m"])
    nx, ny, nz = case["grid_cells"]
    solid = np.zeros(nx * ny * nz, dtype=bool)
    for start, count in case["geometry"]["solid_runs"]:
        solid[start : start + count] = True
    solid = solid.reshape(nz, ny, nx)

    split = lambda edges: np.sort(np.r_[edges, (edges[:-1] + edges[1:]) / 2]).astype("f").astype(float)
    new_x, new_y = split(x), split(y)
    refined = solid.repeat(2, axis=1).repeat(2, axis=2)
    volume = lambda m, x, y, z: np.einsum("zyx,z,y,x->", m, np.diff(z), np.diff(y), np.diff(x))
    np.testing.assert_allclose(volume(refined, new_x, new_y, z), volume(solid, x, y, z), rtol=1e-6)

    result = copy.deepcopy(case)
    result["grid_cells"] = [len(new_x) - 1, len(new_y) - 1, nz]
    result["cell_edges_m"] = [new_x.tolist(), new_y.tolist(), z.tolist()]
    flips = np.flatnonzero(np.diff(np.r_[False, refined.ravel(), False]))
    result["geometry"]["solid_runs"] = np.c_[flips[::2], flips[1::2] - flips[::2]].tolist()
    result["cell_size_m"] = float(min(np.diff(axis.astype("f")).min() for axis in (new_x, new_y, z)))
    result["source_mesh"]["cell_size_m"] = result["cell_size_m"]
    result["source_mesh"]["raster_fnv1a64"] = fingerprint(refined)
    result["time_step_s"] = case["time_step_s"] / 2
    result["max_fractional_volume_imbalance_per_step"] = case["max_fractional_volume_imbalance_per_step"] / 2
    print("grid", result["grid_cells"], "cells", int(np.prod(result["grid_cells"])), "dt", result["time_step_s"],
          "min cell mm %.2f" % (result["cell_size_m"] * 1e3), "solid cells", int(refined.sum()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run.json whose case is bisected")
    parser.add_argument("out", type=Path, help="bisected case JSON")
    args = parser.parse_args()
    case = json.loads(args.run.read_text())["case"]
    if case["grid_cells"] != [96, 40, 64]:
        raise ValueError("the parent case uses the 96 x 40 x 64 lattice")
    write_case(args.out.parent, args.out.stem, bisect(case))


if __name__ == "__main__":
    main()

"""@entry Refine the Windsor nose and underbody gap on the fixed 96 x 40 x 64 lattice.

Cells are reallocated, not added: the nose and the upper half of the 50 mm underbody gap are split, and
the same number of cells is merged far upstream and above the roof. Every voxel wall keeps its exact volume.
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from windsor_wake_cases import fingerprint, realloc, voxel_runs, write_case


def refine(case, parts='both'):
    x, y, z = (np.asarray(axis) for axis in case["cell_edges_m"])
    nx, ny, nz = case["grid_cells"]
    solid = np.zeros(nx * ny * nz, dtype=bool)
    for start, count in case["geometry"]["solid_runs"]:
        solid[start : start + count] = True
    solid = solid.reshape(nz, ny, nx)

    nose = np.flatnonzero(solid.any((0, 1)))[0]
    # Three cells ahead of and at the nose; cells come from the upstream inflow, more
    # than one metre ahead of the body, where the floor wall law needs no streamwise detail.
    split_x = np.arange(nose - 2, nose + 1)
    if parts == 'underbody':
        split_x = np.array([], dtype=int)
        new_x = x
    else:
        new_x = realloc(x, split_x, np.flatnonzero((x > 0.5) & (x < 3.3)))
    # The two cells under the body floor; the two floor-attached layers stay as they are
    # so the wall-law sampling height is unchanged. Cells come from above the roof.
    split_y = np.array([3, 4])
    if parts == 'nose':
        split_y = np.array([], dtype=int)
        new_y = y
    else:
        new_y = realloc(y, split_y, np.flatnonzero(y > 0.38))
    assert len(new_x) - 1 == nx and len(new_y) - 1 == ny

    parent = lambda old, new: np.searchsorted(old, (new[:-1] + new[1:]) / 2) - 1
    refined = solid.take(parent(y, new_y), axis=1).take(parent(x, new_x), axis=2)
    volume = lambda mask, x, y, z: np.einsum("zyx,z,y,x->", mask, np.diff(z), np.diff(y), np.diff(x))
    np.testing.assert_allclose(volume(refined, new_x, new_y, z), volume(solid, x, y, z), atol=1e-12, rtol=0.0)

    result = copy.deepcopy(case)
    result["cell_edges_m"] = [axis.tolist() for axis in (new_x, new_y, z)]
    result["geometry"]["solid_runs"] = voxel_runs(refined)
    result["cell_size_m"] = float(min(np.diff(axis.astype("f")).min() for axis in (new_x, new_y, z)))
    result["source_mesh"]["cell_size_m"] = result["cell_size_m"]
    result["source_mesh"]["raster_fnv1a64"] = fingerprint(refined)
    print(
        f"split x {len(split_x)} cells, split y {len(split_y)} cells; "
        f"nose cell {np.diff(x)[nose]*1e3:.1f} -> {np.diff(new_x)[np.searchsorted(new_x, x[nose])]*1e3:.1f} mm, "
        f"underbody cell {np.diff(y)[0]*1e3:.1f} -> {np.diff(new_y)[0]*1e3:.1f} mm, "
        f"min cell {result['cell_size_m']*1e3:.2f} mm"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="run.json whose case is refined")
    parser.add_argument("out", type=Path, help="refined case JSON")
    parser.add_argument("--parts", choices=("both", "nose", "underbody"), default="both")
    args = parser.parse_args()
    case = json.loads(args.run.read_text())["case"]
    if case["grid_cells"] != [96, 40, 64]:
        raise ValueError("the Windsor wake case uses the 96 x 40 x 64 lattice")
    write_case(args.out.parent, args.out.stem, refine(case, args.parts))


if __name__ == "__main__":
    main()

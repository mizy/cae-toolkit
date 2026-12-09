"""@entry Generate the Windsor floor/roof repair and tail sensitivity cases."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np


def write_case(root, name, case):
    (root / f"{name}.json").write_text(
        json.dumps(case, separators=(",", ":"), allow_nan=False) + "\n"
    )


def realloc(edges, split, distant):
    """Split selected cells and merge equally many remote cells."""
    count = len(split)
    if count == 0 or len(distant) < count:
        raise ValueError("the case cannot reallocate the requested wake cells")
    remove = distant[np.linspace(0, len(distant) - 1, count).round().astype(int)]
    midpoints = (edges[split] + edges[split + 1]) / 2
    return np.sort(np.r_[np.delete(edges, remove), midpoints]).astype("f").astype(float)


def voxel_runs(solid):
    changes = np.flatnonzero(np.diff(np.r_[False, solid.ravel(), False]))
    return np.c_[changes[::2], changes[1::2] - changes[::2]].tolist()


def fingerprint(mask):
    value = 0xCBF29CE484222325
    for label in mask.astype(np.uint8).ravel():
        value = ((value ^ int(label)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"fnv1a64-{value:016x}"


def wake_grid(case):
    """Refine downstream and at the lateral shear layers, preserving each voxel wall."""
    x, y, z = (np.asarray(axis) for axis in case["cell_edges_m"])
    nx, ny, nz = case["grid_cells"]
    solid = np.zeros(nx * ny * nz, dtype=bool)
    for start, count in case["geometry"]["solid_runs"]:
        solid[start : start + count] = True
    solid = solid.reshape(nz, ny, nx)

    split_x = np.flatnonzero((x[:-1] >= 5.488) & (x[1:] <= 6.27))[::3]
    split_z = np.flatnonzero(
        ((z[:-1] >= .72) & (z[1:] <= .83))
        | ((z[:-1] >= 1.09) & (z[1:] <= 1.20))
    )[::2]
    new_x = realloc(x, split_x, np.flatnonzero((x > 6.29) & (x < 10.96)))
    outer_lateral_edges = np.flatnonzero(((z > 0) & (z < .67)) | ((z > 1.25) & (z < 1.91)))
    new_z = realloc(z, split_z, outer_lateral_edges)

    parent_x = np.searchsorted(x, (new_x[:-1] + new_x[1:]) / 2) - 1
    parent_z = np.searchsorted(z, (new_z[:-1] + new_z[1:]) / 2) - 1
    refined_solid = solid.take(parent_z, axis=0).take(parent_x, axis=2)
    original_volume = np.einsum("zyx,z,y,x->", solid, np.diff(z), np.diff(y), np.diff(x))
    refined_volume = np.einsum("zyx,z,y,x->", refined_solid, np.diff(new_z), np.diff(y), np.diff(new_x))
    np.testing.assert_allclose(refined_volume, original_volume, atol=1e-12, rtol=0.)
    assert list(case["grid_cells"]) == [len(axis) - 1 for axis in (new_x, y, new_z)]

    result = copy.deepcopy(case)
    result["cell_edges_m"] = [axis.tolist() for axis in (new_x, y, new_z)]
    result["geometry"]["solid_runs"] = voxel_runs(refined_solid)
    result["cell_size_m"] = float(min(np.diff(axis.astype("f")).min() for axis in (new_x, y, new_z)))
    result["source_mesh"]["cell_size_m"] = result["cell_size_m"]
    result["source_mesh"]["raster_fnv1a64"] = fingerprint(refined_solid)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roof_case", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    original = json.loads(args.roof_case.read_text())
    if original["grid_cells"] != [96, 40, 64] or original.get("axial_inlet_profile"):
        raise ValueError("use the uniform-inlet Windsor roof-refined case")
    repaired = copy.deepcopy(original)
    repaired["turbulent_wall"] = {"roughness_m": 0.0, "floor_only": True}
    empty = copy.deepcopy(repaired)
    empty.pop("source_mesh")
    empty["geometry"] = {"type": "empty"}
    no_sgs = copy.deepcopy(repaired)
    no_sgs.pop("turbulence")
    stronger_sgs = copy.deepcopy(repaired)
    stronger_sgs["turbulence"]["coefficient"] = .18
    args.out.mkdir(parents=True, exist_ok=True)
    for name, case in [
        ("repaired", repaired), ("empty-repaired", empty),
        ("no-sgs", no_sgs), ("stronger-sgs", stronger_sgs),
        ("wake-refined", wake_grid(repaired)),
    ]:
        write_case(args.out, name, case)


if __name__ == "__main__":
    main()

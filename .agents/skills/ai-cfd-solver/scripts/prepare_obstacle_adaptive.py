"""Augment an archived obstacle trajectory with its original STL geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
from case_data import read_case, write_npz
from prepare_voxels import prepare_voxels


def augment(case_path, mesh_path, spec_path, length_ref_m, output):
    """@entry Add geometry in the trajectory's nondimensional coordinate frame."""
    import pyvista as pv

    if case_path.resolve() == output.resolve():
        raise ValueError("Choose a separate output archive")
    if not np.isfinite(length_ref_m) or length_ref_m <= 0:
        raise ValueError("Expected a positive finite length reference")
    source = json.loads(spec_path.read_text())["source_mesh"]
    fingerprint = 0xCBF29CE484222325
    for byte in mesh_path.read_bytes():
        fingerprint = ((fingerprint ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    if f"fnv1a64-{fingerprint:016x}" != source["source_fnv1a64"]:
        raise ValueError("STL differs from the mesh used by the CFD solver")
    mesh = pv.read(mesh_path).triangulate()
    triangles = mesh.points[mesh.regular_faces].astype(float) * source["scale_to_m"]
    triangles += np.asarray(source["translation_m"])
    bounds = np.stack((triangles.min((0, 1)), triangles.max((0, 1))))
    if len(triangles) != source["triangle_count"] or not np.allclose(
        bounds, source["bounds_m"]
    ):
        raise ValueError("STL transform disagrees with the CFD geometry")
    triangles /= length_ref_m
    bounds /= length_ref_m
    padding = (bounds[1] - bounds[0]).max() / 16
    grid = prepare_voxels(
        triangles, bounds + np.array([[-padding], [padding]]), closed_solid=True
    )
    with np.load(case_path, allow_pickle=False) as archive:
        arrays = dict(archive)
    if arrays.keys() & grid.keys():
        raise ValueError("Expected a trajectory without an existing geometry grid")
    write_npz(output, validator=read_case, **arrays, **grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length-ref-m", type=float, required=True)
    args = parser.parse_args()
    augment(args.case, args.mesh, args.spec, args.length_ref_m, args.output)

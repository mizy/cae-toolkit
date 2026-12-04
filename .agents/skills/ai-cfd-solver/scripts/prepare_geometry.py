"""@entry Assemble a CFD case from triangulated boundary patches and sampled observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from case_data import read_case, write_npz
from prepare_voxels import prepare_voxels


def prepare(spec_path, observations, output):
    import pyvista as pv

    spec = json.loads(spec_path.read_text())
    length = float(spec["length_ref_m"])
    if not np.isfinite(length) or length <= 0:
        raise ValueError("length_ref_m must be positive")
    data = {k: [] for k in ("boundary_xyz", "normals", "areas", "tags", "load_mask")}
    patch_ids = []
    patch_names = []
    source_triangles = []
    for index, patch in enumerate(spec["patches"]):
        mesh = pv.read(spec_path.parent / patch["file"])
        if not isinstance(mesh, pv.PolyData):
            raise TypeError("Supply a surface mesh per boundary patch")
        mesh = mesh.triangulate()
        if not mesh.is_all_triangles:
            raise ValueError(
                "Patch must contain only triangle faces after triangulation"
            )
        unit_m = float(patch["mesh_unit_m"])
        if not np.isfinite(unit_m) or unit_m <= 0:
            raise ValueError("mesh_unit_m must be positive")
        tri = np.asarray(mesh.points, dtype=float)[mesh.regular_faces] * (
            unit_m / length
        )
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        twice_area = np.linalg.norm(cross, axis=1)
        valid = twice_area > 0
        if not np.isfinite(tri).all() or not valid.any():
            raise ValueError("Empty or nonfinite boundary patch")
        if not valid.all():
            tri, cross, twice_area = tri[valid], cross[valid], twice_area[valid]
        if patch.get("geometry_surface", patch["tag"] in (0, 1)):
            source_triangles.append(tri)
        normal = cross / twice_area[:, None]
        data["normals"].append(
            -normal if patch.get("reverse_normals", False) else normal
        )
        data["boundary_xyz"].append(tri.mean(axis=1))
        data["areas"].append(twice_area / 2)
        data["tags"].append(np.full(len(tri), patch["tag"]))
        data["load_mask"].append(np.full(len(tri), patch["load_surface"]))
        patch_names.append(patch.get("name", f"patch-{index}"))
        patch_ids.append(np.full(len(tri), index))
    if not data["areas"]:
        raise ValueError("At least one boundary patch is required")
    arrays = {k: np.concatenate(v) for k, v in data.items()}
    arrays.update(
        schema="ai-cfd-case-v1",
        patch_ids=np.concatenate(patch_ids),
        patch_names=patch_names,
        bounds=np.asarray(spec["bounds_m"]) / length,
        conditions=spec["conditions"],
        reference=spec["reference"],
    )
    options = dict(spec.get("geometry_grid", {}))
    if source_triangles:
        geometry = np.concatenate(source_triangles)
        grid_bounds = options.pop("bounds", None)
        if grid_bounds is None:
            low, high = geometry.min(axis=(0, 1)), geometry.max(axis=(0, 1))
            # The geometry frame is independent of the outer fluid-domain box.
            padding = (high - low).max() / 16
            grid_bounds = np.stack((low - padding, high + padding))
        arrays.update(prepare_voxels(geometry, grid_bounds, **options))
    elif "geometry_grid" in spec:
        raise ValueError("Select a physical geometry_surface to prepare its voxel grid")
    # Observation coordinates and physical channels already use the case reference scales.
    with np.load(observations, allow_pickle=False) as raw:
        if set(raw.files) & arrays.keys():
            raise ValueError(
                "Observation archive contains geometry or reference overrides"
            )
        arrays.update({k: raw[k] for k in raw.files})
    write_npz(output, validator=read_case, **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("observations", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.spec, args.observations, args.output)


if __name__ == "__main__":
    main()

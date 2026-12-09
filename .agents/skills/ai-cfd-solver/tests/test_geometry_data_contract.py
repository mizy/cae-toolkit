"""Regression tests for the AI CFD native geometry contract."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from adaptive_geometry import GeometryGrid
from case_data import read_case, write_npz
from prepare_voxels import prepare_voxels


def test_geometry_grid_round_trip(tmp_path):
    triangle = np.array(
        [
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
        ]
    )
    voxels = prepare_voxels(
        triangle,
        np.array([[-0.2, -0.2, -0.2], [1.2, 1.2, 0.2]]),
        coarse_size=0.5,
        ratio=2,
    )
    path = tmp_path / "case.npz"
    write_npz(
        path,
        validator=read_case,
        schema="ai-cfd-case-v1",
        bounds=np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        boundary_xyz=np.array([[0.5, 0.5, 0.0]]),
        normals=np.array([[0.0, 0.0, 1.0]]),
        tags=np.array([0]),
        areas=np.array([1.0]),
        load_mask=np.array([True]),
        conditions=np.array([0.0, 1.0, 0.0, 0.0, 0.0]),
        reference=np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        initial_uniform=np.zeros(4),
        times=np.array([0.0, 1.0]),
        controls=np.zeros((1, 5)),
        **voxels,
    )
    case = read_case(path)
    grid = case["voxel_grid"]
    assert isinstance(grid, GeometryGrid)
    assert grid.ratio == 2
    assert grid.parents.numel() == len(voxels["voxel_parents"])
    np.testing.assert_array_equal(grid.coarse, voxels["voxel_coarse"])

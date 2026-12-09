"""The portable model must match the normal field API, and rejected feedback must stay out."""

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from case_data import create_channel, read_case
from latent_solver import LatentSolver
from mac.steady import Decoder, Encoder, read_sample


def test_export_uses_the_same_conditioned_latent_state_and_field(tmp_path):
    path = tmp_path / "case.npz"
    create_channel(path)
    case = read_case(path)
    torch.manual_seed(31)
    model = LatentSolver(width=12, side=4, heads=3, layers=2).eval()
    case["conditions"][1:] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    # MAC's normalized lattice has its origin at the lower corner of the domain.
    shift = case["bounds"][0].clone()
    for key in ("bounds", "boundary_xyz", "volume_xyz"):
        case[key] = case[key] - shift
    with torch.inference_mode():
        bound = model.bind(case)
        frame = bound.start(torch.zeros(4)).step(
            0.5, case["conditions"].new_tensor([1, 0, 0, 0, 0])
        )
        top = case["bounds"][1]
        state = Encoder(model)(model.surface_grid(case), top, case["conditions"])
        torch.testing.assert_close(state[0], frame.z)
        xyz = case["volume_xyz"][::7]
        actual = Decoder(model)(*state, top, xyz, bound.boundary.at(xyz))
        torch.testing.assert_close(actual, bound.query(frame.z, xyz, "volume"))


def test_failed_and_wrong_partition_samples_rejected_before_opening_labels(tmp_path):
    row = {"name": "body", "maskHash": "geometry", "family": "body", "split": "train"}
    directory = tmp_path / "body"
    directory.mkdir()
    path = directory / "sample.json"
    for status, split in [("failed", "train"), ("passed", "test")]:
        path.write_text(json.dumps({**row, "status": status, "split": split}))
        with pytest.raises(ValueError, match="Unaccepted or mismatched"):
            read_sample(tmp_path, row, 6)


def test_external_freestream_anchors_velocity_at_the_physical_boundary():
    model = LatentSolver(width=12, side=4, heads=3, layers=1, external_freestream=True).eval()
    top = torch.tensor([1.5, 1.0, 1.0])
    xyz = torch.tensor([[0.5, 1.0, 0.5], [0.5, 0.5, 0.5]])
    detail = torch.zeros(2, model.detail_width)
    detail[1, -1] = 0.5
    with torch.inference_mode():
        model.velocity.weight.zero_()
        model.velocity.bias.fill_(0.25)
        state = Encoder(model)(torch.zeros(4**3, model.surface_width), top,
                               torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0]))
        values = Decoder(model)(*state, top, xyz, detail)
    torch.testing.assert_close(values[:, :3], torch.tensor([[1.0, 0.0, 0.0], [1.25, 0.25, 0.25]]))


def test_browser_boundary_features_match_native_surface_quadrature(tmp_path):
    import subprocess

    import numpy as np
    from import_voxel_series import faces

    cfg = {
        "grid_cells": [6, 4, 4],
        "geometry": {"type": "voxel_body", "solid_runs": [[8, 2], [32, 1], [80, 1]]},
        "span": "full",
        "inlet": "uniform",
        "wall": "slip",
        "density_kg_m3": 1.3,
        "outlet_pressure_pa": 1.0,
        "inlet_speed_m_s": 0.02,
        "cell_size_m": 0.01,
        "kinematic_viscosity_m2_s": 0.002,
    }
    source = tmp_path / "case.json"
    source.write_text(json.dumps(cfg))
    script = Path(__file__).resolve().parents[1] / "scripts/mac/inputs.mjs"
    subprocess.run(["node", str(script), str(source), str(tmp_path), "4"], check=True)
    mask = np.zeros(96, bool)
    for i, n in cfg["geometry"]["solid_runs"]:
        mask[i : i + n] = True
    spacing = np.repeat(0.25, 3)
    xyz, normals, areas, tags = faces(
        mask.reshape(cfg["grid_cells"], order="F"), np.zeros(3), spacing, 4
    )
    case = {
        "bounds": torch.tensor([[0.0, 0.0, 0.0], [1.5, 1.0, 1.0]]),
        "boundary_xyz": torch.tensor(xyz).float(),
        "normals": torch.tensor(normals).float(),
        "areas": torch.tensor(areas).float(),
        "tags": torch.tensor(tags),
    }
    model = LatentSolver(width=12, side=4, heads=3, layers=1)
    native = model.surface_grid(case).detach().numpy()
    np.testing.assert_allclose(
        native, np.fromfile(tmp_path / "surface.bin", "<f4").reshape(-1, 10), atol=2e-6
    )

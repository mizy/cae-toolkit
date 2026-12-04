"""Raw STL assembly, batched static readout and missing-label regressions."""

import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coefficient_pretrain import load_surfaces, masked_loss, predict_batch
from latent_solver import LatentSolver
from prepare_coefficient_meshes import prepare_geometry


def test_mirrored_stl_static_readout_and_mask(tmp_path):
    # A native half-surface with a known area, in millimetres, mirrored across y=0.
    mesh = tmp_path / "half.stl"
    mesh.write_bytes(
        bytes(80) + struct.pack("<I12fH", 1, 0, 0, 1, -1, 1, 0, 1, 1, 0, -1, 2, 0, 0)
    )
    prepare_geometry(("half", [(mesh, True)], "-x", "+z", 0.0, 0.001, 64, tmp_path))
    with np.load(tmp_path / "half.npz") as surface:
        np.testing.assert_allclose(surface["length_m"], 0.002)
        np.testing.assert_allclose(surface["extents"], [1, 2, 0])
        np.testing.assert_allclose(surface["areas"].sum(), 0.5)
        assert np.any(surface["xyz"][:, 1] < 0) and np.any(surface["xyz"][:, 1] > 0)
        np.testing.assert_allclose(surface["normals"][:, 2], 1)
    c = {
        "case_id": "a",
        "scene": "2",
        "geometry_hash": "half",
        "conditions": {"alpha_deg": 0, "beta_deg": 0, "re_body": 20},
        "targets": [1.0, None],
    }
    second = dict(c, conditions={**c["conditions"], "alpha_deg": 15})
    model = LatentSolver(width=12, side=4, heads=3, layers=2)
    pool = load_surfaces([c, second], tmp_path, model)
    ids = torch.arange(2)
    result = predict_batch(model, pool, ids)
    for i in ids:
        torch.testing.assert_close(result[i], predict_batch(model, pool, i[None])[0])
    assert not torch.allclose(result[0], result[1])
    # The ordinary single-field load query uses the same learnt decoder.
    arrays, _, conditions, reference, labels = pool
    samples, bounds, xyz, normals, areas, _, _ = [a[0] for a in arrays]
    field = model.bind_surface(
        samples, bounds, conditions[0], xyz, normals, areas, reference[0]
    )
    torch.testing.assert_close(field.coefficients(field.static_state()), result[0])
    loss = masked_loss(result, labels, torch.ones(2))
    loss.backward()
    assert model.load_head[-1].weight.grad[1].abs().sum() == 0
    assert model.geometry[0].weight.grad.abs().sum() > 0
    assert model.blocks[0].local.in_proj_weight.grad.abs().sum() > 0
    for module in (
        model.controls,
        model.rate,
        model.velocity,
        model.pressure,
        model.shear,
    ):
        assert all(p.grad is None for p in module.parameters())


def test_train_export_with_missing_channel_and_finetune(tmp_path, monkeypatch):
    import csv
    import hashlib
    import json

    from ai_cfd import main as trajectory_cli
    from coefficient_pretrain import main as static_cli

    records = []
    for index, (split, lift) in enumerate(
        (("train", None), ("train", None), ("val", None), ("test", 0.8))
    ):
        key = str(index)
        xyz = np.array([[0.0, 0.0, 0.0], [0.1 * (index + 1), 0.0, 0.0]], dtype="f4")
        np.savez(
            tmp_path / (key + ".npz"),
            xyz=xyz,
            normals=np.array([[0.0, 0.0, 1.0]] * 2, dtype="f4"),
            areas=np.ones(2, dtype="f4"),
            bounds=np.array([[-1.0] * 3, [1.0] * 3], dtype="f4"),
            length_m=1.0,
        )
        records.append(
            {
                "case_id": key,
                "source": "fixture",
                "scene": "2",
                "geometry_hash": key,
                "split": split,
                "conditions": {"alpha_deg": 0, "beta_deg": 0, "re_body": 100.0},
                "targets": [0.1 + 0.02 * index, lift],
            }
        )
    manifest = tmp_path / "records.json"
    manifest.write_text(json.dumps({"target_names": ["cd", "cl"], "cases": records}))
    (tmp_path / "source.json").write_text(
        json.dumps(
            {"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
        )
    )
    out = tmp_path / "fit"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pretrain",
            "train",
            str(manifest),
            "--meshes",
            str(tmp_path),
            "--output",
            str(out),
            "--domain-bounds",
            "-1",
            "-1",
            "-1",
            "4",
            "1",
            "1",
            "--epochs",
            "1",
            "--threads",
            "1",
        ],
    )
    static_cli()
    assert torch.load(out / "best.pt", weights_only=True)["domain_bounds"] == [
        -1,
        -1,
        -1,
        4,
        1,
        1,
    ]
    assert (
        json.loads((out / "report.json").read_text())["splits"]["test"]["model"]["cl"][
            "count"
        ]
        == 0
    )
    with (out / "predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert all(r["cl_pred"] == "" for r in rows)
    case = tmp_path / "channel.npz"
    monkeypatch.setattr(sys, "argv", ["ai_cfd", "channel", str(case)])
    trajectory_cli()
    transfer = tmp_path / "transfer.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai_cfd",
            "train",
            str(case),
            "--init-checkpoint",
            str(out / "best.pt"),
            "--checkpoint",
            str(transfer),
            "--side",
            "6",
            "--epochs",
            "1",
        ],
    )
    trajectory_cli()
    ck = torch.load(transfer, weights_only=True)
    assert ck["format"] == "ai-cfd-model-v2" and ck["config"]["width"] == 24
    assert ck["state"]["grid"].shape == (6**3, 3)
    assert ck["supervised"]["volume"].all()


def test_epoch_draws_resample_native_triangles_without_changing_validation(tmp_path):
    import json

    from coefficient_pretrain import SurfaceDraws
    from prepare_coefficient_meshes import geometry_draws, write_surface

    mesh = tmp_path / "plate.stl"
    mesh.write_bytes(
        bytes(80) + struct.pack("<I12fH", 1, 0, 0, 1, -1, 1, 0, 1, 1, 0, -1, 2, 0, 0)
    )
    offsets = (10000, 10010)
    records = []
    epoch_arrays = []
    for split in ("train", "val"):
        key = split
        job = (key, [(mesh, True)], "-x", "+z", 0.0, 1.0, 32, tmp_path)
        zero, *others = geometry_draws(job, (0, *offsets))
        write_surface(tmp_path / (key + ".npz"), zero)
        records.append(
            {
                "case_id": key,
                "geometry_hash": key,
                "split": split,
                "source": "demo",
                "scene": "2",
                "conditions": {"alpha_deg": 0, "beta_deg": 0, "re_body": 100},
                "targets": [0.2, None],
            }
        )
        if split == "train":
            epoch_arrays = [
                np.concatenate((s["xyz"], s["normals"]), axis=1) for s in others
            ]
            assert not np.array_equal(epoch_arrays[0], epoch_arrays[1])
    np.save(tmp_path / "training.npy", np.stack(epoch_arrays)[:, None])
    (tmp_path / "source.json").write_text(
        json.dumps(
            {
                "geometry_keys": {"training": ["train"]},
                "seed_offsets": {"training": offsets},
            }
        )
    )
    model = LatentSolver(side=4, width=12, heads=3)
    nominal = load_surfaces(records, tmp_path, model)
    original = tuple(t.clone() for t in nominal[0])
    draws = SurfaceDraws(records, tmp_path, nominal, "training")
    for i in range(2):
        arrays = draws.select(model, i)[0]
        points = torch.tensor(epoch_arrays[i][:, :3])
        normals = torch.tensor(epoch_arrays[i][:, 3:])
        ids, weights = model.stencil(points, arrays[1][0])
        grid = model.surface_grid(
            {
                "boundary_xyz": points,
                "bounds": arrays[1][0],
                "normals": normals,
                "areas": arrays[4][0],
                "tags": torch.zeros(len(points), dtype=torch.long),
            }
        )
        for index, expected in (
            (0, grid),
            (2, points),
            (3, normals),
            (5, ids),
            (6, weights),
        ):
            torch.testing.assert_close(arrays[index][0], expected)
        for base, prior, changed in zip(nominal[0], original, arrays, strict=True):
            torch.testing.assert_close(prior, base)
            torch.testing.assert_close(prior[1], changed[1])

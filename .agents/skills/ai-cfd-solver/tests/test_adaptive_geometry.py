"""Regressions for geometry-only memory, native mesh refinement and downstream readers."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from adaptive_geometry import GeometryEncoder, GeometryGrid
from ai_cfd import case_training_loss, main, rollout
from case_data import create_channel, read_case, write_npz
from latent_solver import LatentSolver
from mac.steady import Decoder, encode_state
from mac.steady_geometry import SteadyGeometryEncoder
from prepare_voxels import prepare_voxels

BOUNDS = [[0, 0, 0], [1, 1, 0.25]]


def plate(lo, hi, z=0.13):
    corners = np.array([[lo, 0, z], [hi, 0, z], [hi, 1, z], [lo, 1, z]])
    return corners[[[0, 1, 2], [0, 2, 3]]]


def voxelize(tri, tolerance=0.018):
    return prepare_voxels(tri, BOUNDS, coarse_size=0.25, ratio=4, tolerance=tolerance)


def test_flat_panel_stays_coarse_while_only_coplanar_slot_refines():
    full = voxelize(plate(0, 1))
    assert full["voxel_fine"].shape == (0, 64, 13)
    assert full["voxel_coarse"][:, 1].sum() == 16
    # Both endpoints are between coarse grid lines. All coarse cells still hit.
    slit = np.concatenate([plate(0, 0.28), plate(0.34, 1)])
    g = voxelize(slit)
    np.testing.assert_array_equal(g["voxel_parents"], [4, 5, 6, 7])
    np.testing.assert_array_equal(g["voxel_coarse"][:, 1], full["voxel_coarse"][:, 1])
    assert (g["voxel_fine"][:, :, [2, 3]] == 0).all()  # Unknown on an open panel.
    # Same surface with different winding, duplication and no vertex connectivity.
    soup = voxelize(np.concatenate((slit[:, ::-1], slit[:1])))
    for k in g:
        np.testing.assert_allclose(g[k], soup[k], atol=1e-6)
    assert len(voxelize(slit, tolerance=0.1)["voxel_parents"]) == 0


def test_trusted_sign_and_surface_box_hit():
    import pyvista as pv
    from prepare_voxels import TriangleSurface

    cube = pv.Cube().triangulate()
    closed = TriangleSurface(cube.points[cube.regular_faces], True)
    vals = closed.features(np.array([[0.0, 0, 0], [0.64, 0, 0]]), 0.2)[0]
    np.testing.assert_array_equal(vals[:, 2:4], [[-1, 1], [1, 1]])
    with pytest.raises(ValueError, match="closed manifold"):
        TriangleSurface(plate(0, 1), True)
    # Plane x+y+z=2.6 grazes the unit-halfwidth cube at a corner.
    # Its triangle can have a bounding box overlapping a cell but miss that cell.
    tri = np.array([[[2.6, 0, 0], [0, 2.6, 0], [0, 0, 2.6]]])
    values = TriangleSurface(tri, False).features(
        np.array([[0.0, 0, 0], [-0.17, -0.17, -0.17]]), 2
    )[0]
    np.testing.assert_array_equal(values[:, 1], [1, 0])


def test_shifted_windows_child_summary_and_coordinate_lookup():
    torch.set_num_threads(1)
    torch.manual_seed(84)
    raw = voxelize(np.concatenate([plate(0, 0.28), plate(0.34, 1)]))
    grid = GeometryGrid.from_archive(raw)
    encoder = GeometryEncoder(12, 3).eval()
    code = encoder(grid)
    assert code.child_row.tolist() == [-1] * 4 + [0, 1, 2, 3] + [-1] * 8
    flat = torch.tensor([[0.175, 0.11, 0.125]])
    detail = torch.tensor([[0.28125, 0.03125, 0.03125]])
    torch.testing.assert_close(code.at(flat)[0], code.coarse[0])
    torch.testing.assert_close(code.at(detail)[0], code.coarse[4] + code.fine[0, 0])
    assert code.at(torch.tensor([[2.0, 0, 0]])).abs().sum() == 0
    # An actual child contributes to the adjacent parent across a shifted window.
    grid.fine.requires_grad_()
    code = encoder(grid)
    code.fine[1, 0].sum().backward()
    assert grid.fine.grad[0].abs().sum() > 0
    assert grid.fine.grad[3].abs().sum() == 0
    # A field-only location on the coarse path trains the summary via global attention.
    encoder.zero_grad()
    encoder(grid).at(flat).sum().backward()
    assert encoder.hint.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="Invalid adaptive"):
        GeometryGrid.from_archive(
            {**raw, "voxel_parents": raw["voxel_parents"][::-1].copy()}
        )


def test_steady_attention_warm_start_and_fine_geometry_gradient():
    torch.set_num_threads(1)
    torch.manual_seed(21)
    grid = GeometryGrid.from_archive(voxelize(np.concatenate((
        plate(.12, .87, z=.07), plate(.12, .87, z=.17),
    ))))
    assert grid.parents.numel() > 0
    model = LatentSolver(width=12, heads=3, side=4, layers=2)
    encoder = SteadyGeometryEncoder(latent_width=12, geometry_width=12, heads=3)
    decoder = Decoder(model)
    bounds = torch.tensor(BOUNDS, dtype=torch.float32)
    upper = bounds[1]
    surface = torch.zeros(4**3, 10)
    conditions = torch.tensor([1., 1., 0., 0., 0.])
    xyz = torch.tensor([[.3, .3, .12], [.4, .7, .13]])
    detail = torch.zeros(len(xyz), 13)
    old = encode_state(model, surface, upper, conditions, conditions)
    offset = encoder(grid, model, bounds)
    new = encode_state(model, surface, upper, conditions, conditions, geometry_offset=offset)
    torch.testing.assert_close(old[0], new[0], atol=0., rtol=0.)

    decoder(*new, upper, xyz, detail).square().mean().backward()
    assert encoder.projection.weight.grad.norm() > 0
    with torch.no_grad():
        encoder.projection.weight -= .1 * encoder.projection.weight.grad
    encoder.zero_grad()
    offset = encoder(grid, model, bounds)
    new = encode_state(model, surface, upper, conditions, conditions, geometry_offset=offset)
    assert new[0].shape == (4**3, 12)
    decoder(*new, upper, xyz, detail).square().mean().backward()
    assert encoder.encoder.local.self_attn.in_proj_weight.grad.norm() > 0
    assert encoder.encoder.global_block.self_attn.in_proj_weight.grad.norm() > 0


def test_higher_refinement_keeps_attention_windows_local():
    torch.set_num_threads(1)
    slit = np.concatenate([plate(0, 0.28), plate(0.34, 1)])
    grid = GeometryGrid.from_archive(
        prepare_voxels(slit, BOUNDS, coarse_size=0.25, ratio=8, tolerance=0.018)
    )
    encoder = GeometryEncoder(12, 3)
    window_sizes = []
    for layer in (encoder.local, encoder.shifted):
        layer.register_forward_pre_hook(
            lambda module, args: window_sizes.append(args[0].shape[1])
        )
    code = encoder(grid)
    assert code.fine.shape == (4, 512, 12)
    assert window_sizes == [64, 64]
    code.fine.sum().backward()
    assert encoder.fine_embed.weight.grad.abs().sum() > 0


def test_model_binds_reusable_geometry_and_trains_field_and_loads(tmp_path):
    torch.manual_seed(9)
    torch.set_num_threads(1)
    raw = voxelize(np.concatenate([plate(0, 0.28), plate(0.34, 1)]))
    path = tmp_path / "case.npz"
    create_channel(path)
    with np.load(path) as archive:
        arrays = dict(archive)
    write_npz(path, **arrays, **raw)
    case = read_case(path)
    model = LatentSolver(width=12, heads=3, side=4, adaptive_geometry=True)
    code = model.geometry_encoder(case["voxel_grid"])
    first = model.bind(case, geometry_code=code)
    other = model.bind(
        {**case, "conditions": case["conditions"] + 0.5}, geometry_code=code
    )
    assert other.geometry_code is first.geometry_code
    assert not torch.equal(first.a, other.a)
    f = first.start([1, 0, 0, 0])
    later = f.step(0.1, case["controls"][0])
    assert later.network.geometry_code is code
    assert (
        torch.isfinite(later(0.3, 0.2, 0.13, "Cp"))
        and torch.isfinite(later.loads()).all()
    )
    loss = case_training_loss(model, case, 12)
    loss.backward()
    for layer in (
        model.geometry_encoder.fine_embed,
        model.geometry_encoder.hint,
        model.geometry_encoder.coarse_embed,
        model.geometry_reader.query,
        model.load_head[-1],
        model.velocity,
    ):
        assert layer.weight.grad is not None and layer.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="prepared from source triangles"):
        model.bind({**case, "voxel_grid": None})


def test_activation_checkpoint_gradients_and_cli_reload_match(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(81)
    source = tmp_path / "channel.npz"
    create_channel(source)
    with np.load(source) as archive:
        arrays = dict(archive)
    raw = voxelize(np.concatenate([plate(0, 0.28), plate(0.34, 1)]))
    write_npz(source, **arrays, **raw)
    case = read_case(source)
    model = LatentSolver(width=12, heads=3, side=4, adaptive_geometry=True)
    # Make backward recomputation exercise RNG preservation.
    model.geometry_reader.cross_attention.dropout = 0.2

    losses = []
    gradients = []
    rng_states = []
    predictions = []
    for checkpoint_steps in (False, True):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(82)
        loss = case_training_loss(model, case, 12, checkpoint_steps=checkpoint_steps)
        loss.backward()
        losses.append(loss.detach())
        gradients.append({name: p.grad for name, p in model.named_parameters()})
        rng_states.append(torch.get_rng_state())

        checkpoint_path = tmp_path / f"model-{checkpoint_steps}.pt"
        args = [
            "ai_cfd",
            "train",
            str(source),
            "--checkpoint",
            str(checkpoint_path),
            "--side",
            "4",
            "--width",
            "12",
            "--heads",
            "3",
            "--samples",
            "12",
            "--epochs",
            "1",
            "--geometry",
            "adaptive",
        ]
        if checkpoint_steps:
            args.append("--checkpoint-steps")
        monkeypatch.setattr(sys, "argv", args)
        main()
        payload = torch.load(checkpoint_path, weights_only=True)
        assert payload["training_options"]["checkpoint_steps"] is checkpoint_steps
        loaded = LatentSolver.from_checkpoint(checkpoint_path)
        points = {k: case[k + "_xyz"][:3] for k in ("volume", "wall")}
        with torch.inference_mode():
            predictions.append(rollout(loaded, case, points, (1, 3), 3))

    torch.testing.assert_close(*losses)
    torch.testing.assert_close(*gradients)
    assert gradients[1]["geometry_reader.query.weight"].abs().sum() > 0
    assert gradients[1]["geometry_encoder.fine_embed.weight"].abs().sum() > 0
    torch.testing.assert_close(*rng_states)
    torch.testing.assert_close(*predictions)


def test_shared_frame_keeps_fixed_part_in_place(tmp_path):
    from prepare_coefficient_meshes import assemble_surface

    base = (
        np.array([[0.0, 0, 0], [1, 0, 0]]),
        np.array([[0.0, 0, 1], [0, 0, 1]]),
        np.array([[0.0, 0, 0], [1.0, 0, 0]]),
        1.0,
    )
    extra = (base[0] + [1, 0, 0], base[1], base[2] + [1, 0, 0], 1.0)
    settings = {"frame_origin_m": [0, 0, 0], "frame_length_m": 1.0}
    a = assemble_surface([(base, False)], "-x", "+z", 0.0, 1.0, 2, 0, settings)
    b = assemble_surface(
        [(base, False), (extra, False)], "-x", "+z", 0.0, 1.0, 2, 0, settings
    )
    assert a["length_m"] == b["length_m"] == 1
    np.testing.assert_equal(a["frame_origin_m"], b["frame_origin_m"])
    assert b["extents"][0] == 2 * a["extents"][0]


def test_ragged_static_batch_and_resampled_load_quadrature(tmp_path):
    from coefficient_pretrain import load_surfaces, predict_batch
    from prepare_coefficient_meshes import write_surface

    torch.manual_seed(3)
    torch.set_num_threads(1)
    rows = []
    for name, tri in (
        ("door", plate(0, 1)),
        ("wheel", np.concatenate([plate(0, 0.28), plate(0.34, 1)])),
    ):
        points = np.array([[0.1, 0.2, 0.13], [0.7, 0.6, 0.13]], dtype="f4")
        cache = {
            **voxelize(tri),
            "xyz": points,
            "normals": np.array([[0.0, 0.0, 1.0]] * 2, dtype="f4"),
            "areas": np.ones(2, dtype="f4"),
            "bounds": np.array(BOUNDS, dtype="f4"),
            "length_m": 1.0,
        }
        write_surface(tmp_path / (name + ".npz"), cache)
        rows.append(
            {
                "case_id": name,
                "scene": "2",
                "geometry_hash": name,
                "conditions": {"alpha_deg": 0, "beta_deg": 0, "re_body": 100},
                "targets": [0.3, None],
            }
        )
    model = LatentSolver(width=12, heads=3, side=4, adaptive_geometry=True).eval()
    pool = load_surfaces(rows, tmp_path, model)
    ids = torch.arange(2)
    both = predict_batch(model, pool, ids)
    for index in ids:
        torch.testing.assert_close(
            both[index], predict_batch(model, pool, index[None])[0]
        )
    with torch.no_grad():
        # An epoch-specific surface scatter is not a substitute for the native shape.
        pool[0][0].add_(1)
        torch.testing.assert_close(both, predict_batch(model, pool, ids))
    both.sum().backward()
    assert model.geometry_encoder.hint.weight.grad.abs().sum() > 0


def test_surface_hit_when_nearest_point_is_outside_voxel():
    from prepare_voxels import TriangleSurface

    tri = np.array([[[0.0, 0.0, 0.0], [1.0, 0.2, 0.0], [0.2, 1.0, 0.8]]])
    surface = TriangleSurface(tri, False)
    xyz = np.array([[0.01, 0.42, 0.14], [0.16, 0.42, 0.51]])
    distance, near, _ = surface.nearest(xyz)
    assert np.all(np.max(abs(near - xyz), axis=1) > 0.1) and np.all(
        distance < np.sqrt(3) * 0.1
    )
    np.testing.assert_equal(surface.features(xyz, 0.2)[0][:, 1], [0, 1])


def test_packed_geometry_matches_single_mesh_gradients_and_duplicate_cases():
    from adaptive_geometry import GeometryReader
    from batched_geometry import encode_batch, layout
    from latent_solver import read_geometry

    torch.manual_seed(53)
    torch.set_num_threads(1)
    flat = GeometryGrid.from_archive(voxelize(plate(0, 1)))
    slit = np.concatenate([plate(0, 0.28), plate(0.34, 1)])
    detail = GeometryGrid.from_archive(
        prepare_voxels(slit, [[0, 0, 0], [1.25, 1, 0.25]], coarse_size=0.25, ratio=4)
    )
    grids = [flat, detail]
    rows = torch.tensor([1, 0, 1])
    xyz = torch.rand(3, 28, 3) * torch.tensor([1.1, 1.0, 0.25])
    state = torch.randn(3, 8, 12)
    encoder, reader = GeometryEncoder(12, 3), GeometryReader(12, 3)
    variables = list(encoder.parameters()) + list(reader.parameters())

    def observe(code):
        pred = torch.cat((read_geometry(code, xyz, True), reader(state, code)), dim=1)
        grads = torch.autograd.grad(pred.square().mean(), variables)
        return pred, grads

    individual = [encoder(g) for g in grids]
    baseline, grads = observe(tuple(individual[i] for i in rows))
    batched, packed_grads = observe(
        encode_batch(encoder, grids, [layout(g) for g in grids], rows)
    )
    torch.testing.assert_close(batched, baseline, atol=3e-6, rtol=1e-5)
    for a, b in zip(grads, packed_grads, strict=True):
        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)

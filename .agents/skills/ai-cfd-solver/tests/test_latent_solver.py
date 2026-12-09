"""Regressions for latent recurrence, case conditioning, coordinate and label isolation."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ai_cfd import case_training_loss, rollout, targets_for_window
from case_data import create_channel, read_case, validate
from latent_solver import LatentSolver, time_weights
from observed_flow import observation_scope


@pytest.fixture
def example(tmp_path):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    path = tmp_path / "channel.npz"
    create_channel(path)
    return read_case(path), LatentSolver(width=12, heads=3, side=4, layers=2)


def test_state_query_and_recurrence(example):
    c, net = example
    field = net.bind(c)
    initial = field.initialize(c["initial_xyz"], c["initial_values"])
    preserved = initial.clone()
    next_state = field.step(initial, c["controls"][0], c["times"][1])
    assert initial.shape == (4**3, 12)
    assert not torch.equal(initial, next_state)
    torch.testing.assert_close(initial, preserved)
    points = c["volume_xyz"][:17]
    values = field.query(next_state, points, "volume")
    torch.testing.assert_close(
        values[[5, 3]], field.query(next_state, points[[5, 3]], "volume")
    )
    pressure = field.query(next_state, points, "wall")[:, 0]
    torch.testing.assert_close(pressure, values[:, -1])
    other = field.step(initial, c["controls"][0] + 1, c["times"][1])
    assert not torch.equal(other, next_state)
    with pytest.raises(ValueError, match="outside"):
        field.query(initial, c["bounds"][1:] + 1, "volume")
    with pytest.raises(ValueError, match="positive dt"):
        field.step(initial, c["controls"][0], 0)


def test_local_attention_prior_and_refinement_change_the_same_latent_state(example):
    case, net = example
    field = net.bind(case)
    initial = field.initialize(case["initial_xyz"], case["initial_values"])
    args = (initial, case["controls"][0], case["times"][1])
    windows = (net.side // 2) ** 3
    baseline = field.step(*args)
    same = field.step(*args, local_attention_bias=torch.zeros(windows, 8, 8))
    torch.testing.assert_close(same, baseline)

    bias = (1 - torch.eye(8)).mul(-1e4).expand(windows, -1, -1)
    masked = field.step(*args, local_attention_bias=bias)
    refined = field.step(*args, local_attention_bias=bias, refine_features=lambda z: z * .5)
    assert not torch.allclose(masked, baseline)
    assert not torch.allclose(refined, masked)
    assert refined.shape == initial.shape


def test_stream_does_not_read_future_labels_or_future_controls(example):
    c, net = example
    points = {k: c[k + "_xyz"][:4] for k in ("volume", "wall")}
    with torch.no_grad():
        result = rollout(net, c, points, (0, 2), 3)
        altered = dict(c)
        for key in ("volume", "wall", "coefficients"):
            del altered[key]
        prediction = rollout(net, altered, points, (0, 2), 1)
        for key in result:
            torch.testing.assert_close(result[key], prediction[key])
        altered["controls"] = c["controls"].clone()
        altered["controls"][3:] += 2
        changed = rollout(net, altered, points, (0, 2), 2)
        torch.testing.assert_close(result["volume"][:4], changed["volume"][:4])
        torch.testing.assert_close(result["mean_wall"], changed["mean_wall"])
        assert not torch.equal(changed["volume"][4:], result["volume"][4:])


def test_observed_flow_checkpoint_uses_previous_state_and_queries_coordinates(example, tmp_path):
    case, _ = example
    case = {**case, "controls": case["controls"][:1].expand_as(case["controls"]).clone()}
    model = LatentSolver(width=12, heads=3, side=4, observed_flow={
        "rank": 2, "centers": 3, "scope": observation_scope(case),
    })
    with torch.no_grad():
        observed = model.observed_flow
        observed.basis[:, :2].copy_(torch.eye(2))
        observed.control.copy_(case["controls"][0])
        observed.update.weight.zero_()
        observed.update.bias.copy_(torch.tensor([.3, -.1]))
    flags = {kind: torch.ones(size, dtype=torch.bool) for kind, size in
             (("volume", 4), ("wall", 4), ("coefficients", 2))}
    path = tmp_path / "observed.pt"
    torch.save({"format": "ai-cfd-model-v3", "config": model.config,
                "state": model.state_dict(), "supervised": flags}, path)
    model = LatentSolver.from_checkpoint(path)
    with torch.inference_mode():
        field = model.bind(case)
        start = field.start((case["initial_xyz"], case["initial_values"]))
        advanced = start.step(case["times"].diff()[0], case["controls"][0])
        xyz = case["volume_xyz"][:7]
        assert advanced.z.shape == start.z.shape
        assert not torch.equal(advanced.z, start.z)
        volume = field.query(advanced.z, xyz, "volume")
        torch.testing.assert_close(volume[:, :3], advanced(*xyz.T, "velocity"))
        torch.testing.assert_close(volume[:, 3], advanced(*xyz.T, "Cp"))
        points = {kind: case[kind + "_xyz"][:3] for kind in ("volume", "wall")}
        unlabeled = {key: value for key, value in case.items() if key not in flags}
        torch.testing.assert_close(rollout(model, case, points, (0, 2), 4)["volume"],
                                   rollout(model, unlabeled, points, (0, 2), 4)["volume"])
        with pytest.raises(ValueError, match="constant step controls"):
            advanced.step(case["times"].diff()[0], case["controls"][0] + 1)
        with pytest.raises(ValueError, match="trained geometry and conditions"):
            model.bind({**case, "conditions": case["conditions"] + 1})


def test_mean_and_scalar_supervision_train_without_instantaneous_fields(example):
    c, net = example
    c["mean_window"] = (1, 4)
    c["mean_wall"] = targets_for_window(c["wall"][1:5], c["times"][1:5])
    c["coefficients"][:, 1] = float("nan")
    del c["wall"], c["volume"]
    loss = case_training_loss(net, c, 15)
    loss.backward()
    for parameter in (
        net.hyper[-1].weight,
        net.blocks[0].local.in_proj_weight,
        net.blocks[1].global_attention.in_proj_weight,
        net.local_geometry.weight,
        net.shear.weight,
        net.load_score.weight,
        net.load_head[-1].weight,
    ):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert net.velocity.weight.grad is None
    assert net.load_head[-1].weight.grad[1].abs().sum() == 0


def test_case_binding_and_time_weight_contract(example):
    c, net = example
    field = net.bind(c)
    changed = net.bind({**c, "conditions": c["conditions"] + 1})
    assert not torch.equal(changed.a, field.a)
    assert not torch.equal(changed.geometry, field.geometry)
    torch.testing.assert_close(
        time_weights(torch.tensor([0.0, 1.0, 3.0])), torch.tensor([1 / 6, 1 / 2, 1 / 3])
    )
    with pytest.raises(ValueError, match="increase"):
        time_weights(torch.tensor([1.0, 1.0]))
    with pytest.raises(ValueError, match="orthonormal"):
        validate({**c, "reference": torch.ones(7)})


def test_reference_force_from_analytic_surface(example):
    c, _ = example
    ids = c["tags"] < 2
    body = c["load_mask"][ids]
    p = c["wall"][:, body, :1]
    tau = c["wall"][:, body, 1:]
    force = ((tau - p * c["normals"][ids][body]) * c["areas"][ids][body, None]).sum(
        dim=1
    )
    cdcl = force @ c["reference"][1:].reshape(2, 3).T / c["reference"][0]
    torch.testing.assert_close(cdcl, c["coefficients"])
    assert np.isfinite(cdcl.numpy()).all()


def test_cli_partial_checkpoint_and_label_free_query(tmp_path, monkeypatch):
    from ai_cfd import main
    from case_data import write_npz

    channel = tmp_path / "input.npz"
    create_channel(channel)
    with np.load(channel) as data:
        arrays = {k: data[k] for k in data if k not in ("volume", "wall")}
    arrays["coefficients"][:, 1] = np.nan
    write_npz(channel, **arrays)
    weights = tmp_path / "trained.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai_cfd",
            "train",
            str(channel),
            "--checkpoint",
            str(weights),
            "--side",
            "4",
            "--width",
            "12",
            "--epochs",
            "1",
        ],
    )
    main()
    del arrays["coefficients"]
    write_npz(channel, **arrays)
    queries = tmp_path / "probes.npz"
    write_npz(queries, volume_xyz=np.empty((0, 3)), wall_xyz=arrays["wall_xyz"][:1])
    out = tmp_path / "pred.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai_cfd",
            "predict",
            str(weights),
            str(channel),
            "--queries",
            str(queries),
            "--window",
            "1",
            "3",
            "--output",
            str(out),
        ],
    )
    main()
    with np.load(out) as pred:
        assert pred["volume"].shape == (6, 0, 4)
        assert np.isfinite(pred["coefficients"][:, 0]).all()
        assert np.isnan(pred["coefficients"][:, 1]).all()
        assert np.isnan(pred["mean_wall"]).all()
    frame = (
        LatentSolver.from_checkpoint(weights)
        .bind(read_case(channel))
        .start([1, 0, 0, 0])
    )
    assert torch.isnan(frame(1, 0.5, 0.5, "velocity")).all()
    assert torch.isnan(frame.integrated_loads()).all()
    assert torch.isfinite(frame.loads()[0]) and torch.isnan(frame.loads()[1])


def test_mesh_case_units_and_atomic_validation(tmp_path):
    import json

    from prepare_geometry import prepare

    pv = pytest.importorskip("pyvista")
    surface = pv.PolyData(
        np.array([[0.0, 0, 0], [1000.0, 0, 0], [0, 1000.0, 0]]), [3, 0, 1, 2]
    )
    surface.save(tmp_path / "wall.stl")
    spec = {
        "length_ref_m": 1.0,
        "bounds_m": [[0, 0, 0], [1, 1, 1]],
        "conditions": [1, 0, 0, 0, 0],
        "reference": [1, 1, 0, 0, 0, 0, 1],
        "patches": [
            {"file": "wall.stl", "mesh_unit_m": 0.001, "tag": 0, "load_surface": True}
        ],
    }
    config = tmp_path / "geometry.json"
    config.write_text(json.dumps(spec))
    observations = tmp_path / "observations.npz"
    np.savez(
        observations,
        initial_xyz=[[0.2, 0.2, 0.2]],
        initial_values=[[0, 0, 0, 0]],
        times=[0.0],
        controls=np.empty((0, 5)),
        volume_xyz=np.empty((0, 3)),
        wall_xyz=[[0.3, 0.3, 0.0]],
    )
    out = tmp_path / "case.npz"
    prepare(config, observations, out)
    c = read_case(out)
    assert c["patch_names"] == ("patch-0",) and c["patch_ids"].tolist() == [0]
    torch.testing.assert_close(c["boundary_xyz"], torch.tensor([[1 / 3, 1 / 3, 0.0]]))
    assert c["areas"].item() == pytest.approx(0.5)
    assert c["normals"][0, 2].item() == 1
    old = out.read_bytes()
    spec["bounds_m"][1][0] = 0.1
    config.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="bounds"):
        prepare(config, observations, out)
    assert out.read_bytes() == old


def test_force_reference_does_not_change_latent_dynamics(example):
    c, net = example
    bottom = net.bind(c)
    top = net.bind(
        {
            **c,
            "load_mask": c["tags"] == 1,
            "reference": torch.tensor([2.0, 1, 0, 0, 0, 0, 1]),
        }
    )
    torch.testing.assert_close(top.geometry, bottom.geometry)
    torch.testing.assert_close(top.a, bottom.a)
    state = bottom.initialize(c["initial_xyz"], c["initial_values"])
    torch.testing.assert_close(
        top.step(state, c["controls"][0], 0.1),
        bottom.step(state, c["controls"][0], 0.1),
    )
    assert not torch.equal(top.coefficients(state), bottom.coefficients(state))


def test_invariant_readout_uses_only_the_current_trajectory_initialization(example):
    case, _ = example
    net = LatentSolver(width=12, heads=3, side=4, layers=2, invariant_readout=True)
    base = net.bind(case)
    field, initial = base.start(case["initial_xyz"], case["initial_values"])
    other, second = base.start(case["initial_xyz"], case["initial_values"] + 1)
    assert (
        other is not field
        and field.invariant_state is initial
        and other.invariant_state is second
    )
    next_state = field.step(initial, case["controls"][0], case["times"][1])
    points = case["volume_xyz"][:12]
    for kind, index in (("volume", 3), ("wall", 0)):
        outputs = [field.query(z, points, kind) for z in (initial, next_state)]
        torch.testing.assert_close(
            outputs[0][:, index], outputs[1][:, index], rtol=0, atol=0
        )
        assert not torch.equal(*outputs)
    torch.testing.assert_close(
        field.coefficients(initial)[1],
        field.coefficients(next_state)[1],
        rtol=0,
        atol=0,
    )
    field_plain, z = net.bind({**case, "time_invariant_cp_cl": False}).start(
        case["initial_xyz"], case["initial_values"]
    )
    current = z + 1
    assert field_plain.stationary_state(current) is current
    with pytest.raises(ValueError, match="invariant contradicts"):
        validate(
            {
                **case,
                "coefficients": case["coefficients"]
                + torch.arange(len(case["times"]))[:, None],
            }
        )


def test_constraint_penalty_preserves_local_span_velocity():
    from ai_cfd import constraint_loss

    v = torch.zeros(2, 2, 4)
    v[:, :, 2] = torch.tensor([[-0.2, 0.2], [-0.4, 0.4]])
    assert constraint_loss({"volume": v}, {"volume": v}, 8, 16, 0) == 0
    spanned = v.clone()
    spanned[:, :, 2] += 0.25
    torch.testing.assert_close(
        constraint_loss({"volume": spanned}, {"volume": v}, 8, 16, 0), torch.tensor(0.5)
    )
    assert constraint_loss({"volume": v * 0}, {"volume": v}, 8, 16, 0) > 0


def test_fixed_metrics_do_not_change_sampling_or_weights(example):
    from ai_cfd import trajectory_metrics

    c, model = example
    rng = torch.get_rng_state().clone()
    with torch.inference_mode():
        m1 = trajectory_metrics(model, c)
        m2 = trajectory_metrics(model, c)
    assert m1 == m2
    assert torch.equal(torch.get_rng_state(), rng)


def test_frame_slice_patch_and_autonomous_step(example):
    case, model = example
    tags = case["tags"]
    patches = torch.where(tags == 5, 2, tags)
    bound = model.bind(
        {**case, "patch_names": ("lower", "upper", "periodic"), "patch_ids": patches}
    )
    frame = bound.start((case["initial_xyz"].numpy(), case["initial_values"].numpy()))
    z0 = frame.z.clone()
    x = torch.tensor([[0.25], [0.75]])
    y = torch.tensor([0.2, 0.5, 0.8])
    section = frame(x, y, 0, "Cp")
    assert section.shape == (2, 3)
    torch.testing.assert_close(
        section[1, 2], frame(x[1, 0], y[2], 0, "pressure", patch="lower")
    )
    assert frame(x, y, 0.5, "velocity").shape == (2, 3, 3)
    assert frame([], [], [], "velocity").shape == (0, 3)
    torch.testing.assert_close(frame.loads(), frame.loads("lower"))
    assert not torch.equal(frame.loads("upper"), frame.loads())
    for name, tag in (("lower", 0), ("upper", 1)):
        mask = tags == tag
        points = case["boundary_xyz"][mask].T
        cp = frame(*points, "Cp", patch=name)
        tau = frame(*points, "wallShearStress", patch=name)
        f = (
            (tau - cp[:, None] * case["normals"][mask]) * case["areas"][mask, None]
        ).sum(0)
        torch.testing.assert_close(
            frame.integrated_loads(name, batch=7), f[[0, 2]] / case["reference"][0]
        )
    with pytest.raises(ValueError, match="Unknown boundary patch"):
        frame.loads("typo")
    with pytest.raises(ValueError, match="Unknown field"):
        frame(0, 0, 0, "typo")
    next_frame = frame.step(0.1, case["controls"][0].tolist())
    assert next_frame.network is frame.network and not torch.equal(
        next_frame.z, frame.z
    )
    torch.testing.assert_close(frame.z, z0, rtol=0, atol=0)


def test_touching_patches_preserve_wall_identity(example):
    c, model = example
    xyz = c["boundary_xyz"].clone()
    lower = (c["tags"] == 0).nonzero()[0].item()
    upper = (c["tags"] == 1).nonzero()[0].item()
    xyz[upper] = xyz[lower]
    patch_ids = torch.where(c["tags"] == 5, 2, c["tags"])
    case = {
        **c,
        "boundary_xyz": xyz,
        "patch_ids": patch_ids,
        "patch_names": ("lower", "upper", "periodic"),
    }
    frame = model.bind(case).start([1, 0, 0, 0])
    q = xyz[lower]
    torch.testing.assert_close(
        frame(*q, "Cp", patch="lower"), frame(*q, "Cp", patch="upper")
    )
    assert not torch.equal(
        frame(*q, "wallShearStress", patch="lower"),
        frame(*q, "wallShearStress", patch="upper"),
    )
    points = {"wall": q.repeat(2, 1), "volume": c["volume_xyz"][:0]}
    pred = rollout(
        model,
        {**case, "initial_uniform": torch.tensor([1, 0, 0, 0])},
        points,
        (0, 0),
        2,
        wall_patches=torch.tensor([1, 0]),
    )
    for j, patch in enumerate(("upper", "lower")):
        torch.testing.assert_close(
            pred["wall"][0, j, 1:], frame(*q, "wallShearStress", patch=patch)
        )


def test_query_uses_declared_fluid_domain_and_initial_condition(example, tmp_path):
    from case_data import write_npz

    c, model = example
    q = (3.0, 0.5, 0.5)
    with pytest.raises(ValueError, match="outside"):
        model.bind(c).start([1, 0, 0, 0])(*q, "velocity")
    uniform = {
        k: v
        for k, v in c.items()
        if k
        not in (
            "initial_xyz",
            "initial_values",
            "volume_xyz",
            "wall_xyz",
            "volume",
            "wall",
        )
    }
    uniform["bounds"] = torch.tensor([[0, 0, 0], [4, 1, 1]])
    case_path = tmp_path / "uniform.npz"
    write_npz(
        case_path, schema="ai-cfd-case-v1", **uniform, initial_uniform=[1, 0, 0, 0]
    )
    loaded = read_case(case_path)
    bound = model.bind(loaded)
    frame = bound.start(loaded["initial_uniform"])
    assert torch.isfinite(frame(*q, "velocity")).all()
    assert not torch.equal(frame.z, bound.start([0, 0, 0, 0]).z)
    write_npz(
        case_path,
        schema="ai-cfd-case-v1",
        **uniform,
        initial_uniform=[1, 0, 0, 0],
        initial_xyz=[[0, 0, 0]],
    )
    with pytest.raises(ValueError, match="either uniform or sampled"):
        read_case(case_path)


def test_window_integrates_physical_outputs_at_irregular_times(example):
    case, model = example
    case = {**case, "times": torch.tensor([0.0, 0.5, 2.5, 3.0, 6.0, 7.0])}
    points = {k: case[k + "_xyz"][:8] for k in ("volume", "wall")}
    for start, end in ((0, 2), (3, 3)):
        outputs = rollout(model, case, points, (start, end), 4, audit_loads=True)
        for k in ("volume", "wall", "coefficients", "integrated_coefficients"):
            series = outputs[k]
            reference = (
                (0.25 * series[0] + 1.25 * series[1] + series[2]) / 2.5
                if start == 0
                else series[3]
            )
            torch.testing.assert_close(outputs["mean_" + k], reference)


def test_mean_only_checkpoint_exports_mean_without_exposing_instantaneous_values(
    example, tmp_path, monkeypatch
):
    from ai_cfd import main
    from case_data import write_npz

    case, _ = example
    data = {
        k: v for k, v in case.items() if k not in ("wall", "volume", "coefficients")
    }
    data["mean_coefficients"] = [0.3, np.nan]
    data["mean_window"] = [1, 3]
    path, weights, out = (
        tmp_path / name for name in ("case.npz", "model.pt", "result.npz")
    )
    write_npz(path, schema="ai-cfd-case-v1", **data)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai_cfd",
            "train",
            str(path),
            "--checkpoint",
            str(weights),
            "--epochs",
            "1",
            "--side",
            "4",
            "--width",
            "12",
        ],
    )
    main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ai_cfd",
            "predict",
            str(weights),
            str(path),
            "--window",
            "1",
            "3",
            "--output",
            str(out),
        ],
    )
    main()
    with np.load(out) as result:
        assert np.isnan(result["coefficients"]).all()
        assert np.isfinite(result["mean_coefficients"][0]) and np.isnan(
            result["mean_coefficients"][1]
        )
        assert np.isnan(result["mean_volume"]).all()

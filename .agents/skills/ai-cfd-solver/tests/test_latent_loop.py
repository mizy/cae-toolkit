import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from latent_loop.network import Bound, GRID, LatentLoop, PROFILES, windows
from latent_loop.data import freestream_frame
from latent_loop.audit_direction import direction_metrics
from latent_loop.train import (
    CHANNEL_WEIGHTS,
    delta_scale_loss,
    direction_loss,
    gate_calibration_loss,
    latent_direction_loss,
    load,
    sample_query_points,
    save,
    velocity_regression_guard,
)
from latent_loop.warp import CaseWarp, CoordinateWarp, GeometryDistance, centers, fluid_mass
from latent_loop.warp_cases import geometry_distance
from latent_loop.warp_export import InverseGraph, tables


def test_regional_query_sampling_respects_budget_validity_and_overlapping_regions():
    valid = torch.tensor([True] * 12 + [False, False])
    weights = valid.float()
    underbody = torch.arange(len(valid)) < 2
    near = torch.arange(len(valid)) < 5
    wake = torch.arange(len(valid)) >= 12
    regions = ((underbody, 2), (near, 2), (wake, 2))
    chosen = sample_query_points(weights, valid, 9, regions)
    assert len(chosen) == len(chosen.unique()) == 9
    assert valid[chosen].all()
    assert underbody[chosen[:2]].all() and near[chosen[2:4]].all()
    assert sample_query_points(weights, valid, 20, regions).sort().values.tolist() == list(range(12))


def test_candidate_feedback_is_independent_of_diffusion_readout():
    model = LatentLoop((4, 4, 3), 16).eval()
    sites = len(model.xyz)
    geometry = torch.zeros(sites, 96)
    case = Bound(geometry[:1], geometry[:0], geometry, geometry[:1],
                 torch.zeros(sites, 1, dtype=torch.long), torch.zeros(sites, 1),
                 torch.ones(sites, dtype=torch.bool), torch.zeros(64))
    case.wet[0] = False
    initial = torch.randn(sites, 16) * case.wet[:, None]
    dt = torch.tensor(.2)
    noise = torch.randn_like(initial)
    with torch.no_grad():
        model.diffusion_out[-1].weight.copy_(torch.eye(16) * .05)
        model.gate_out[-1].weight.zero_()
        model.gate_out[-1].bias.zero_()
        candidate = model.candidate(initial, case, dt)
        next_state, corrected = model.step(initial, case, dt, noise)
        torch.testing.assert_close(candidate, next_state)
        assert not torch.allclose(candidate, corrected)
        assert corrected[0].count_nonzero() == 0
        torch.testing.assert_close(corrected, model.correct(candidate, case, dt, noise))
        next_plain = model.candidate(candidate, case, dt)
        next_diffused, _ = model.step(next_state, case, dt, -noise)
        torch.testing.assert_close(next_plain, next_diffused)
        assert not torch.allclose(model.candidate(corrected, case, dt), next_plain)
        for state_at_zero_dt in model.step(initial, case, dt * 0, noise):
            torch.testing.assert_close(initial, state_at_zero_dt)
        physical = model.query_state(corrected, torch.zeros(2, 195), torch.tensor([[1], [2]]), torch.ones(2, 1))
        assert physical.shape == (2, 5)
        assert ((physical[:, -1] >= 0) & (physical[:, -1] <= 1)).all()
        model.latent_rms_limit.fill_(.75)
        for bounded in model.step(10 * initial, case, dt, noise):
            assert bounded[case.wet].square().mean().sqrt() <= .750001


def test_density_transport_preserves_positive_invertible_cells_and_solid_mask():
    background = (13, 9, 7)
    xyz = centers(background)
    wet = xyz[:, 0] > .32
    mass = fluid_mass(2 * xyz[:, 1], wet)
    assert np.isclose(mass.sum(), 1)
    assert not mass[~wet].any()
    points = np.vstack((np.zeros(3), np.ones(3), np.random.default_rng(42).random((127, 3))))
    mapping = CoordinateWarp(mass.reshape(background), (2, 0, 1))
    np.testing.assert_allclose(mapping.map(mapping.map(points, quantile=True)), points, atol=1e-13)
    warp = CaseWarp.bind(mass.reshape(background), (4, 4, 3), lambda query: query[:, 0] - .32)
    assert warp.wet.all()
    assert (warp.volume > 0).all()
    physical = torch.as_tensor(points, dtype=torch.float32)
    reference = warp.mapping.map(physical.numpy())
    graph = InverseGraph((2, 0, 1), background)
    np.testing.assert_allclose(graph(physical, *tables(warp)).numpy(), reference, atol=3e-6)


def test_geometry_without_sign_uses_original_case_mask():
    coarse = np.zeros((216, 13), dtype="f4")
    coarse[:, 0] = .6
    wet = np.ones((4, 4, 3), dtype=bool)
    wet[0] = False
    evaluate = GeometryDistance(coarse, np.empty(0, dtype=int), np.empty((0, 64, 13)), wet)
    result = evaluate(np.array([[.10, .50, .50], [.50, .50, .50]]))
    np.testing.assert_allclose(result, [-.10, .10])


def test_expanded_grid_uses_the_prepared_case_mask_for_geometry_sign():
    wet = torch.ones(GRID, dtype=torch.bool)
    wet[:GRID[0] // 2] = False
    coarse = torch.zeros(216, 13)
    coarse[:, 0] = .6
    case = SimpleNamespace(static={
        "coarse": coarse, "parents": torch.empty(0, dtype=torch.long),
        "fine": torch.empty(0, 64, 13), "wet": wet.flatten(),
    })
    evaluate = geometry_distance(case, (32, 32, 24))
    np.testing.assert_allclose(evaluate(np.array([[.2, .5, .5], [.8, .5, .5]])), [-.10, .10])


def test_warped_spatial_layers_keep_the_candidate_independent_of_noise():
    model = LatentLoop((4, 4, 3), 16, warp_background=(8, 8, 6)).eval()
    shape = model.warp_background
    background = centers(shape)
    mass = fluid_mass(background[:, 1] * 2, np.ones(len(background), dtype=bool))
    warp = CaseWarp.bind(mass.reshape(shape), model.grid, lambda query: query[:, 1] + .1)
    sites = len(model.xyz)
    geometry = torch.zeros(sites, 96)
    case = Bound(geometry[:1], geometry[:0], geometry, geometry[:1],
                 torch.zeros(sites, 1, dtype=torch.long), torch.zeros(sites, 1),
                 torch.from_numpy(warp.wet), torch.zeros(64),
                 *(torch.from_numpy(value) for value in (warp.site_features, warp.metric, warp.volume)))
    with torch.no_grad():
        model.diffusion_out[-1].weight.fill_(.05)
        model.gate_out[-1].weight.zero_()
        model.gate_out[-1].bias.zero_()
        initial = torch.randn(sites, 16)
        noise = torch.randn_like(initial)
        one = model.step(initial, case, torch.tensor(.2), noise)
        two = model.step(initial, case, torch.tensor(.2), -noise)
        torch.testing.assert_close(one.next_state, two.next_state)
        assert not torch.allclose(one.query_state, two.query_state)


def test_delta_scale_loss_penalizes_inflated_transitions():
    target = torch.tensor([[.01, 0.], [0., .01]])
    wet = torch.ones(2, dtype=torch.bool)
    assert torch.isclose(
        delta_scale_loss(target.clone(), target, wet),
        torch.tensor(0.),
    )
    inflated = delta_scale_loss(target * 100, target, wet)
    assert inflated > 20


def test_confidence_gate_is_soft_spatial_and_receives_gradients():
    model = LatentLoop((4, 4, 3), 16)
    sites = len(model.xyz)
    geometry = torch.zeros(sites, 96)
    wet = torch.ones(sites, dtype=torch.bool)
    wet[0] = False
    bound = Bound(geometry[:1], geometry[:0], geometry, geometry[:1],
                  torch.zeros(sites, 1, dtype=torch.long), torch.zeros(sites, 1),
                  wet, torch.zeros(64))
    candidate = torch.randn(sites, 16, requires_grad=True)
    residual = torch.randn(sites, 16, requires_grad=True)
    with torch.no_grad():
        model.gate_out[-1].weight.normal_(0, .01)
        model.gate_out[-1].bias.zero_()
    gate = model.confidence_gate(candidate, residual, bound, torch.tensor(.2))
    assert gate.shape == (sites, 1)
    assert torch.all((gate[wet] > 0) & (gate[wet] < 1))
    assert gate[~wet].count_nonzero() == 0
    gate[wet].mean().backward()
    assert candidate.grad is not None and candidate.grad[wet].count_nonzero() > 0
    assert residual.grad is not None and residual.grad[wet].count_nonzero() > 0
    assert model.gate_out[-1].weight.grad is not None
    assert model.gate_out[-1].weight.grad.count_nonzero() > 0


def test_gate_calibration_opens_for_helpful_residuals_and_closes_for_harmful_residuals():
    candidate = torch.full((2, 2), .5)
    target = torch.tensor([[1., 0.], [1., 0.]])
    wet = torch.ones(2, dtype=torch.bool)
    useful = target - candidate
    harmful = -useful
    open_gate = torch.tensor([[.9], [.9]])
    closed_gate = torch.tensor([[.1], [.1]])
    useful_loss, _, useful_target = gate_calibration_loss(
        open_gate, candidate, useful, target, wet,
    )
    harmful_loss, _, harmful_target = gate_calibration_loss(
        open_gate, candidate, harmful, target, wet,
    )
    _, _, useful_expected = gate_calibration_loss(
        closed_gate, candidate, useful, target, wet,
    )
    assert useful_target > harmful_target
    assert useful_expected > .8
    assert useful_loss < harmful_loss


def test_velocity_regression_guard_penalizes_only_worse_corrected_fields():
    truth = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.]])
    candidate = torch.tensor([[.5, 0., 0., 9.], [.5, 0., 0., 9.]])
    better = torch.tensor([[.75, 0., 0., 20.], [.75, 0., 0., 20.]])
    worse = torch.tensor([[.1, 0., 0., 0.], [.1, 0., 0., 0.]])
    channel = torch.ones(4)
    measure = torch.ones(2)
    assert velocity_regression_guard(candidate, better, truth, channel, measure) == 0
    assert velocity_regression_guard(candidate, worse, truth, channel, measure) > 0


def test_latent_direction_loss_penalizes_orthogonal_transitions():
    target = torch.tensor([[1., 0.], [0., 1.]])
    wet = torch.ones(2, dtype=torch.bool)
    assert torch.isclose(
        latent_direction_loss(target.clone(), target, wet),
        torch.tensor(0.),
    )
    orthogonal = torch.tensor([[0., 1.], [1., 0.]])
    assert torch.isclose(
        latent_direction_loss(orthogonal, target, wet),
        torch.tensor(1.),
    )
    assert torch.isclose(
        latent_direction_loss(-target, target, wet),
        torch.tensor(2.),
    )


def test_shifted_attention_masks_the_wraparound_faces():
    order, inverse, allowed, _, _ = windows((8, 4, 3), (4, 4, 3), (2, 2, 1))
    assert torch.equal(order[inverse], torch.arange(96))
    assert not allowed.all()
    assert allowed.diagonal(dim1=-2, dim2=-1).all()


def test_diagnostic_profile_is_reduced_and_keeps_the_c_architecture():
    diagnostic = LatentLoop(**PROFILES["diagnostic"])
    production = LatentLoop(**PROFILES["c"])
    assert diagnostic.grid == (12, 12, 9)
    assert diagnostic.width == 80
    assert len(diagnostic.predict_layers) == 3
    assert len(diagnostic.diffusion_layers) == 2
    assert diagnostic.readout_hidden == (128, 64)
    assert sum(parameter.numel() for parameter in diagnostic.parameters()) < \
        sum(parameter.numel() for parameter in production.parameters())
    assert type(diagnostic.geometry_encoder) is type(production.geometry_encoder)


def test_diagnostic_checkpoint_preserves_layer_and_readout_allocation(tmp_path):
    model = LatentLoop(**PROFILES["diagnostic"])
    path = tmp_path / "diagnostic.pt"
    save(model, path, 1, 42)
    restored = load(path, "cpu")
    assert restored.config() == model.config()
    assert restored.readout_hidden == (128, 64)
    assert len(restored.predict_layers) == 3
    assert len(restored.diffusion_layers) == 2


def test_load_initializes_a_closed_gate_for_an_older_checkpoint(tmp_path):
    model = LatentLoop((4, 4, 3), 16)
    state = {name: value for name, value in model.state_dict().items()
             if not name.startswith("gate_")}
    path = tmp_path / "older.pt"
    torch.save({
        "format": "ai-cfd-latent-loop-v1",
        "state_dict": state,
        "config": model.config(),
        "grid": model.grid,
        "width": model.width,
        "steps": 1,
        "seed": 42,
    }, path)
    restored = load(path, "cpu")
    assert torch.allclose(
        restored.gate_out[-1].bias,
        torch.full_like(restored.gate_out[-1].bias, -4.),
    )


def test_direction_audit_catches_reversed_streamwise_and_transverse_vectors():
    truth = torch.tensor([[1., 2., 0.], [1., -2., 0.]])
    prediction = torch.tensor([[1., 2., 0.], [-1., 2., 0.]])
    result = direction_metrics(
        prediction, truth, torch.ones(3), torch.ones(2), torch.ones(2, dtype=torch.bool),
    )
    assert result["positive_dot_fraction"] == .5
    assert result["opposite_fraction"] == .5
    assert result["components"]["u"]["sign_agreement"] == .5
    assert result["components"]["v"]["sign_agreement"] == .5


def test_direction_loss_emphasizes_near_wall_and_wake_reversals():
    truth = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    prediction = torch.tensor([[1., 0., 0.], [0., -1., 0.]])
    channel = torch.ones(3)
    plain_cosine, plain_angle = direction_loss(
        prediction, truth, channel, torch.ones(2), torch.zeros(2, dtype=torch.bool),
        torch.zeros(2, dtype=torch.bool),
    )
    weighted_cosine, weighted_angle = direction_loss(
        prediction, truth, channel, torch.ones(2), torch.tensor([False, True]),
        torch.zeros(2, dtype=torch.bool),
    )
    assert torch.isclose(plain_cosine, torch.tensor(1.))
    assert torch.isclose(plain_angle, torch.tensor(.5))
    assert torch.isclose(weighted_cosine, torch.tensor(1.5))
    assert torch.isclose(weighted_angle, torch.tensor(.75), atol=1e-2)
    assert CHANNEL_WEIGHTS[1] >= 2.0
    assert CHANNEL_WEIGHTS[2] >= 1.5


def test_declared_inlet_directions_share_the_same_frame():
    for inlet in ([-1, 0, 0], [1, 0, 0], [0, -1, 0]):
        frame = freestream_frame(inlet)
        np.testing.assert_allclose(frame @ inlet, [1, 0, 0])
        np.testing.assert_allclose(frame @ frame.T, np.eye(3))
        assert np.linalg.det(frame) == 1


def test_steady_iterations_respect_damping_and_are_finite():
    model = LatentLoop((4, 4, 3), 16).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_()
    sites = len(model.xyz)
    geometry = torch.zeros(sites, 96)
    bound = Bound(geometry[:1], geometry[:0], geometry, geometry[:1],
                  torch.zeros(sites, 1, dtype=torch.long), torch.zeros(sites, 1),
                  torch.ones(sites, dtype=torch.bool), torch.zeros(64))
    state = torch.zeros(sites, 16)
    step = model.step(state, bound, torch.tensor(.2), torch.zeros_like(state), steady=True)
    repeated = model.iterate_steady(state, bound, 3, damping=.5)
    assert step.next_state.shape == state.shape
    assert torch.isfinite(repeated).all()
    first = model.candidate(state, bound, state.new_tensor(0.), steady=True)
    assert not torch.allclose(repeated, first)

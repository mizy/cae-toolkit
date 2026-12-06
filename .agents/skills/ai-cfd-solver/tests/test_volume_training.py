"""Regressions for trajectory warm starts and the optional field objective."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ai_cfd
from case_data import create_channel, read_case
from latent_solver import LatentSolver


def test_volume_velocity_and_frame_difference_objective(monkeypatch):
    volume = torch.tensor([[[1.0, 0, 0, 2]], [[3.0, 0, 0, 0]]])
    case = {
        "times": torch.tensor([0.0, 0.1]),
        "volume_xyz": torch.zeros(1, 3),
        "wall_xyz": torch.empty(0, 3),
        "volume": torch.zeros_like(volume),
    }

    def rollout(*args, **kwargs):
        return {"volume": volume, "mean_volume": volume.mean(0)}

    monkeypatch.setattr(ai_cfd, "rollout", rollout)
    actual = ai_cfd.case_training_loss(
        None,
        case,
        1,
        volume_velocity_weight=4.0,
        volume_time_weight=0.5,
    )
    torch.testing.assert_close(actual, torch.tensor(2.5))


def test_wake_weight_applies_to_velocity_but_not_pressure(monkeypatch):
    fields = torch.zeros(2, 2, 4)
    fields[:, 0] = torch.tensor([3.0, 0, 0, 1])
    fields[:, 1] = torch.tensor([1.0, 0, 0, 2])
    case = {
        "times": torch.tensor([0.0, 0.1]),
        "boundary_xyz": torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        "load_mask": torch.tensor([True, True]),
        "volume_xyz": torch.tensor([[2.0, 0.5, 0.5], [6.0, 0.5, 0.5]]),
        "wall_xyz": torch.empty(0, 3),
        "volume": torch.zeros_like(fields),
    }

    def rollout(_, __, points, *args, **kwargs):
        order = (points["volume"][:, 0] != 2).long()
        return {"volume": fields[:, order], "mean_volume": fields.mean(0)[order]}

    monkeypatch.setattr(ai_cfd, "rollout", rollout)
    actual = ai_cfd.case_training_loss(None, case, 2, wake_velocity_weight=4.0)
    torch.testing.assert_close(actual, torch.tensor(42 / 17))


def test_training_prefix_has_the_original_start_and_aligned_labels():
    times = torch.arange(5)
    case = {
        "times": times, "controls": times[:-1], "volume": times + 10,
        "initial_values": torch.zeros(1, 4),
    }
    prefix = ai_cfd.training_prefix(case, 2)
    assert prefix["initial_values"] is case["initial_values"]
    assert prefix["times"].tolist() == [0, 1, 2]
    assert prefix["controls"].tolist() == [0, 1]
    assert prefix["volume"].tolist() == [10, 11, 12]


def test_truncated_backprop_keeps_the_autonomous_forward_values(tmp_path):
    path = tmp_path / "channel.npz"
    create_channel(path)
    case = ai_cfd.training_prefix(read_case(path), 5)
    model = LatentSolver(width=8, side=4, layers=1, heads=2, rank=2)
    points = {"volume": case["volume_xyz"][:8], "wall": case["wall_xyz"][:0]}
    continuous = ai_cfd.rollout(model, case, points, (0, 5), 8)
    detached = ai_cfd.rollout(model, case, points, (0, 5), 8, detach_every=2)
    torch.testing.assert_close(continuous["volume"], detached["volume"], rtol=0, atol=0)


def test_cli_warm_starts_a_saved_trajectory(tmp_path, monkeypatch):
    case, initial, result = (
        tmp_path / name for name in ("case.npz", "initial.pt", "result.pt")
    )
    create_channel(case)
    model = LatentSolver(width=8, side=4, layers=1, heads=2, rank=2)
    torch.save(
        {
            "format": "ai-cfd-model-v2",
            "state": model.state_dict(),
            "config": model.config,
        },
        initial,
    )
    args = [
        "ai_cfd",
        "train",
        str(case),
        "--init-checkpoint",
        str(initial),
        "--checkpoint",
        str(result),
        "--epochs",
        "1",
        "--samples",
        "8",
        "--volume-velocity-weight",
        "4",
        "--volume-time-weight",
        ".5",
    ]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_: None)
    ai_cfd.main()
    saved = torch.load(result, weights_only=True)
    assert saved["init_checkpoint"] == str(initial)
    assert saved["training_options"]["volume_velocity_weight"] == 4
    assert saved["training_options"]["volume_time_weight"] == 0.5
    torch.testing.assert_close(saved["state"], model.state_dict(), atol=0, rtol=0)

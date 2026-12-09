"""Protect the wall-frame correction's geometry binding and field contract."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mac.wall_readout import (
    WallVelocityReadout, load_local_wall_readout, load_wall_velocity_stack, project_velocity,
)


def test_wall_projection_preserves_normal_and_slides_along_surface():
    axis = torch.tensor([[0., 1., 0.]])
    fitted = torch.tensor([[2., 3., 17., 4.]])
    torch.testing.assert_close(project_velocity(fitted, axis), torch.tensor([[3., 2., 4.]]))


def test_fourier_wall_readout_only_updates_solid_wall_velocity():
    model = WallVelocityReadout(width=8)
    base = torch.ones((3, 4))
    xyz = torch.zeros((3, 3))
    wall = torch.zeros((3, 13))
    wall[:, 4] = 1
    wall[:2, 7] = 1
    wall[1, 3] = .21
    condition = torch.tensor([10., 1., 0., 0., 0.])
    body = torch.tensor([0., 0., 0., 1.])
    torch.testing.assert_close(model(base, xyz, wall, condition, body), base)
    with torch.no_grad():
        model.residual[-1].bias.copy_(torch.tensor([.2, 7., 0., 0.]))
    expected = base.clone()
    expected[0, 0] += .2
    torch.testing.assert_close(model(base, xyz, wall, condition, body), expected)


def test_wall_loss_can_reach_local_latent_features():
    model = WallVelocityReadout(width=8, latent_width=4)
    base = torch.ones((2, 4))
    xyz = torch.zeros((2, 3))
    wall = torch.zeros((2, 13))
    wall[:, 4] = 1
    wall[0, 7] = 1
    condition = torch.tensor([10., 1., 0., 0., 0.])
    body = torch.tensor([0., 0., 0., 1.])
    latent = torch.tensor([[1., 0., 2., 3.], [0., 1., 3., 5.]], requires_grad=True)
    with torch.no_grad():
        for layer in (model.residual[0], model.residual[2], model.residual[4]):
            layer.weight.zero_()
            layer.bias.zero_()
        model.residual[0].weight[0, -1] = 1
        model.residual[2].weight[0, 0] = 1
        model.residual[4].weight[0, 0] = 1
    output = model(base, xyz, wall, condition, body, latent)
    output[:, :3].sum().backward()
    assert latent.grad[0].norm() > 0
    torch.testing.assert_close(latent.grad[1], torch.zeros_like(latent.grad[1]))
    torch.testing.assert_close(output[:, 3], base[:, 3])


def test_local_correction_requires_matching_geometry_and_base(tmp_path):
    path = tmp_path / "readout.npz"
    np.savez(path, format="ai-cfd-steady-wall-readout-v1", case_sha256="geometry",
        base_sha256="baseline", centres=np.array([[0., 0., 0., .045, 0., 0.]], dtype="f4"),
        coefficients=np.array([[.2, 0., 0., 0.]], dtype="f4"), width=.06, body_scale=1.)
    with pytest.raises(ValueError, match="does not belong"):
        load_local_wall_readout(path, case_sha256="another_geometry", base_sha256="baseline")
    with pytest.raises(ValueError, match="does not belong"):
        load_local_wall_readout(path, case_sha256="geometry", base_sha256="another_base")
    local = load_local_wall_readout(path, case_sha256="geometry", base_sha256="baseline")
    base = torch.ones((2, 4))
    xyz = torch.zeros((2, 3))
    wall = torch.zeros((2, 13))
    wall[:, 4] = 1
    wall[0, 7] = 1
    expected = base.clone()
    expected[0, 0] += .2
    torch.testing.assert_close(local(base, xyz, wall), expected)


def test_wall_stack_checks_shared_and_local_weights(tmp_path):
    def digest(path):
        with path.open("rb") as stream:
            return file_digest(stream, "sha256").hexdigest()

    head = tmp_path / "head.pt"
    local = tmp_path / "wall-stack.npz"
    state = WallVelocityReadout(width=8).state_dict()
    torch.save(dict(width=8, wall_frame=True, state=state), head)
    head_hash = digest(head)
    combined = sha256(("baseline" + head_hash).encode()).hexdigest()
    np.savez(local, format="ai-cfd-steady-wall-readout-v1", case_sha256="case",
             base_sha256=combined, centres=np.zeros((1, 6), dtype="f4"),
             coefficients=np.zeros((1, 4), dtype="f4"), width=.06, body_scale=1.)
    (tmp_path / "model.json").write_text(json.dumps(dict(
        format="ai-cfd-steady-wall-stack-v1", case_sha256="case", baseline_sha256="baseline",
        shared_head_sha256=head_hash, local_weights_sha256=digest(local),
    )))
    bound = load_wall_velocity_stack(tmp_path, head, case_sha256="case", baseline_sha256="baseline")
    assert bound.local.body_scale == 1
    with local.open("ab") as stream:
        stream.write(b"corrupted archive")
    with pytest.raises(ValueError, match="do not match"):
        load_wall_velocity_stack(tmp_path, head, case_sha256="case", baseline_sha256="baseline")

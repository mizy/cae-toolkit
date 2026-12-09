import hashlib
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mac.fit_seed import face_components, paired_targets, physics_terms, topology


def test_periodic_gap_and_solid_face_mask():
    # At y=0, z=3 and z=0 together form the two-cell gap across the seam.
    case = {"grid_cells": [3, 2, 4], "wall": "slip",
            "geometry": {"solid_runs": [(6, 3), (12, 3)]}}
    wet, indices, wall, gap = topology(case, "cpu")
    assert indices.tolist() == [i for i in range(24) if i not in [6, 7, 8, 12, 13, 14]]
    assert wall.sum().item() == 12
    assert gap[:, 0, :].tolist() == [[True, True], [False, False], [False, False], [True, True]]
    velocity = torch.ones((*wet.shape, 3))
    x, y, z = face_components(velocity, wet)
    assert x[1, 0].sum() == 0
    assert y[2, 0].sum() == 0
    assert z[0, 0].sum() == 0
    assert z[3, 0].sum() == 3


def test_uniform_channel_conservative_and_bad_velocity_has_gradients():
    case = {"grid_cells": [4, 2, 2], "wall": "no_slip", "geometry": {"solid_runs": []}}
    wet, _, wall, gap = topology(case, "cpu")
    truth = torch.zeros((*wet.shape, 3))
    truth[..., 0] = 1
    args = (truth, wet, wall.reshape_as(wet), gap, torch.zeros(3))
    assert physics_terms(truth, *args).tolist() == [0, 0, 0, 0]
    prediction = (truth * 0.5).requires_grad_()
    terms = physics_terms(prediction, *args)
    assert terms.tolist() == pytest.approx([0, 1/12, .2, .0625])
    terms.sum().backward()
    assert prediction.grad[..., 0].abs().max() > 0


def test_verified_paired_fields_only_replace_a_training_label(tmp_path):
    sample = tmp_path / "sample"
    sample.mkdir()
    labels = tmp_path / "labels"
    labels.mkdir()
    field = labels / "train-fine.f32"
    weights = torch.tensor([[1., 2., 3., 4.]])
    field.write_bytes(weights.numpy().astype("<f4").tobytes())
    (sample / "sample.json").write_text(json.dumps({"caseSha256": "same-case"}))
    receipt = {"case": "train", "caseSha256": "same-case", "output": {
        "coarse": {"accepted": True}, "fine": {
            "accepted": True, "sha256": hashlib.sha256(field.read_bytes()).hexdigest(),
        },
    }}
    path = labels / "train.json"
    path.write_text(json.dumps(receipt))
    items = [{"name": "train", "sample": sample, "volume": torch.zeros_like(weights)}]
    values, provenance = paired_targets(labels, items, "fine")
    assert torch.equal(values["train"], weights)
    assert provenance["train"]["resolution"] == "fine"
    with pytest.raises(ValueError, match="training geometry"):
        paired_targets(labels, [], "fine")
    field.write_bytes(b"incorrect")
    with pytest.raises(ValueError, match="checksum"):
        paired_targets(labels, items, "fine")

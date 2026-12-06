import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from case_data import create_channel
from prepare_obstacle_adaptive import augment


def test_import_uses_sloped_faces_and_preserves_case_arrays(tmp_path):
    mesh = (
        Path(__file__).resolve().parents[2]
        / "lightweight-cfd/web/samples/tapered-block-mm.stl"
    )
    spec = tmp_path / "case.json"
    source = {
        "source_fnv1a64": "fnv1a64-1390c0395ab12edb",
        "triangle_count": 12,
        "scale_to_m": 0.001,
        "translation_m": [0, 0, 0],
        "bounds_m": [[0.2, 0.15, 0.014], [0.34, 0.25, 0.066]],
    }
    spec.write_text(json.dumps({"source_mesh": source}))
    case, output = tmp_path / "trajectory.npz", tmp_path / "augmented.npz"
    create_channel(case)
    augment(case, mesh, spec, 1, output)
    with np.load(output) as actual, np.load(case) as original:
        for key in original:
            np.testing.assert_array_equal(actual[key], original[key])
        normals = actual["voxel_coarse"][:, 7:]
        assert np.max(abs(normals[:, [1, 2, 4]])) > 0.1
    source["source_fnv1a64"] = "wrong"
    spec.write_text(json.dumps({"source_mesh": source}))
    with pytest.raises(ValueError, match="STL differs"):
        augment(case, mesh, spec, 1, output)

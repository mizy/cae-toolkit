import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import itertools

from import_voxel_series import accepted_controls, convert


def test_refined_irregular_intervals_and_plateau_crossing():
    steps = [0, 7, 119, 123, 201]
    expected = [
        np.mean([min(i / 120, 1) for i in range(a + 1, b + 1)])
        for a, b in itertools.pairwise(steps)
    ]
    amplitudes = [2 * min(s / 120, 1) for s in steps]
    np.testing.assert_allclose(
        accepted_controls(steps, amplitudes, (192, 80, 16), 2, 1),
        2 * np.array(expected),
    )


@pytest.mark.parametrize(
    "steps,amplitudes,dims",
    [
        ([0, 8], [0.1, 8 / 60], (96, 40, 8)),
        ([0, 8], [0, 0.9], (96, 40, 8)),
        ([8, 8], [8 / 60, 8 / 60], (96, 40, 8)),
        ([0, 8], [0, 8 / 60], (96, 80, 8)),
        ([0, 8.5], [0, 8.5 / 60], (96, 40, 8)),
    ],
)
def test_reject_bad_history(steps, amplitudes, dims):
    with pytest.raises(ValueError):
        accepted_controls(steps, amplitudes, dims, 1, 1)


def test_convert_real_vti_when_available():
    root = Path(__file__).resolve().parents[4]
    source = root / "outputs/ai-cfd-solver/obstacle-ramp-C-20261205/source/0.8"
    paths = [source / f"{step:03}.vti" for step in (0, 8, 16)]
    if not all(p.exists() for p in paths):
        pytest.skip("optional local VTI snapshots unavailable")
    pytest.importorskip("pyvista")
    result = convert(paths, 0.14, 0.8, 0.0052, 16)
    np.testing.assert_allclose(
        result["controls"][:, 0], [4.5 / 60, 12.5 / 60], rtol=1e-6
    )
    old = convert(paths, 0.14, 0.8, 0.0052, 16, inlet_history="nominal")
    np.testing.assert_allclose(old["controls"][:, 0], 1, rtol=1e-6)
    np.testing.assert_allclose(result["conditions"], old["conditions"])

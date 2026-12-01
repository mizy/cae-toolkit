import numpy as np
import pytest

from benchmark_abs_compression import trace_stiffness
from extract_abs_compression import plot_axes


def test_raster_frame_uses_continuous_edge_centers():
    rgb = np.full((80, 100, 3), 255, dtype=np.uint8)
    rgb[5:7, 7:94] = rgb[73:75, 7:94] = 0
    rgb[5:75, 7:9] = rgb[5:75, 92:94] = 0
    rgb[11:31, 55:79] = 0
    assert plot_axes(rgb) == (7.5, 92.5, 5.5, 73.5)


def test_missing_raster_span_is_excluded_even_when_linear_fit_is_exact():
    travel = np.arange(101) / 100
    available = (travel < .26) | (travel > .32)
    full = {"platen_displacement_mm": travel, "force_n": 400 * travel, "published_peak_n": 400.}
    partial = {**full, "platen_displacement_mm": travel[available], "force_n": 400 * travel[available]}
    fit = trace_stiffness(full, (.20, .40), .01)
    interrupted = trace_stiffness(partial, (.20, .40), .01)
    assert fit["covered"]
    assert fit["stiffness_n_per_mm"] == pytest.approx(400.)
    assert interrupted["stiffness_n_per_mm"] == pytest.approx(400.)
    assert not interrupted["covered"]
    assert interrupted["max_pixel_gap"] == pytest.approx(8.)

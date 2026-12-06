"""Targeted analytic checks for the cut-cell fixture and field auditor."""

import math
import unittest

import numpy as np
from cut_field import inspect
from cut_pipe import circle_parabolic_integral, circular_section, polygon_grid_areas


class CutGeometryTest(unittest.TestCase):
    def test_asymmetric_round_tube_matches_analytic_area_and_parabolic_flux(self):
        y = np.array([-4.0, -1.1, -0.4, 0.0, 0.8, 2.5, 3.0])
        z = np.array([-2.7, -1.0, -0.3, 0.2, 1.1, 2.1])
        radius = 1.6
        area = circular_section(y, z, radius)
        np.testing.assert_allclose(area.sum(), math.pi * radius**2, rtol=2e-15)
        np.testing.assert_allclose(area[2, 3], 0.4, atol=2e-15)
        np.testing.assert_allclose(
            circle_parabolic_integral(y, z, radius).sum(),
            math.pi * radius**2 / 2,
            rtol=1e-8,
        )

    def test_convex_polygon_slice_crosses_graded_grid(self):
        polygon = np.array([[0.0, 0.5], [2.0, 0.0], [2.0, 2.0], [0.0, 1.5]])
        result = polygon_grid_areas(
            polygon, np.array([0.0, 0.5, 2.0]), np.array([0.0, 1.0, 2.0])
        )
        np.testing.assert_allclose(result, [[0.28125, 1.21875], [0.28125, 1.21875]])

    def test_cut_continuity_uses_each_shared_area_and_actual_cell_volume(self):
        shape = (1, 1, 2)
        meta = {
            "run": {"case": {"cut_geometry": {}}},
            "cut_geometry_diagnostics": {},
            "cell_edges_m": [[0, 1, 3], [0, 2], [0, 3]],
            "divergence_tolerance_s_inv": 0.2,
        }
        arrays = {
            "solid_mask": np.zeros(shape, dtype=np.uint8),
            "fluid_volume_fraction": np.array([[[0.5, 0.75]]], dtype=np.float32),
            "inlet_open_fraction": np.array([[0.25]], dtype=np.float32),
            "positive_face_open_fraction": np.array(
                [[[[0.5, 0, 0], [0.75, 0, 0]]]], dtype=np.float32
            ),
            "u_xface_m_s": np.array([[[1.0, 0.5, 0.5]]], dtype=np.float32),
            "v_yface_m_s": np.zeros((1, 2, 2), dtype=np.float32),
            "w_zface_m_s": np.zeros((2, 1, 2), dtype=np.float32),
            "divergence_s_inv": np.array([[[0, 1 / 12]]], dtype=np.float32),
        }
        result, flux = inspect(meta, arrays)
        np.testing.assert_allclose(flux, [1.5, 1.5, 2.25])
        self.assertEqual(result["net_outward_flow_m3_s"], 0.75)
        self.assertEqual(result["integrated_divergence_minus_boundary_abs_m3_s"], 0.0)


if __name__ == "__main__":
    unittest.main()

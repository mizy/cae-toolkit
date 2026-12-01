import numpy as np
import pytest

from benchmark_elliptical_tube_transfer import LENGTH_MM, sweep_tube


def test_variable_wall_is_applied_at_the_matching_height_and_angle():
    sectors, layers = 32, 4

    def profile(z, angle):
        return 2.0 + .3*z + .1*np.cos(angle)

    mesh, _ = sweep_tube((100., 50., 2.), sectors, layers, wall_profile=profile)
    corners = mesh.nodes[:(layers+1)*2*sectors].reshape(layers+1, 2, sectors, 3) * 1000
    angles = np.arange(sectors) * 2*np.pi / sectors
    height = corners[:, 0, 0, 2] / LENGTH_MM
    actual = np.linalg.norm(corners[:, 0, :, :2]-corners[:, 1, :, :2], axis=2)
    np.testing.assert_allclose(actual, profile(height[:, None], angles[None, :]), atol=1e-12)
    faces = mesh.elements[:, :4][:, [[0, 1, 2], [1, 2, 3], [0, 2, 3], [0, 1, 3]]].reshape(-1, 3)
    _, count = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    assert count.max() == 2
    assert np.count_nonzero(count == 1) == 4*sectors*(layers+1)


def test_constant_profile_preserves_uniform_geometry_and_rejects_invalid_wall():
    dimensions = (100., 50., 2.)
    default, area = sweep_tube(dimensions, 32, 4)
    explicit, explicit_area = sweep_tube(dimensions, 32, 4, wall_profile=lambda z, angle: 2.)
    np.testing.assert_allclose(explicit.nodes, default.nodes, atol=1e-16)
    np.testing.assert_array_equal(explicit.elements, default.elements)
    assert explicit_area == pytest.approx(area, rel=1e-12)
    with pytest.raises(ValueError, match="admissible ellipse offset"):
        sweep_tube(dimensions, 32, 4, wall_profile=lambda z, angle: 13.)


def test_sweep_accepts_midspan_focused_rings():
    sectors, layers = 24, 4
    fractions = np.array([0., .43, .50, .57, 1.])
    mesh, area = sweep_tube((100., 50., 2.), sectors, layers, axial_fractions=fractions)
    _, reference = sweep_tube((100., 50., 2.), sectors, layers)
    corners = mesh.nodes[:(layers + 1) * 2 * sectors].reshape(layers + 1, 2, sectors, 3)
    np.testing.assert_allclose(corners[:, 0, 0, 2], fractions * LENGTH_MM / 1000)
    assert area == pytest.approx(reference)
    with pytest.raises(ValueError, match="axial fractions"):
        sweep_tube((100., 50., 2.), sectors, layers, axial_fractions=[0., .5, .5, .7, 1.])

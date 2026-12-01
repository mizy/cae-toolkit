"""Check stress probes on affine and curved tetrahedra and an analytical beam."""
import numpy as np
import pytest

from assembly import elasticity_D
from mesh_tet import TetMesh
from solve import run_solve
from stress_probe import evaluate_stress_probes, parse_stress_probe


@pytest.mark.parametrize("order", [1, 2])
def test_probe_recovers_uniform_tensor_from_affine_displacement(order):
    nodes = np.vstack((np.zeros(3), np.eye(3)))
    if order == 2:
        edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
        midsides = np.array([(nodes[a] + nodes[b]) / 2 for a, b in edges])
        midsides[0, 1] += 0.04
        nodes = np.vstack((nodes, midsides))
    mesh = TetMesh(nodes, np.arange(len(nodes)).reshape(1, -1), order, "m")
    gradient = 0.001 * np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    u = (nodes @ gradient.T).ravel()
    elasticity = elasticity_D(2.4e9, 0.36)
    strain = 0.001 * np.array([1, 5, 9, 6, 14, 10])
    probe = parse_stress_probe("0.12,0.12,0.12:0.28,0.28,0.28")
    result, = evaluate_stress_probes(mesh, u, elasticity, [probe], 1, 1)
    assert result["sample_count"] == 1728
    np.testing.assert_allclose(result["mean_stress_tensor"], elasticity @ strain, rtol=1e-10)

    outside = parse_stress_probe("0.6,0.6,0.6:0.7,0.7,0.7")
    with pytest.raises(ValueError, match="outside the solid"):
        evaluate_stress_probes(mesh, u, elasticity, [outside], 1, 1)


def test_probe_inverts_curved_tetrahedron_for_nonuniform_strain():
    corners = np.vstack((np.zeros(3), np.eye(3)))
    edges = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    reference = np.vstack((corners, [(corners[a] + corners[b]) / 2 for a, b in edges]))
    curvature = 0.24
    nodes = reference.copy()
    nodes[:, 1] *= 1 + curvature * reference[:, 0]
    mesh = TetMesh(nodes, np.arange(10).reshape(1, -1), 2, "m")
    displacement = np.zeros_like(nodes)
    displacement[:, 0] = reference[:, 1] ** 2
    bounds = parse_stress_probe("0.12,0.13,0.10:0.36,0.24,0.17")
    result, = evaluate_stress_probes(mesh, displacement.ravel(), np.eye(6), [bounds], 1, 1)

    # The physical displacement is u_x = y**2 / (1 + curvature*x)**2.
    # Integrate its derivatives over the physical box.
    lower, upper = 1 + curvature * bounds[:, 0]
    y_min, y_max = bounds[:, 1]
    mean_y_squared = (y_min**2 + y_min * y_max + y_max**2) / 3
    mean_xx = -curvature * mean_y_squared * (lower + upper) / (lower * upper)**2
    mean_xy = (y_min + y_max) / (lower * upper)
    np.testing.assert_allclose(result["mean_stress_tensor"], [mean_xx, 0, 0, mean_xy, 0, 0],
                               rtol=1e-10, atol=1e-12)


def test_probe_matches_cantilever_bending_stress():
    result = run_solve(geometry="box:100,10,10", units="mm", mesh_size=2.5,
                       fixes=["x_min"], loads=["x_max: fz=-10"], with_benchmarks=False,
                       stress_probes=["45,2,7:55,8,9"])
    gauge, = result["results"]["stress_probes"]
    # For this symmetric box, the volume mean of F(L-x)(z-zc)/I
    # equals its value at x=50 mm and z=8 mm.
    expected_sigma_xx = 10 * (100 - 50) * (8 - 5) / (10 * 10**3 / 12)
    assert gauge["mean_stress_tensor"][0] == pytest.approx(expected_sigma_xx, rel=0.01)

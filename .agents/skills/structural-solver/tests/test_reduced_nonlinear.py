import numpy as np
import pytest

from assembly import elasticity_D
from benchmark_nonlinear_compression import compression_boundary, run_compression
from mesh_tet import build_tet_mesh
from nonlinear_solid import TotalLagrangianSolid
from reduced_nonlinear import ReducedElasticEnergy, append_equilibrium_directions, solve_reduced_path


@pytest.mark.parametrize("order", (1, 2))
def test_reduced_energy_force_and_tangent_match_full_projection(order):
    mesh = build_tet_mesh("box:4,5,6", 6., order, "mm")
    solid = TotalLagrangianSolid(mesh, elasticity_D(1.5e9, .332))
    rng = np.random.default_rng(934)
    basis = rng.normal(scale=1e-5, size=(solid.dof_count, 5))
    q = rng.normal(size=5)
    full = solid.evaluate(basis @ q, tangent=True)
    model = ReducedElasticEnergy(solid, basis)
    energy, force, tangent = model.evaluate(q)
    assert energy == pytest.approx(full.energy_j, rel=1e-12)
    np.testing.assert_allclose(force, basis.T @ full.force_n, rtol=1e-11, atol=1e-15)
    np.testing.assert_allclose(tangent, basis.T @ (full.tangent_n_per_m @ basis), rtol=1e-11, atol=1e-15)


def test_training_directions_keep_prescribed_displacement_exact():
    mesh = build_tet_mesh("box:4,5,8", 6., 2, "mm")
    solid = TotalLagrangianSolid(mesh, elasticity_D(1.5e9, 0.))
    _, _, top_z, fixed, motion = compression_boundary(mesh, lock_upper=True)
    lift = np.zeros_like(mesh.nodes)
    lift[:, 2] = -mesh.nodes[:, 2] * .001 / .008
    scales = np.array([.05, .10, .20])
    displacements = scales[:, None] * lift.ravel()
    basis = append_equilibrium_directions(lift.reshape(-1, 1), scales, displacements)
    assert basis.shape == (solid.dof_count, 1)
    projection = solve_reduced_path(ReducedElasticEnergy(solid, basis), scales)
    assert projection.failed_scale is None
    lifted = projection.coordinates[1:] @ basis.T
    np.testing.assert_allclose(lifted[:, fixed], scales[:, None] * motion)
    full_forces = [-solid.evaluate(u).force_n[top_z].sum() for u in lifted]
    np.testing.assert_allclose(1000 * projection.projected_force[1:], full_forces, rtol=1e-11)


def test_full_solver_checks_reduced_initial_guess_before_accepting():
    mesh = build_tet_mesh("box:4,5,8", 6., 2, "mm")
    scales = np.array([.05, .10])
    axial = np.zeros_like(mesh.nodes)
    axial[:, 2] = -mesh.nodes[:, 2] * .001 / .008
    guesses = scales[:, None] * axial.ravel()
    # Distort the second guess so that part of the trial mesh is inverted.
    guesses[1, 0::3] = -10 * mesh.nodes[:, 0]
    baseline, _ = run_compression(mesh, 1500., 0., scales, None, lock_upper=True)
    checked, _ = run_compression(mesh, 1500., 0., scales, None, lock_upper=True, initial_guesses_m=guesses)
    assert checked["convergence_failure"] is None
    assert checked["tangent_builds"][1] == 0
    np.testing.assert_allclose(checked["force_n"], baseline["force_n"], rtol=1e-8)

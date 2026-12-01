import json
from math import comb

import numpy as np
import pytest

from assembly import assemble, elasticity_D
from benchmark_nonlinear_compression import run_compression
from mesh_tet import TetMesh, build_tet_mesh
from nonlinear_solid import PathConvergenceError, PrincipalTensionBilinear, TotalLagrangianSolid
from nonlinear_solid import recover_cell_fields, solve_displacement_path


@pytest.mark.parametrize("order", (1, 2))
def test_total_lagrangian_force_and_tangent_are_energy_derivatives(order):
    mesh = build_tet_mesh("box:4,5,6", 6., order, "mm")
    elasticity = elasticity_D(1.5e9, .32)
    model = TotalLagrangianSolid(mesh, elasticity)
    zero = np.zeros(model.dof_count)
    linear, _ = assemble(mesh.nodes, mesh.elements, elasticity, order)
    linearized = model.evaluate(zero, tangent=True).tangent_n_per_m
    assert np.max(np.abs((linearized - linear).toarray())) < 1e-12 * np.max(np.abs(linear.data))

    rng = np.random.default_rng(6)
    u = rng.normal(scale=1e-5, size=model.dof_count)
    direction = rng.normal(size=model.dof_count)
    direction /= np.linalg.norm(direction)
    perturbation = direction * 5e-8
    state = model.evaluate(u, tangent=True)
    plus = model.evaluate(u + perturbation)
    minus = model.evaluate(u - perturbation)
    assert (plus.energy_j - minus.energy_j) / 1e-7 == pytest.approx(state.force_n @ direction, rel=2e-7)
    expected = (plus.force_n - minus.force_n) / 1e-7
    np.testing.assert_allclose(state.tangent_n_per_m @ direction, expected, rtol=2e-7, atol=1e-3)


def test_finite_rigid_rotation_has_zero_energy_and_force():
    mesh = build_tet_mesh("box:4,5,6", 6., 2, "mm")
    angle = .62
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                         [np.sin(angle), np.cos(angle), 0.],
                         [0., 0., 1.]])
    model = TotalLagrangianSolid(mesh, elasticity_D(1.5e9, .32))
    state = model.evaluate((mesh.nodes @ rotation.T - mesh.nodes).ravel())
    assert state.energy_j < 1e-20
    assert state.min_det_f == pytest.approx(1., abs=1e-12)
    assert state.max_strain_norm < 1e-12
    assert np.linalg.norm(state.force_n) < 1e-8


@pytest.mark.parametrize("green_axial", (-.02, -.012, .002, .022))
def test_principal_tension_recovers_bilinear_uniaxial_stress(green_axial):
    mesh = build_tet_mesh("box:4,5,6", 6., 2, "mm")
    young, poisson = 1.5e9, .32
    law = PrincipalTensionBilinear(.006, .72)
    elasticity = elasticity_D(young, poisson)
    lame, shear = elasticity[0, 1], elasticity[3, 3]
    drop = young * (1. - law.post_knee_tangent_ratio)
    lateral = -poisson * green_axial
    if lateral > law.knee_green_strain:
        lateral = (-lame * green_axial - drop * law.knee_green_strain) / (2. * (lame + shear) - drop)
    green = np.array([green_axial, lateral, lateral])
    stretch = np.sqrt(1. + 2. * green)
    displacement = (mesh.nodes * (stretch - 1.)).ravel()
    stress, strain = recover_cell_fields(mesh, elasticity, displacement, tensile=law)
    second_piola = (lame * green.sum() + 2. * shear * green_axial
                    - drop * max(green_axial - law.knee_green_strain, 0.))
    expected = np.diag([second_piola * stretch[0]**2 / np.prod(stretch), 0., 0.])
    np.testing.assert_allclose(strain, np.broadcast_to(np.diag(green), strain.shape), atol=1e-13)
    np.testing.assert_allclose(stress, np.broadcast_to(expected, stress.shape), atol=1e-6)
    model = TotalLagrangianSolid(mesh, elasticity, tensile=law)
    upper = np.isclose(mesh.nodes[:, 0], .004)
    reaction = model.evaluate(displacement).force_n.reshape(-1, 3)[upper, 0].sum()
    assert reaction == pytest.approx(second_piola * stretch[0] * .005 * .006, rel=2e-11)


@pytest.mark.parametrize("green_principal", ((.023, .023, -.008), (.027, .009, -.006)))
def test_principal_tension_consistent_tangent_in_mixed_rotated_state(green_principal):
    mesh = build_tet_mesh("box:4,5,6", 6., 2, "mm")
    model = TotalLagrangianSolid(mesh, elasticity_D(1.5e9, .32), tensile=PrincipalTensionBilinear(.006, .72))
    rotation, _ = np.linalg.qr(np.random.default_rng(61).normal(size=(3, 3)))
    affine = (rotation * (np.sqrt(1. + 2. * np.array(green_principal)) - 1.)) @ rotation.T
    displacement = (mesh.nodes @ affine.T).ravel()
    direction = np.random.default_rng(27).normal(size=model.dof_count)
    direction /= np.linalg.norm(direction)
    h = 1e-8
    center = model.evaluate(displacement, tangent=True)
    plus, minus = (model.evaluate(displacement + sign * h * direction) for sign in (1, -1))
    assert ((plus.energy_j - minus.energy_j) / (2. * h)
            == pytest.approx(center.force_n @ direction, rel=2e-8))
    np.testing.assert_allclose(center.tangent_n_per_m @ direction, (plus.force_n - minus.force_n) / (2. * h),
                               rtol=1e-7, atol=1e-5)


def test_total_lagrangian_force_retains_strain_below_unit_roundoff():
    mesh = build_tet_mesh("box:4,5,6", 6., 2, "mm")
    elasticity = elasticity_D(1.5e9, .32)
    model = TotalLagrangianSolid(mesh, elasticity)
    motion = np.zeros_like(mesh.nodes)
    motion[:, 0] = 2e-17 * mesh.nodes[:, 0]
    linear, _ = assemble(mesh.nodes, mesh.elements, elasticity, mesh.order)
    expected = linear @ motion.ravel()
    actual = model.evaluate(motion.ravel()).force_n
    assert np.linalg.norm(actual - expected) <= 1e-12 * np.linalg.norm(expected)


def test_prescribed_compression_matches_homogeneous_stvk_closed_form():
    mesh = build_tet_mesh("box:4,5,8", 4., 2, "mm")
    e_pa = 1.5e9
    model = TotalLagrangianSolid(mesh, elasticity_D(e_pa, 0.))
    z = mesh.nodes[:, 2]
    upper = np.isclose(z, .008)
    fixed = np.flatnonzero((upper | np.isclose(z, 0.)).repeat(3))
    motion = np.where(upper[fixed // 3] & (fixed % 3 == 2), -1e-3, 0.)
    targets = np.array([.08, .16])
    _, first, last = solve_displacement_path(model, fixed, motion, targets)
    exact = solve_displacement_path(model, fixed, motion, targets, reuse_tangent=False)
    for result in (first, last):
        stretch = 1 - result.scale * 1e-3 / .008
        strain = .5 * (stretch**2 - 1)
        area_m2 = .004 * .005
        expected = -e_pa * strain * stretch * area_m2
        measured = -result.state.force_n.reshape(-1, 3)[upper, 2].sum()
        assert measured == pytest.approx(expected, rel=2e-7)
        assert result.free_relative_residual < 1e-8
    np.testing.assert_allclose(last.state.force_n, exact[-1].state.force_n, atol=3e-6)
    assert sum(step.tangent_builds for step in (first, last)) < sum(step.tangent_builds for step in exact)


@pytest.mark.parametrize("reuse_across_steps", (False, True))
def test_unreachable_path_reports_last_valid_steps(reuse_across_steps):
    mesh = build_tet_mesh("box:4,5,8", 6., 1, "mm")
    model = TotalLagrangianSolid(mesh, elasticity_D(1.5e9, 0.))
    motion = np.zeros_like(mesh.nodes)
    motion[:, 2] = -mesh.nodes[:, 2]
    with pytest.raises(PathConvergenceError) as stopped:
        solve_displacement_path(model, np.arange(model.dof_count), motion.ravel(), np.array([.2, 1.1]),
                                reuse_across_steps=reuse_across_steps)
    failure = stopped.value
    scales = np.array([step.scale for step in failure.steps])
    assert scales[1] == .2
    assert np.all(np.diff(scales) > 0)
    assert scales[-1] < 1. < failure.failed_scale
    assert all(step.state.min_det_f > 0 for step in failure.steps)


def test_factor_can_span_increments_without_changing_equilibrium():
    mesh = build_tet_mesh("box:4,5,8", 4., 2, "mm")
    targets = np.linspace(.04, .20, 5)
    before, before_steps = run_compression(mesh, 1500., .32, targets, None, lock_upper=True)
    after, after_steps = run_compression(mesh, 1500., .32, targets, None, lock_upper=True, reuse_across_steps=True)
    assert before["convergence_failure"] is after["convergence_failure"] is None
    assert sum(after["tangent_builds"]) < sum(before["tangent_builds"])
    assert after["max_relative_free_residual"] < 1e-8
    np.testing.assert_allclose(after["force_n"], before["force_n"], rtol=1e-8)
    for old, new in zip(before_steps, after_steps, strict=True):
        np.testing.assert_allclose(new.displacement_m, old.displacement_m, rtol=1e-8, atol=1e-11)


def test_stable_pattern_retains_zeros_and_represents_the_same_tangent(monkeypatch):
    mesh = build_tet_mesh("box:4,5,8", 4., 2, "mm")
    solid = TotalLagrangianSolid(mesh, elasticity_D(1.5e9, .32))
    u0 = np.zeros(solid.dof_count)
    u1 = np.random.default_rng(8).normal(scale=1e-5, size=solid.dof_count)
    solid.evaluate(u0)
    assert solid._uncached_tangent_coordinates is None
    first = solid.evaluate(u0, tangent=True, keep_pattern=True).tangent_n_per_m
    assert solid._uncached_tangent_coordinates is None
    indices, indptr = first.indices.copy(), first.indptr.copy()
    first.eliminate_zeros()
    standard = solid.evaluate(u1, tangent=True).tangent_n_per_m

    def forbid_coo(*args, **kwargs):
        pytest.fail("a tangent with a cached pattern should avoid COO assembly")

    monkeypatch.setattr("nonlinear_solid.coo_matrix", forbid_coo)
    next_state = solid.evaluate(u1, tangent=True, keep_pattern=True).tangent_n_per_m
    np.testing.assert_array_equal(indptr, next_state.indptr)
    np.testing.assert_array_equal(indices, next_state.indices)
    np.testing.assert_allclose(next_state.toarray(), ((standard + standard.T) * .5).toarray(), atol=1e-7)


def test_benchmark_history_serializes_with_python_scalars():
    mesh = build_tet_mesh("box:4,5,8", 6., 2, "mm")
    report, _ = run_compression(mesh, 1500., 0., np.array([.05, .10]), None)
    decoded = json.loads(json.dumps(report, allow_nan=False))
    assert decoded["inserted_steps"] == 0
    assert decoded["last_converged_displacement_mm"] == .10
    assert decoded["convergence_failure"] is None


@pytest.mark.parametrize("order", (1, 2))
def test_cell_stress_rotates_and_keeps_material_strain(order):
    mesh = build_tet_mesh("box:4,5,8", 6., order, "mm")
    modulus = 1.5e9
    stretch, angle = .96, .61
    rotation = np.array([[np.cos(angle), 0., np.sin(angle)], [0., 1., 0.],
                         [-np.sin(angle), 0., np.cos(angle)]])
    deformation = rotation @ np.diag([1., 1., stretch])
    displacement = (mesh.nodes @ (deformation - np.eye(3)).T + [.001, .002, -.004]).ravel()
    stress, strain = recover_cell_fields(mesh, elasticity_D(modulus, 0.), displacement)
    expected_strain = .5 * (stretch**2 - 1)
    axial = rotation[:, 2]
    expected_stress = modulus * expected_strain * stretch * np.outer(axial, axial)
    np.testing.assert_allclose(stress, np.broadcast_to(expected_stress, stress.shape), atol=2e-5)
    np.testing.assert_allclose(strain, np.broadcast_to(np.diag([0., 0., expected_strain]), strain.shape), atol=1e-12)


def test_quadratic_tet_stress_is_averaged_over_current_volume():
    height = .006
    corners = height * np.vstack((np.zeros(3), np.eye(3)))
    edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    nodes = np.vstack((corners, [(corners[i] + corners[j]) / 2 for i, j in edges]))
    mesh = TetMesh(nodes, np.arange(10)[None, :], 2, "m")
    a, b = .95, .2
    displacement = np.zeros_like(nodes)
    z = nodes[:, 2]
    displacement[:, 2] = (a - 1) * z + b * z**2 / (2 * height)
    modulus = 1.5e9
    stress, strain = recover_cell_fields(mesh, elasticity_D(modulus, 0.), displacement.ravel())

    def mean_power(power):
        return sum(comb(power, k) * a**(power - k) * b**k * 6 / ((k + 1) * (k + 2) * (k + 3))
                   for k in range(power + 1))

    expected_stress = .5 * modulus * (mean_power(4) - mean_power(2)) / mean_power(1)
    assert stress[0, 2, 2] == pytest.approx(expected_stress, abs=2e-5)
    assert strain[0, 2, 2] == pytest.approx(.5 * (mean_power(2) - 1), abs=1e-13)

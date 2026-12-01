import numpy as np
import pytest
from scipy.sparse import csr_matrix

from contact_constraint_solver import ContactConstraintSolver
from contact_coulomb import FixedNormalFriction, lateral_rigid_basis, recover_friction_fields, solve_friction_disks
from contact_projection_cache import ContactProjectionCache
from platen_contact import prepare_platen


def test_platen_closes_known_gaps_with_compressive_reactions():
    stiffness = csr_matrix(np.diag([1., 1.5e6, 2e6]))
    kernel = prepare_platen(stiffness, [0], [1, 2])
    gap = np.array([0., .00015])
    for travel in (0., .0001, .00015, .00023):
        reaction, separation = kernel.solve(travel, gap)
        expected = np.array([1.5e6, 2e6]) * np.maximum(travel-gap, 0.)
        np.testing.assert_allclose(reaction, expected, atol=1e-9)
        np.testing.assert_allclose(separation, np.maximum(gap-travel, 0.), atol=1e-13)
        np.testing.assert_allclose(stiffness @ kernel.displacement(reaction), np.r_[0., -expected], atol=1e-9)
    with pytest.raises(ValueError, match="nonnegative"):
        kernel.solve(.0001, [0., -.00015])


def test_contact_displacement_can_close_a_neighboring_gap_without_tension():
    # Coupling pulls the second node down while its gap remains open.
    matrix = np.array([[1., 0., 0.], [0., 4e6, -2e6], [0., -2e6, 3e6]])
    kernel = prepare_platen(csr_matrix(matrix), [0], [1, 2])
    reaction, separation = kernel.solve(.0003, [0., .0002])
    expected_displacement = [0., -.0003, -.0002]
    np.testing.assert_allclose(kernel.displacement(reaction), expected_displacement, atol=1e-12)
    np.testing.assert_allclose(reaction, [800., 0.], atol=1e-8)
    np.testing.assert_allclose(separation, [0., .0001], atol=1e-12)


def test_contact_constraint_factor_solves_changed_nodes_and_pinned_travel():
    matrix = 5. * np.eye(9) - np.eye(9, k=-1) - np.eye(9, k=1)
    pinned = np.arange(3)
    free = np.arange(3, 9)
    candidates = np.array([5, 8])
    reduced = matrix[np.ix_(free, free)]

    def factor(rhs):
        return np.linalg.solve(reduced, rhs)

    solver = ContactConstraintSolver(csr_matrix(matrix), pinned, free, candidates, factor)
    load = np.zeros(9)
    load[4] = -.002
    for nodes, held in (([5], pinned), ([8], pinned), ([5, 8], pinned[:2]), ([], pinned[:2])):
        fixed = np.array([*held, *nodes])
        remaining = np.setdiff1d(np.arange(9), fixed)
        known = np.zeros(9)
        if 2 in held:
            known[2] = -.0003
        known[nodes] = -.0001
        nodal = {"fixed_dofs": fixed.tolist(), "load_vector": load.tolist(),
                 "prescribed_displacements_m": [[dof, known[dof]] for dof in fixed if known[dof] != 0.]}
        stats, displacement = solver.solve(nodal)
        expected = known.copy()
        expected[remaining] = np.linalg.solve(matrix[np.ix_(remaining, remaining)], (load - matrix @ known)[remaining])
        np.testing.assert_allclose(displacement, expected, atol=1e-15, rtol=1e-11)
        np.testing.assert_allclose([item[1] for item in stats["prescribed_reactions_n"]],
                                   (matrix @ expected - load)[fixed], atol=1e-15, rtol=1e-11)
    assert stats["cached_contact_columns"] == 2
    assert stats["cached_release_columns"] == 1
    assert not solver.accepts([0, 2, 5])
    assert solver.uncached_columns([0, 1, 5, 8]) == 0


def test_contact_preview_matches_full_field_when_a_normal_restraint_is_released():
    matrix = 5. * np.eye(9) - np.eye(9, k=-1) - np.eye(9, k=1)
    pinned = np.array([0, 1, 2, 5])
    free = np.setdiff1d(np.arange(9), pinned)
    candidates = np.array([4, 8])
    reduced = matrix[np.ix_(free, free)]
    solver = ContactConstraintSolver(csr_matrix(matrix), pinned, free, candidates,
                                     lambda rhs: np.linalg.solve(reduced, rhs))
    solver._project([solver.lookup[8]], observe_pins=True)
    assert solver.lookup[8] in solver.pin_reactions
    fixed = [0, 1, 2, 8]
    moving = [[2, -.0002], [8, -.0001]]
    observed = [8, 2, 4, 5]
    trial, reactions, _ = solver.preview(fixed, moving, observed)
    stats, field = solver.solve({"fixed_dofs": fixed, "load_vector": [0.] * 9,
                                "prescribed_displacements_m": moving})
    np.testing.assert_allclose(trial, field[observed], atol=1e-15)
    np.testing.assert_allclose([reactions[i] for i in fixed],
                               [v for _, v in stats["prescribed_reactions_n"]], atol=1e-15)
    state = solver.projected_state(fixed, moving, observed)
    recovered_stats, recovered = solver.recover_projected(state)
    assert recovered_stats["recovered_from_projected_state"]
    np.testing.assert_allclose(recovered, field, atol=1e-15)
    np.testing.assert_allclose([v for _, v in recovered_stats["prescribed_reactions_n"]],
                               [v for _, v in stats["prescribed_reactions_n"]], atol=1e-15)


def test_contact_response_disk_cache_is_reused_only_for_the_same_operator(tmp_path):
    matrix = 5. * np.eye(9) - np.eye(9, k=-1) - np.eye(9, k=1)
    stiffness = csr_matrix(matrix)
    pinned = np.array([0, 1, 2, 5])
    free = np.setdiff1d(np.arange(9), pinned)
    candidates = np.array([4, 8])
    reduced = matrix[np.ix_(free, free)]
    fixed = [0, 1, 2, 8]
    prescribed = [[2, -.0002], [8, -.0001]]
    observed = [8, 2, 4, 5]
    cache = ContactProjectionCache(tmp_path, stiffness, pinned, candidates)
    cold = ContactConstraintSolver(stiffness, pinned, free, candidates,
                                   lambda rhs: np.linalg.solve(reduced, rhs), projection_cache=cache)
    expected, forces, _ = cold.preview(fixed, prescribed, observed)
    assert cold.computed_columns == 3

    def forbid_solve(rhs):
        raise AssertionError("the exact same operator should use its disk responses")

    warm_cache = ContactProjectionCache(tmp_path, stiffness.copy(), pinned, candidates)
    warm = ContactConstraintSolver(stiffness, pinned, free, candidates, forbid_solve, projection_cache=warm_cache)
    actual, reactions, _ = warm.preview(fixed, prescribed, observed)
    np.testing.assert_array_equal(actual, expected)
    assert reactions == forces
    assert warm.loaded_columns == 3 and warm.computed_columns == 0
    changed = stiffness.copy()
    changed.data[0] += 1.
    assert ContactProjectionCache(tmp_path, changed, pinned, candidates).path != cache.path
    assert ContactProjectionCache(tmp_path, stiffness, pinned, candidates[::-1]).path != cache.path
    (cache.path / "contact-1.npz").write_bytes(b"corrupt")
    repaired = ContactConstraintSolver(stiffness, pinned, free, candidates,
                                       lambda rhs: np.linalg.solve(reduced, rhs), projection_cache=cache)
    np.testing.assert_array_equal(repaired.preview(fixed, prescribed, observed)[0], expected)
    assert repaired.computed_columns == 1 and repaired.loaded_columns == 2


def test_extra_restraint_uses_cached_primary_and_pinned_response_through_reciprocity(tmp_path):
    matrix = 5. * np.eye(9) - np.eye(9, k=-1) - np.eye(9, k=1)
    stiffness = csr_matrix(matrix)
    pinned = np.array([0, 1, 2, 5])
    free = np.setdiff1d(np.arange(9), pinned)
    candidates = np.array([4, 8])
    reduced = matrix[np.ix_(free, free)]

    def factor(rhs):
        return np.linalg.solve(reduced, rhs)

    cache = ContactProjectionCache(tmp_path, stiffness, pinned, candidates)
    base = ContactConstraintSolver(stiffness, pinned, free, candidates, factor, projection_cache=cache)
    base.preview([0, 1, 2, 8], [[2, -.0002], [8, -.0001]], [8, 2, 4, 5])
    augmented = ContactConstraintSolver(stiffness, pinned, free, candidates, factor,
                                        projection_cache=cache, extra_dofs=[7])
    fixed = [0, 1, 2, 7, 8]
    moving = [[2, -.0002], [7, .00005], [8, -.0001]]
    state = augmented.projected_state(fixed, moving, [8, 2, 4, 5])
    stats, actual = augmented.recover_projected(state)
    expected = np.zeros(9)
    for dof, value in moving:
        expected[dof] = value
    np.testing.assert_array_equal(augmented._prescribed_force(expected), stiffness @ expected)
    elastic = np.setdiff1d(np.arange(9), fixed)
    expected[elastic] = np.linalg.solve(matrix[np.ix_(elastic, elastic)], -(matrix @ expected)[elastic])
    np.testing.assert_allclose(actual, expected, atol=1e-15)
    np.testing.assert_allclose([force for _, force in stats["prescribed_reactions_n"]], (matrix @ expected)[fixed], atol=1e-15)
    assert augmented.loaded_columns == 3 and augmented.computed_columns == 1
    assert len(list(cache.path.glob("contact-*.npz"))) == 1

    def forbid_solve(rhs):
        pytest.fail("the same supplemental observation layout should reuse its response")

    warm = ContactConstraintSolver(stiffness, pinned, free, candidates, forbid_solve,
                                   projection_cache=cache, extra_dofs=[7])
    loaded = warm.projected_state(fixed, moving, [8, 2, 4, 5])
    np.testing.assert_array_equal(loaded.displacement, state.displacement)
    assert loaded.reactions == state.reactions
    assert warm.loaded_columns == 4 and warm.computed_columns == 0
    assert warm.uncached_columns(fixed) == 0
    assert cache.extra_columns([3, 7]).path != cache.extra_columns([7, 3]).path

    changed = ContactConstraintSolver(stiffness, pinned, free, candidates, factor,
                                      projection_cache=cache, extra_dofs=[3, 7])
    assert changed.uncached_columns(fixed) == 1
    np.testing.assert_array_equal(changed.projected_state(fixed, moving, [8, 2, 4, 5]).displacement, state.displacement)
    assert changed.loaded_columns == 3 and changed.computed_columns == 1
    (warm.extra_disk_cache.path / f"contact-{warm.lookup[7]}.npz").write_bytes(b"corrupt")
    repaired = ContactConstraintSolver(stiffness, pinned, free, candidates, factor,
                                       projection_cache=cache, extra_dofs=[7])
    np.testing.assert_array_equal(repaired.projected_state(fixed, moving, [8, 2, 4, 5]).displacement, state.displacement)
    assert repaired.loaded_columns == 3 and repaired.computed_columns == 1


def test_coulomb_disks_balance_rigid_modes_and_saturate_the_lower_pressure_side():
    basis = lateral_rigid_basis(np.array([[-.032, 0., 0.], [.032, 0., 0.]]))
    compliance = 2e-7 * np.eye(4)
    drift = np.array([1e-6, 0., -1e-6, 0.])
    force, rigid, residual = solve_friction_disks(compliance, drift, basis, np.array([.2, .4]))
    np.testing.assert_allclose(force, [-.2, 0., .2, 0.], atol=1e-8)
    np.testing.assert_allclose(rigid, [.96e-6, 0., 0.], atol=1e-12)
    assert residual < 1e-7


def test_coulomb_disks_supply_a_required_resultant():
    basis = lateral_rigid_basis(np.array([[-.032, 0., 0.], [.032, 0., 0.]]))
    compliance = 2e-7 * np.eye(4)
    force, motion, residual = solve_friction_disks(compliance, np.zeros(4), basis, np.array([.3, .3]),
                                                 resultant=np.array([.20, 0., 0.]))
    np.testing.assert_allclose(force, [.10, 0., .10, 0.], atol=1e-8)
    np.testing.assert_allclose(motion, [-2e-8, 0., 0.], atol=1e-12)
    assert residual < 1e-7


def test_coulomb_rigid_motion_can_ignore_a_nearly_unloaded_support():
    basis = lateral_rigid_basis(np.array([[-.032, 0., 0.], [.032, 0., 0.], [0., .005, 0.]]))
    compliance = 1e-6 * np.eye(6)
    drift = np.array([4e-8, 0., -4e-8, 0., 8e-8, 0.])
    radii = np.array([.1, .1, 8e-8])
    force, motion, residual = solve_friction_disks(compliance, drift, basis, radii)
    np.testing.assert_allclose(force[:4], [-.04, 0., .04, 0.], atol=1e-6)
    np.testing.assert_allclose(basis.reshape(-1, 3).T @ force, 0., atol=1e-7)
    assert np.max(np.abs(motion)) < 1e-12
    assert residual < 1e-6


@pytest.mark.parametrize("replace_normal_restraints", [False, True])
def test_coulomb_elastic_response_matches_direct_solve(replace_normal_restraints):
    matrix = 5. * np.eye(12) - np.eye(12, k=-1) - np.eye(12, k=1)
    pinned = np.array([0, 1, 2, 5])
    free = np.setdiff1d(np.arange(12), pinned)
    reduced = matrix[np.ix_(free, free)]
    solver = ContactConstraintSolver(csr_matrix(matrix), pinned, free, np.array([8, 11]),
                                     lambda rhs: np.linalg.solve(reduced, rhs), extra_dofs=[4, 7, 9, 10])
    fixed = np.array([0, 1, 2, 8, 11]) if replace_normal_restraints else pinned
    observed = np.array([2, 5, 8, 11])
    tangent = np.array([0, 4, 9, 10])
    prescribed = [[2, -.0002]]
    if replace_normal_restraints:
        prescribed.extend([[8, -.0001], [11, -.00015]])
    result = FixedNormalFriction(solver, fixed, prescribed, observed, tangent)
    applied = np.array([.0001, -.00004, -.00002, .00003])
    expected = np.zeros(12)
    load = np.zeros(12)
    load[tangent] = applied
    for dof, value in prescribed:
        expected[dof] = value
    left = np.setdiff1d(np.arange(12), fixed)
    expected[left] = np.linalg.solve(matrix[np.ix_(left, left)], (load - matrix @ expected)[left])
    expected_reaction = matrix @ expected - load
    displacement, reaction = result.normal_response(applied)
    np.testing.assert_allclose(displacement, expected[observed], atol=1e-15)
    np.testing.assert_allclose([reaction[i] for i in fixed], expected_reaction[fixed], atol=1e-15)
    np.testing.assert_allclose(result.tangential_motion + result.compliance @ applied, expected[tangent], atol=1e-15)
    observed_tangential = np.array([0, 4, 7, 9, 10])
    np.testing.assert_allclose(result.tangential_response(applied, observed_tangential),
                               expected[observed_tangential], atol=1e-15)
    zero = np.zeros_like(applied)
    states = list(recover_friction_fields([(result, applied), (result, zero)]))
    np.testing.assert_allclose(states[0][1], expected, atol=1e-15)
    np.testing.assert_allclose(states[1][1], next(recover_friction_fields([(result, zero)]))[1], atol=1e-15)

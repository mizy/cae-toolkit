import numpy as np
import pytest
import trimesh

import benchmark_lattice_unilateral_contact as contact_benchmark
from benchmark_lattice_tilt_sensitivity import refinement_forces
from benchmark_lattice_stick_tangent import PROBE_TRAVEL_M, load_increment_support, tangent_deck
from benchmark_lattice_support_stick_path import support_traction
from assembly import TET10_GAUSS_DN, assemble, elasticity_D, tetrahedron_jacobian
from benchmark_pla_flexure import ThreePointBendGeometry, make_mesh, nodal_conditions
from benchmark_pla_ara_conditioning import collapse_certificate
from benchmark_ara_compression_geometry import compact_surface
from benchmark_pla_ara_refinement import recovered_stress_indicator
from benchmark_pla_lattice_compression import platen_conditions
from benchmark_lattice_fixture_compliance import run_conditions
from benchmark_lattice_layer_shear import energy_fractions, material_for_ratio
from benchmark_lattice_bending_contact import TRAVEL_M, compression_only_bound, pad_nodes, rigid_fixture_response
from benchmark_lattice_unilateral_contact import (
    contact_state, force_interpolation_bounds, head_tilt_gap, next_contact_set, roller_gap, window_stiffness_bounds,
)
from benchmark_lattice_cross_mode_shear import compliance_projection, fit_joint
from benchmark_lattice_seating_transfer import FORCE_N, SHAPES, compare_curves, compliance_intervals
from benchmark_pla_lattice_transfer import audit_fixture, compare_transfers, insert_fixture_line
from mesh_tet import TetMesh, elevate_tet_mesh, write_msh22
from native_solver import NATIVE_BIN, assemble_native_csr


def test_sliding_platens_constrain_normals_and_only_three_in_plane_anchors():
    coordinates = .01 * np.array([[x, y, z] for x in (0., 1.) for y in (0., 1.) for z in (0., 1.)])
    lower, upper, sliding = platen_conditions(coordinates, 1, stick=False)
    _, _, sticking = platen_conditions(coordinates, 1, stick=True)
    assert set(sliding[sliding % 3 == 1]) == set(3 * np.r_[lower, upper] + 1)
    assert len(sliding[sliding % 3 != 1]) == 3
    assert len(set(sliding)) == 11
    assert set(sliding).issubset(sticking)
    assert len(set(sticking)) == 24


def test_ara_contact_weld_merges_only_roundoff_duplicates_and_compacts_faces():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [5e-14, 0., 0.], [5e-6, 0., 0.]])
    mesh = compact_surface(points, np.array([[0, 3, 2], [3, 1, 2], [4, 2, 1]]), merge_distance=1e-12)
    assert len(mesh.faces) == 2
    assert not np.any(mesh.vertices[:, 0] == 5e-14)
    assert np.any(mesh.vertices[:, 0] == 5e-6)


def test_straight_t10_uses_the_corner_map_in_a_mixed_translated_batch():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., .125]])
    straight = elevate_tet_mesh(points, np.array([[0, 1, 2, 3]]), "m", "tetrahedron")
    xyz = straight.nodes[straight.elements[0]]
    curved = xyz.copy()
    curved[4, 0] += .015625
    offset = 2.**36
    batch = np.stack((xyz, curved)) + offset
    for dN in TET10_GAUSS_DN:
        jacobian = tetrahedron_jacobian(batch, dN, 2)
        np.testing.assert_array_equal(jacobian[0], np.diag([1., 2., .125]))
        np.testing.assert_allclose(jacobian[1], dN.T @ curved, atol=1e-15)


def test_split_fixture_retains_watertightness_at_adjacent_skin_faces():
    box = trimesh.creation.box(extents=(10., 4., 3.))
    vertices, faces = insert_fixture_line(box.vertices, box.faces, x=1., z=1.5)
    cut = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    assert cut.is_volume
    np.testing.assert_allclose(cut.volume, box.volume)
    endpoints = cut.vertices[cut.edges_unique]
    on_line = np.all(np.isclose(endpoints[..., 0], 1.) & np.isclose(endpoints[..., 2], 1.5), axis=1)
    np.testing.assert_allclose(np.abs(np.diff(endpoints[on_line, :, 1], axis=1)).sum(), 4.)
    np.testing.assert_array_equal(cut.vertices[:len(box.vertices)], box.vertices)


def test_fixture_audit_rejects_load_nodes_from_a_different_edge(tmp_path):
    geometry = ThreePointBendGeometry(10., 4., 3., 8.)
    nodes, elements = make_mesh(tmp_path / "test.msh", 2., geometry)
    fixture, _ = nodal_conditions(nodes, geometry)
    mesh = TetMesh(nodes, elements, 2, "m")
    audit = audit_fixture(mesh, fixture)
    assert audit["load"]["width_mm"] == pytest.approx(geometry.width)
    driver = fixture["load_nodes"]
    support = fixture["fixed_dofs"][1] // 3
    with pytest.raises(ValueError, match="off the exterior mesh"):
        audit_fixture(mesh, {**fixture, "load_nodes": [driver[0], support, *driver[2:]]})


def test_common_modulus_transfer_scores_only_the_other_geometry():
    cases = {}
    for name, predicted, measured in (("A", 100., 25.), ("B", 200., 50.)):
        cases[name] = {"comparison": {
            "finest_t10_stiffness_n_per_mm": predicted,
            "published_median_stiffness_n_per_mm": measured,
            "raw_curve_window_medians_n_per_mm": {"0.15–0.3": measured},
            "finest_reaction_checked_t10": "t10_finer",
            "t10_stiffness_change_by_step": [{"relative_change": -.002}],
        }}
    row, reverse = compare_transfers(cases, 3000.)["published"]
    assert row["calibration_geometry"] == "A" and row["holdout_geometry"] == "B"
    assert row["effective_young_modulus_mpa"] == pytest.approx(750.)
    assert row["effective_modulus_holdout_n_per_mm"] == pytest.approx(50.)
    assert row["series_compliance_holdout_n_per_mm"] == pytest.approx(1. / (.005 + .03))
    assert reverse["effective_modulus_holdout_n_per_mm"] == pytest.approx(25.)


def test_collapse_certificate_counts_the_cumulative_vertex_motion():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1e-4, 0., 0.]])
    candidate = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    source = np.vstack(([0, 2, 4], [4, 2, 1], [0, 4, 3], [4, 1, 3], candidate[2:]))
    trace = [{"operator": "independent_short_edge_collapse", "collapsed_point_id": 4, "kept_point_id": 0}]
    assert collapse_certificate(points, source, candidate, trace, .001) == pytest.approx(1e-4)
    with pytest.raises(ValueError, match="motion exceeds"):
        collapse_certificate(points, source, candidate, trace, 1e-5)


def test_recovered_stress_estimator_distinguishes_uniform_and_varying_strain():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    mesh = elevate_tet_mesh(points, np.array([[0, 1, 2, 3]]), "m", "tetrahedron")
    affine = .01 * mesh.nodes
    varying = affine.copy()
    varying[:, 0] *= mesh.nodes[:, 0]
    uniform_score = recovered_stress_indicator(mesh, affine.ravel(), 3000.)
    varying_score = recovered_stress_indicator(mesh, varying.ravel(), 3000.)
    assert uniform_score.shape == varying_score.shape == (1,)
    assert varying_score[0] > 0.
    assert uniform_score[0] < 1e-24 * varying_score[0]


def test_recovery_preserves_affine_classification_on_the_thin_ara_cell():
    points = np.array([
        [.02071344947793855, .015321762176033434, -.03557265853881836],
        [.02071344947793315, .015321762545030251, -.03557265853881836],
        [.020713449477933153, .015321762544888269, -.03557265853881836],
        [.021456380884408544, .015321758596367745, -.03677265930175781],
    ])
    mesh = elevate_tet_mesh(points, np.array([[0, 1, 2, 3]]), "m", "thin ARA cell")
    scores = recovered_stress_indicator(mesh, (.001 * mesh.nodes).ravel(), 3000.)
    assert np.isfinite(scores).all() and np.all(scores >= 0.)


def test_seating_curve_fit_excludes_the_geometry_and_force_holdouts():
    stiffness = dict(zip(SHAPES, (6000., 10000., 3500.), strict=True))
    increment = FORCE_N - FORCE_N[0]
    fixture = .0003 * increment - .02 * np.expm1(-increment / 150.)
    travel = {name: np.tile(increment / k + fixture, (6, 1)) for name, k in stiffness.items()}
    original = compare_curves(FORCE_N, travel, stiffness)["ARA"]["models"]["load_dependent_series"]
    for curve in travel.values():
        curve[:, FORCE_N > 600.] += .04
    travel["ARA"] *= 1.2
    changed = compare_curves(FORCE_N, travel, stiffness)["ARA"]["models"]["load_dependent_series"]
    assert changed["predicted_travel_mm"] == original["predicted_travel_mm"]
    assert changed["held_out"]["high_force_rmse_mm"] > original["held_out"]["high_force_rmse_mm"]


def test_compliance_interval_expansion_allows_incompatible_specimen_ranges():
    stiffness = dict(zip(SHAPES, (6000., 10000., 3500.), strict=True))
    increment = FORCE_N - FORCE_N[0]
    travel = {name: np.tile(increment * (1.2 / k + .00025), (6, 1)) for name, k in stiffness.items()}
    band = "600–800 N"
    initial = compliance_intervals(FORCE_N, travel, stiffness)[band]
    assert initial["minimum_relative_interval_expansion_with_shared_modulus"] == pytest.approx(0.)
    travel["ARA"] *= 1.5
    different = compliance_intervals(FORCE_N, travel, stiffness)[band]
    assert different["minimum_relative_interval_expansion_with_shared_modulus"] > .01


def test_layer_shear_variation_preserves_normal_elasticity_and_uses_engineering_shear():
    modulus = 3000.
    base = np.asarray(material_for_ratio(modulus, 1, .25)["stiffness_pa"])
    reference = elasticity_D(modulus * 1e6, .37)
    np.testing.assert_allclose(base[:3, :3], reference[:3, :3], rtol=1e-14)
    np.testing.assert_allclose(np.diag(base)[3:] / np.diag(reference)[3:], [.25, .25, 1.])
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    mesh = elevate_tet_mesh(points, np.array([[0, 1, 2, 3]]), "m", "pure shear")
    u = np.zeros_like(mesh.nodes)
    u[:, 0] = .01 * mesh.nodes[:, 1]
    fractions, energy = energy_fractions(mesh, u.ravel(), modulus)
    np.testing.assert_allclose(fractions, [1., 0., 0.], atol=1e-14)
    assert energy == pytest.approx(.5 * reference[3, 3] * .01**2 / 6.)


def test_two_bending_fields_enclose_an_independent_midpoint_compliance():
    diagonal = np.array([4., 2., 1.3])
    shear = np.array([1., 6., 3.])
    load = np.array([1., .6, -.8])
    first = load / (diagonal + shear)
    last = load / (diagonal + .25 * shear)
    result = compliance_projection([load @ first, load @ last],
                                   [shear @ first**2, shear @ last**2], [.25, .5, 1.])
    assert result["projected_rank"] == 2
    middle = result["ratios"]["0.5"]
    exact = float(load @ (load / (diagonal + .5 * shear)))
    assert middle["compliance_mm_per_n"] <= exact <= middle["secant_upper_mm_per_n"]


def test_rigid_bending_line_work_uses_the_moving_reactions():
    conditions = {"nodal": {"load_vector": [0.] * 9, "prescribed_displacements_m": [[2, -.0001], [5, -.0001]]}}
    stats = {"prescribed_reactions_n": [[2, -2.], [5, -3.], [8, 5.]], "reaction_balance": 0., "strain_energy_j": .00025}
    displacement = np.zeros(9)
    displacement[[2, 5]] = -.0001
    result = rigid_fixture_response(conditions, stats, displacement)
    assert result["stiffness_n_per_mm"] == pytest.approx(50.)
    assert result["line_nodes_in_tension"] == 0


def test_bending_pad_strips_expand_only_the_respective_outer_plane():
    nodes = .001 * np.array([[-10., 0., 0.], [10., 0., 0.], [0., 0., 5.], [-8., 2., 0.],
                            [8., 2., 0.], [2., 2., 5.], [2., 2., 4.], [-6., 2., 0.]])
    conditions = {"nodal": {"fixed_dofs": [2, 5, 0], "load_nodes": [2]}}
    pads, footprints = pad_nodes(nodes, conditions, 3.)
    assert pads == {"left": [0, 3], "right": [1, 4], "head": [2, 5]}
    assert footprints["head"]["xmax_mm"] == pytest.approx(2.)


def test_bending_pad_release_matches_the_energy_of_a_feasible_displacement():
    nodes = .01 * np.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.], [0., 0., 1.]])
    mesh = elevate_tet_mesh(nodes, np.array([[0, 1, 2, 3]]), "m", "tetrahedron")
    matrix, _ = assemble(mesh.nodes, mesh.elements, np.array(material_for_ratio(3000., 2, .25)["stiffness_pa"]), 2)
    head = [8, 11]
    all_vertical = np.arange(2, 3 * len(mesh.nodes), 3)
    u = np.zeros(matrix.shape[0])
    u[head] = -TRAVEL_M
    reactions = matrix @ u
    conditions = {"nodal": {"prescribed_displacements_m": [[i, -TRAVEL_M] for i in head]}}
    stats = {"prescribed_reactions_n": [[i, reactions[i]] for i in all_vertical]}
    stiffness = float(u @ reactions) / (1000. * TRAVEL_M**2)
    result = compression_only_bound(mesh, conditions, stats, stiffness, 3000., .25)
    direction = np.zeros_like(u)
    supports = np.setdiff1d(all_vertical, head)
    direction[head] = -np.maximum(reactions[head], 0.)
    direction[supports] = -np.minimum(reactions[supports], 0.)
    assert np.any(direction)
    released = u + result["release_step_m"] * direction / np.max(np.abs(direction))
    assert np.all(released[head] <= -TRAVEL_M) and np.all(released[supports] >= 0.)
    assert result["zero_gap_compression_only_upper_n_per_mm"] == pytest.approx(
        float(released @ (matrix @ released)) / (1000. * TRAVEL_M**2),
    )


def test_bending_unilateral_contact_uses_opposite_normals_on_head_and_supports():
    displacements = np.array([-.0002, .0001, -.00005, 0.])
    dofs = np.arange(4)
    signs = np.array([1., -1., 1., -1.])
    limits = np.array([-.0001, 0., -.0001, 0.])
    gaps, forces = contact_state(displacements, [(0, -4.), (1, 3.), (3, -2.)], dofs, signs, limits)
    np.testing.assert_allclose(gaps, [.0001, .0001, -.00005, 0.])
    np.testing.assert_array_equal(forces, [4., 3., 0., -2.])


def test_cylindrical_fixture_gap_is_symmetric_and_resolves_small_offsets():
    radius = .0125
    offsets = np.array([-.003, -1e-10, 0., 1e-10, .003])
    gaps = roller_gap(offsets, radius)
    np.testing.assert_array_equal(gaps, gaps[::-1])
    assert gaps[0] == pytest.approx(radius - np.sqrt(radius**2 - .003**2))
    assert gaps[1] == pytest.approx(1e-20 / (2. * radius), rel=1e-15, abs=0.)
    assert gaps[2] == 0.
    with pytest.raises(ValueError, match="candidate band"):
        roller_gap([radius], radius)


def test_head_tilt_gap_reverses_the_first_contact_edge():
    width = .0178
    positions = np.array([0., width / 2., width])
    forward = head_tilt_gap(positions, .3, (0., width))
    reverse = head_tilt_gap(positions, -.3, (0., width))
    np.testing.assert_allclose(forward, reverse[::-1], rtol=1e-14, atol=0.)
    assert forward[0] == 0. and forward[-1] == pytest.approx(.0000932, rel=.001)
    np.testing.assert_array_equal(head_tilt_gap(positions, 0., (0., width)), 0.)


def test_large_provisional_contact_set_uses_the_direct_solver(monkeypatch, tmp_path):
    class ManyUncachedContacts:
        def accepts(self, fixed):
            return True

        def uncached_columns(self, fixed):
            return 97

    def native(label, binary, backend, mesh, target, conditions, repetitions, *, timeout):
        assert (label, backend, repetitions) == ("trial", "cpu", 1)
        return {"reaction_balance": 0., "relative_free_residual": 0., "seconds": {"native": 2.}}, np.zeros(3)

    monkeypatch.setattr(contact_benchmark, "measure_native", native)
    conditions = {"nodal": {"fixed_dofs": [0], "load_vector": [0.] * 3}}
    _, displacement, seconds = contact_benchmark.solve_step(
        "trial", conditions, tmp_path / "mesh.msh", tmp_path, reuse=False,
        condensed=ManyUncachedContacts(), projection_limit=96,
    )
    np.testing.assert_array_equal(displacement, np.zeros(3))
    assert seconds == 2.


def test_head_restraints_complete_rank_when_support_points_are_collinear(monkeypatch, tmp_path):
    points = .001 * np.array([[0., -1., 1.], [0., 1., 1.], [-1., 0., 0.], [1., 0., 0.]])
    groups = {"head": [0, 1], "left": [2], "right": [3]}
    case = {"nodal": {"fixed_dofs": [6, 7, 10]}}

    def step(label, conditions, mesh, target, **options):
        displacement = np.zeros(12)
        displacement[[2, 5]] = -TRAVEL_M
        stats = {"prescribed_reactions_n": [(2, -2.), (5, -2.), (8, 2.), (11, 2.)], "strain_energy_j": 2. * TRAVEL_M,
                 "reaction_balance": 0., "relative_free_residual": 0., "algorithm": "reference"}
        return stats, displacement, 1.

    monkeypatch.setattr(contact_benchmark, "solve_step", step)
    result = contact_benchmark.solve_contact(case, tmp_path / "mesh.msh", tmp_path, points, groups, {})
    assert result["raw_stiffness_n_per_mm"] == pytest.approx(40.)
    assert result["effective_support_span_mm"] == pytest.approx(2.)


def test_projected_contact_trial_recovers_only_the_accepted_field(monkeypatch, tmp_path):
    points = .001 * np.array([[0., -1., 1.], [0., 1., 1.], [0., 0., 1.], [-1., 0., 0.], [1., 0., 0.]])
    groups = {"head": [0, 1, 2], "left": [3], "right": [4]}
    case = {"nodal": {"fixed_dofs": [9, 10, 13]}}

    class Condensed:
        def accepts(self, fixed):
            return True

        def preview(self, fixed, prescribed, dofs):
            attached = 8 in fixed
            movement = np.array([-TRAVEL_M, -TRAVEL_M, -TRAVEL_M if attached else -2. * TRAVEL_M, 0., 0.])
            return movement, {2: -2., 5: -2., 8: float(attached), 11: 2., 14: 2.}, .01

    def recover(label, conditions, mesh, target, **options):
        assert label == "contact-02"
        assert 8 not in conditions["nodal"]["fixed_dofs"]
        displacement = np.zeros(15)
        displacement[[2, 5, 8]] = [-TRAVEL_M, -TRAVEL_M, -2. * TRAVEL_M]
        stats = {"prescribed_reactions_n": [(2, -2.), (5, -2.), (11, 2.), (14, 2.)], "strain_energy_j": 2. * TRAVEL_M,
                 "reaction_balance": 0., "relative_free_residual": 0., "algorithm": "reference"}
        return stats, displacement, 1.

    monkeypatch.setattr(contact_benchmark, "solve_step", recover)
    state = contact_benchmark.solve_contact(case, tmp_path / "mesh.msh", tmp_path, points, groups, {},
                                            condensed=Condensed(), boundary_trials=True)
    assert [step["algorithm"] for step in state["linear_solves"]] == ["projected contact trial", "reference"]
    assert state["head_force_n"] == 4.


def test_provisional_head_entry_limit_keeps_supports_and_strongest_penetrations():
    scores = np.array([1., 7., 3., 5., -1., 2., 4.])
    active = np.array([True, False, False, False, True, False, False])
    head = np.array([True, True, True, True, False, False, False])
    np.testing.assert_array_equal(next_contact_set(scores, active, head, 2), [True, True, False, True, False, True, True])


def test_tilt_refinement_densifies_segments_intersecting_the_force_window():
    forces = [0., 10., 25., 35., 40., 65., 80., 100.]
    assert refinement_forces(forces, (30., 70.), 5.) == [30., 45., 50., 55., 60., 70., 75.]


def test_stick_tangent_keeps_the_normal_set_and_replaces_only_the_head_travel():
    original = {"fixed_dofs": [0, 1, 2, 5, 8], "load_nodes": [2], "load_vector": [0.] * 9,
                "prescribed_displacements_m": [[2, -.000002], [8, -.000180]]}
    no_slip = tangent_deck(original, {}, [1, 2])["nodal"]
    assert no_slip["fixed_dofs"] == list(range(9))
    assert no_slip["prescribed_displacements_m"] == [[8, -PROBE_TRAVEL_M]]


def test_stick_increment_checks_the_first_normal_change_and_friction_ratio():
    gap = np.array([0., 0., .002])
    pressure = np.array([10., 20., 0.])
    active = np.array([True, True, False])
    closing = np.array([0., 0., -.001])
    pressure_change = np.array([2., -4., 0.])
    shear = np.array([4., 6., 0.])
    valid = load_increment_support(gap, pressure, active, closing, pressure_change, shear, active, 2.)
    assert valid["fixed_normal_set_valid_for_one_newton"]
    assert valid["first_normal_change_n"] == pytest.approx(4.)
    assert valid["nodal_friction_ratio_required_for_one_newton"] == pytest.approx(2. / 11.)
    invalid = load_increment_support(gap, pressure, active, closing, pressure_change, shear, active, .1)
    assert not invalid["fixed_normal_set_valid_for_one_newton"]
    assert invalid["first_normal_change_n"] == pytest.approx(.2)
    assert invalid["nodal_friction_ratio_required_for_one_newton"] is None


def test_support_traction_separates_the_common_ratio_bound_from_a_singular_node():
    reactions = {0: 3., 2: 10., 4: -4., 5: 30.}
    regular = support_traction([0, 1], reactions)
    assert regular["nodal_peak_required_friction_ratio"] == pytest.approx(.3)
    assert regular["sum_tangential_norm_to_normal_force"] == pytest.approx(7. / 40.)
    reactions[2] = 0.
    deficient = support_traction([0, 1], reactions)
    assert deficient["nodal_peak_required_friction_ratio"] is None
    assert deficient["nodes_with_finite_shear_at_nonpositive_pressure"] == 1


def test_recontact_in_one_increment_can_close_without_restoring_the_old_stick(monkeypatch, tmp_path):
    points = .001 * np.array([[0., -1., 1.], [0., 1., 1.], [-1., 0., 0.], [-1., 1., 0.], [1., 0., 0.]])
    groups = {"head": [0, 1], "left": [2, 3], "right": [4]}
    case = {"nodal": {"fixed_dofs": [6, 7, 13]}}

    def step(label, conditions, mesh, target, **options):
        fixed = conditions["nodal"]["fixed_dofs"]
        buried = {"contact-01": -1., "contact-02": 0., "contact-03": 1.}[label]
        if label == "contact-01":
            assert 9 in fixed and 10 in fixed
        else:
            assert 9 not in fixed and 10 not in fixed
        u = np.zeros(15)
        u[[2, 5]] = -TRAVEL_M
        if label == "contact-02":
            u[11] = -1e-6
        reactions = [(2, -2.), (5, -2.), (8, 1.), (11, buried), (14, 3. - buried)]
        return {"prescribed_reactions_n": reactions, "strain_energy_j": 2. * TRAVEL_M,
                "reaction_balance": 0., "relative_free_residual": 0., "algorithm": "reference"}, u, 1.

    monkeypatch.setattr(contact_benchmark, "solve_step", step)
    result = contact_benchmark.solve_contact(case, tmp_path / "mesh.msh", tmp_path, points, groups, {},
                                            support_tangential_motion=np.zeros((5, 2)),
                                            support_stick_mask=np.array([False, False, True, True, True]))
    assert result["retained_stick_nodes"] == 2 and result["released_stick_nodes"] == 1


@pytest.mark.skipif(not NATIVE_BIN.is_file(), reason="requires the native release binary")
def test_native_elastic_csr_matches_the_curved_t10_operator(tmp_path):
    points = .01 * np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    mesh = elevate_tet_mesh(points, np.array([[0, 1, 2, 3]]), "m", "tetrahedron")
    mesh.nodes[4, 1] += .0003
    path = tmp_path / "mesh.msh"
    write_msh22(mesh.nodes, mesh.elements, mesh.order, path)
    material = material_for_ratio(3100., 2, .25)
    expected, _ = assemble(mesh.nodes, mesh.elements, np.asarray(material["stiffness_pa"]), 2)
    with assemble_native_csr(path, material) as native:
        assert native.has_canonical_format
        assert native.indices.dtype == np.dtype("<i4")
        np.testing.assert_allclose(native.toarray(), expected.toarray(), rtol=1e-12, atol=1e-7)


def test_contact_interpolation_force_margin_covers_a_spring_engaging_mid_interval():
    stiffness = 10.
    states = [(np.array([.5]), np.array([0.])), (np.array([0.]), np.array([5.]))]
    bound, = force_interpolation_bounds(states, stiffness, 2.)
    assert bound == pytest.approx(np.sqrt(12.5) / 2.)
    travel = np.linspace(0., 1., 101)
    exact_force = stiffness * np.maximum(0., travel - .5)
    interpolated_force = 5. * travel
    assert np.max(np.abs(interpolated_force - exact_force)) / 2. <= bound


def test_contact_interpolation_stiffness_bounds_cover_a_change_of_slope():
    forces = np.array([0., 10., 30.])
    positions = np.array([0., 1., 2.])
    series = .02
    (low, high), = window_stiffness_bounds(forces, positions, np.array([0., 2.]), [(12., 28.)], series)
    samples = np.linspace(12., 28., 31)
    exact = np.interp(samples, [0., 10., 18., 30.], [0., 1., 1.5, 2.]) + series * samples
    stiffness = 1. / np.polyfit(samples, exact, 1)[0]
    assert low < stiffness < high
    (point_low, point_high), = window_stiffness_bounds(
        forces, positions, np.array([0., 2.]), [(12., 28.)], series,
        local_terms=[(0., 0.), (0., 16.)],
    )
    assert low < point_low < stiffness < point_high < high


@pytest.mark.parametrize("holdout", SHAPES)
def test_joint_fit_shares_modulus_and_excludes_the_holdout_in_both_modes(holdout):
    compliance = {"bending": {"Cubic": .017, "BCC": .002, "ARA": .013},
                  "compression": {"Cubic": .00015, "BCC": .00008, "ARA": .0003}}
    fixture = {"bending": .001, "compression": .00025}
    known_scale = 1.25
    observed = {mode: {name: np.full(6, 1. / (known_scale * value + fixture[mode]))
                       for name, value in shapes.items()} for mode, shapes in compliance.items()}
    base = fit_joint(compliance, observed, 3000., holdout=holdout)
    assert base["material_compliance_scale"] == pytest.approx(known_scale)
    assert base["common_series_compliance_mm_per_n"] == pytest.approx(fixture)
    for mode in observed:
        observed[mode][holdout] /= 2.
    changed = fit_joint(compliance, observed, 3000., holdout=holdout)
    assert changed["effective_modulus_mpa"] == base["effective_modulus_mpa"]
    assert changed["training_relative_compliance_rmse"] == base["training_relative_compliance_rmse"]
    for mode in observed:
        assert changed[f"held_out_{holdout.lower()}"][mode]["relative_error_to_median"] == pytest.approx(1.)


def test_common_compliance_leaves_ara_out_of_the_fit():
    ideal = {"Cubic": 60., "BCC": 650., "ARA": 90.}
    expected_scale, expected_fixture = 1.4, .001
    measured = {name: np.full(6, 1. / (expected_scale / k + expected_fixture))
                for name, k in ideal.items()}
    windows = {key: dict(measured) for key in ("15–30", "30–50", "50–70", "15–30% peak")}
    _, result = run_conditions(windows, ideal, 3100.)
    valid = result["ARA"]["material_and_fixture"]
    assert valid["fit"]["material_compliance_scale"] == pytest.approx(expected_scale)
    assert valid["fit"]["common_series_compliance_mm_per_n"] == pytest.approx(expected_fixture)
    assert valid["holdout_by_band"]["15–30"]["relative_error_to_median"] == pytest.approx(0.)
    for window in windows.values():
        window["ARA"] = window["ARA"] / 2.
    _, altered = run_conditions(windows, ideal, 3100.)
    assert altered["ARA"]["material_and_fixture"]["fit"] == valid["fit"]
    assert altered["ARA"]["material_and_fixture"]["holdout_by_band"]["15–30"]["relative_error_to_median"] == pytest.approx(1.)

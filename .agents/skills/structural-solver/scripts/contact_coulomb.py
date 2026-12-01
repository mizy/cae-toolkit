"""Condense normal contact and solve the support Coulomb disks on one elastic factor."""
from __future__ import annotations

from time import perf_counter

import numpy as np
from scipy.optimize import minimize


YAW_LENGTH_M = .032
FRICTION_FORCE_TOLERANCE_N = 2e-4


def lateral_rigid_basis(coordinates):
    """Two translations and a scaled, infinitesimal yaw about the vertical axis."""
    basis = np.zeros((len(coordinates), 2, 3))
    basis[:, 0, 0] = 1.
    basis[:, 1, 1] = 1.
    basis[:, 0, 2] = -coordinates[:, 1] / YAW_LENGTH_M
    basis[:, 1, 2] = coordinates[:, 0] / YAW_LENGTH_M
    return basis


def solve_friction_disks(compliance, drift, basis, radii, initial=None, *, resultant=None):
    """Return tangential forces and free rigid motion for a fixed normal pressure."""
    resultant = np.zeros(3) if resultant is None else np.asarray(resultant, dtype=float)
    if resultant.shape != (3,) or not np.isfinite(resultant).all():
        raise ValueError("the required tangential resultant needs three finite components")
    positive = radii > 1e-10
    result = np.zeros_like(drift)
    if not np.any(positive):
        if np.max(np.abs(resultant)) > 1e-6:
            raise RuntimeError("unloaded support friction cannot supply a resultant")
        return result, np.zeros(3), 0.
    chosen = np.repeat(positive, 2)
    limit = radii[positive]
    multiplier = np.repeat(limit, 2)
    rigid = basis[positive].reshape(-1, 3)
    equality = rigid.T * multiplier
    if np.linalg.matrix_rank(equality) != 3:
        raise RuntimeError("support friction cannot balance the three in-plane rigid modes")
    elastic = compliance[np.ix_(chosen, chosen)]
    local = drift[chosen]
    objective_matrix = elastic * multiplier[:, None] * multiplier[None, :] * 1e6
    objective_vector = local * multiplier * 1e6
    pairs = np.arange(2 * len(limit)).reshape(-1, 2)

    def ellipse_jac(z):
        jac = np.zeros((len(limit), len(z)))
        jac[np.arange(len(limit))[:, None], pairs] = -2. * z.reshape(-1, 2)
        return jac

    guess = np.zeros_like(multiplier) if initial is None else initial[chosen] / multiplier
    guess = guess.reshape(-1, 2)
    guess = guess / np.maximum(np.linalg.norm(guess, axis=1), 1.)[:, None]
    opt = minimize(lambda z: .5 * z @ objective_matrix @ z + objective_vector @ z, guess.ravel(),
                   jac=lambda z: objective_matrix @ z + objective_vector, method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda z: equality @ z - resultant, "jac": lambda z: equality},
                                {"type": "ineq", "fun": lambda z: 1. - np.sum(z.reshape(-1, 2)**2, axis=1),
                                 "jac": ellipse_jac}], options={"ftol": 1e-12, "maxiter": 600})
    traction = opt.x * multiplier
    elastic_slip = local + elastic @ traction
    # Recover rigid motion from sticking and from the transverse component at sliding nodes.
    unit = traction.reshape(-1, 2) / limit[:, None]
    sliding = np.linalg.norm(unit, axis=1) >= 1. - 1e-5
    projector = np.broadcast_to(np.eye(2), (len(limit), 2, 2)).copy()
    projector[sliding] -= unit[sliding, :, None] * unit[sliding, None, :]
    coefficients = (projector @ basis[positive]).reshape(-1, 3)
    values = -(projector @ elastic_slip.reshape(-1, 2, 1)).ravel()

    def recover_motion(matrix, target):
        motion, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        slip = elastic_slip + rigid @ motion
        projected = (traction - 1e6 * slip).reshape(-1, 2)
        projected *= np.minimum(1., limit / np.maximum(np.linalg.norm(projected, axis=1), 1e-30))[:, None]
        residual = float(np.max(np.abs(projected.ravel() - traction), initial=0.))
        return motion, rank, residual

    rigid_motion, rank, discrepancy = recover_motion(coefficients, values)
    if rank != 3 or not discrepancy <= FRICTION_FORCE_TOLERANCE_N:
        # A nearly unloaded disk can look stuck even when its entire traction is below tolerance.
        weights = multiplier / limit.max()
        rigid_motion, rank, discrepancy = recover_motion(coefficients * weights[:, None], values * weights)
    if rank != 3:
        raise RuntimeError("could not recover the in-plane motion from the support states")
    if (not np.isfinite(discrepancy) or discrepancy > FRICTION_FORCE_TOLERANCE_N
            or np.max(np.abs(rigid.T @ traction - resultant)) > 1e-6
            or np.max(np.linalg.norm(traction.reshape(-1, 2), axis=1) - limit) > 1e-7):
        raise RuntimeError(f"Coulomb disk check failed ({opt.message}, projected residual {discrepancy:.3g} N)")
    result[chosen] = traction
    return result, rigid_motion, discrepancy


class FixedNormalFriction:
    """Exact elastic influence of support forces for one provisional normal set."""

    def __init__(self, solver, fixed, prescribed, observed, tangential):
        self.solver = solver
        self.base = solver.projected_state(fixed, prescribed, observed)
        self.observed = observed
        self.tangential = tangential
        free_normal_dofs = np.setdiff1d(fixed, solver.pinned, assume_unique=True)
        normal_indices = np.array([solver.lookup[dof] for dof in free_normal_dofs], dtype=int)
        self.normal_indices = normal_indices
        self.held = np.isin(solver.pinned, fixed)
        removed = np.flatnonzero(~self.held)
        self.free_load = np.array([dof in solver.lookup for dof in tangential])
        tangent_indices = np.array([solver.lookup[dof] for dof in tangential[self.free_load]], dtype=int)
        self.tangent_indices = tangent_indices
        solver._project(tangent_indices, observe_pins=True)
        size = len(tangential)
        fixture = len(solver.pinned)
        normal_tangent = np.zeros((len(normal_indices), size))
        pinned_tangent = np.zeros((fixture, size))
        if len(tangent_indices):
            normal_tangent[:, self.free_load] = np.column_stack([solver.projections[i][normal_indices] for i in tangent_indices])
            pinned_tangent[:, self.free_load] = np.column_stack([solver.pin_reactions[i] for i in tangent_indices])
        fixed_tangent = np.flatnonzero(~self.free_load)
        pinned_tangent[[solver.pinned_lookup[dof] for dof in tangential[fixed_tangent]], fixed_tangent] = -1.
        update = solver._constraint_update(normal_indices, removed, -normal_tangent, -pinned_tangent[removed])
        self.pinned_motion_delta = np.zeros((fixture, size))
        self.pinned_motion_delta[removed] = update[:len(removed)]
        self.normal_reaction_delta = update[len(removed):]
        self.normal_dofs = free_normal_dofs
        self.pinned_reaction_delta = pinned_tangent.copy()
        if len(removed):
            self.pinned_reaction_delta += np.column_stack([solver.releases[i][1] for i in removed]) @ update[:len(removed)]
        if len(normal_indices):
            self.pinned_reaction_delta += np.column_stack([solver.pin_reactions[i] for i in normal_indices]) @ self.normal_reaction_delta

        self.tangential_motion = np.zeros(size)
        self.compliance = np.zeros((size, size))
        moving_pins = np.flatnonzero(self.base.pinned_motion)
        if len(tangent_indices):
            self.tangential_motion[self.free_load] = (normal_tangent[:, self.free_load].T @ self.base.added_reactions
                - solver._pinned_response(tangent_indices, moving_pins) @ self.base.pinned_motion[moving_pins])
            effect = np.column_stack([solver.projections[i][tangent_indices] for i in tangent_indices])
            effect += normal_tangent[:, self.free_load].T @ self.normal_reaction_delta[:, self.free_load]
            effect -= solver._pinned_response(tangent_indices, removed) @ update[:len(removed), self.free_load]
            if not np.allclose(effect, effect.T, rtol=1e-7, atol=1e-14):
                raise RuntimeError("the normal-constrained tangential compliance lost reciprocity")
            self.compliance[np.ix_(self.free_load, self.free_load)] = (effect + effect.T) * .5

        self.direct_normal = np.zeros((len(solver.candidates), size))
        if len(tangent_indices):
            self.direct_normal[:, self.free_load] = np.column_stack([solver.projections[i][:len(solver.candidates)] for i in tangent_indices])
        self.primary_normal = np.empty((len(solver.candidates), len(normal_indices)))
        for column, index in enumerate(normal_indices):
            self.primary_normal[:, column] = solver.projections[index][:len(solver.candidates)]
        self.primary_release = np.column_stack([solver.releases[i][0] for i in removed]) if len(removed) else np.empty((len(solver.candidates), 0))
        self.removed = removed
        self.observed_index = np.asarray([solver.lookup.get(i, -1) for i in observed], dtype=int)
        off = self.observed_index < 0
        self.observed_pin = np.asarray([solver.pinned_lookup[i] for i in observed[off]], dtype=int)

    def normal_response(self, traction):
        solver = self.solver
        pin = self.pinned_motion_delta @ traction
        reaction = self.normal_reaction_delta @ traction
        primary = self.direct_normal @ traction + self.primary_normal @ reaction - self.primary_release @ pin[self.removed]
        free = self.observed_index >= 0
        displacement = self.base.displacement.copy()
        displacement[free] += primary[self.observed_index[free]]
        displacement[~free] += pin[self.observed_pin]
        forces = self.base.reactions.copy()
        for dof, increment in zip(self.normal_dofs, reaction, strict=True):
            forces[dof] += increment
        for dof, increment in zip(solver.pinned[self.held], (self.pinned_reaction_delta @ traction)[self.held], strict=True):
            forces[dof] += increment
        return displacement, forces

    def tangential_response(self, traction, observed):
        """Evaluate the gauged field at support DOFs, including possible new contacts."""
        solver = self.solver
        free = np.isin(observed, solver.pinned, invert=True)
        indices = np.asarray([solver.lookup[dof] for dof in observed[free]], dtype=int)
        solver._project(indices, observe_pins=True)
        pinned, normal = self._recovery_constraints(traction)
        result = np.empty(len(observed))
        for output, index in zip(np.flatnonzero(free), indices, strict=True):
            projection = solver.projections[index]
            result[output] = (projection[self.normal_indices] @ normal
                              + projection[self.tangent_indices] @ traction[self.free_load]
                              - solver.pin_reactions[index] @ pinned)
        result[~free] = pinned[[solver.pinned_lookup[dof] for dof in observed[~free]]]
        return result

    def _recovery_constraints(self, traction):
        return (self.base.pinned_motion + self.pinned_motion_delta @ traction,
                self.base.added_reactions + self.normal_reaction_delta @ traction)

    def _recovery_rhs(self, traction, rhs):
        solver = self.solver
        pinned, normal = self._recovery_constraints(traction)
        if np.any(pinned):
            solver._pin_blocks()
            rhs[:] = -(solver.pinned_columns @ pinned)
        else:
            rhs.fill(0.)
        rhs[solver.free_positions[self.tangent_indices]] += traction[self.free_load]
        rhs[self.base.added_positions] += normal
        return pinned

    def _recovered_field(self, traction, pinned, answer, start):
        solver = self.solver
        loads = np.zeros(solver.stiffness.shape[0])
        loads[self.tangential] = traction
        prescribed = np.zeros_like(loads)
        for i, value in self.base.prescribed.items():
            prescribed[i] = value
        field = np.zeros_like(loads)
        field[solver.pinned] = pinned
        field[solver.free] = answer
        stats = solver._verified_field(self.base.fixed, loads, prescribed, field, start, 0.)
        return stats, field, loads


def recover_friction_fields(states):
    """Use the same elastic factor for a batch and verify each recovered field."""
    start = perf_counter()
    solver = states[0][0].solver
    rhs = np.empty((len(solver.free), len(states)), order="F")
    pinned = [contact._recovery_rhs(traction, rhs[:, i]) for i, (contact, traction) in enumerate(states)]
    ready = perf_counter()
    answers = solver.solve_response(rhs)
    rhs_seconds = (ready - start) / len(states)
    solve_seconds = (perf_counter() - ready) / len(states)
    for (contact, traction), restrained, answer in zip(states, pinned, answers.T, strict=True):
        stats, field, loads = contact._recovered_field(traction, restrained, answer, perf_counter())
        stats["rhs_preparation_seconds"] = rhs_seconds
        stats["factor_backsolve_seconds"] = solve_seconds
        stats["field_verification_seconds"] = stats["time_total_s"]
        stats["time_total_s"] += rhs_seconds + solve_seconds
        yield stats, field, loads

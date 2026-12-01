"""Reuse an elastic factor across changing prescribed contact nodes."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.linalg import solve

from contact_projection_cache import ContactProjectionCache
from native_solver import factor_accelerate


@dataclass(frozen=True)
class ProjectedContactState:
    fixed: np.ndarray
    prescribed: dict
    displacement: np.ndarray
    reactions: dict
    seconds: float
    pinned_motion: np.ndarray
    added_positions: np.ndarray
    added_reactions: np.ndarray


class ContactConstraintSolver:
    """Enforce additional restraints by solving their small compliance system."""

    def __init__(self, stiffness, pinned, free, candidates, factor, *, projection_cache=None, extra_dofs=()):
        self.stiffness = stiffness
        self.pinned = pinned
        self.free = free
        self.candidates = candidates
        available = np.r_[candidates, np.asarray(extra_dofs, dtype=candidates.dtype)]
        self.constraint_dofs = np.union1d(pinned, available)
        self.constraint_columns = None
        self.lookup = {int(dof): i for i, dof in enumerate(available)}
        self.pinned_lookup = {int(dof): i for i, dof in enumerate(pinned)}
        self.lateral = {int(dof) for dof in pinned if dof % 3 != 2}
        self.free_positions = np.searchsorted(free, available)
        self.factor = factor
        self.response_batch_width = 8
        self.solve_response = getattr(factor, "solve_in_place", factor)
        self.disk_cache = projection_cache
        self.extra_disk_cache = None
        if projection_cache is not None and len(available) > len(candidates):
            self.extra_disk_cache = projection_cache.extra_columns(available[len(candidates):])
        self.computed_columns = 0
        self.loaded_columns = 0
        self.projections = {}
        self.pin_reactions = {}
        self.releases = {}
        self.pinned_rows = None
        self.pinned_columns = None
        self.pinned_block = None

    def accepts(self, fixed):
        return self.lateral.issubset(fixed) and all(dof in self.lookup or dof in self.pinned_lookup for dof in fixed)

    def uncached_columns(self, fixed):
        held = set(fixed)
        added = sum(self.lookup[dof] not in self.projections and not self._disk_contains("contact", self.lookup[dof])
                    for dof in held if dof in self.lookup)
        released = sum(index not in self.releases and not self._disk_contains("release", index)
                       for dof, index in self.pinned_lookup.items() if dof not in held)
        return added + released

    def _disk_contains(self, kind, index):
        cache = self._contact_cache(index) if kind == "contact" else self.disk_cache
        return cache is not None and cache.contains(kind, index)

    def _contact_cache(self, index):
        return self.disk_cache if index < len(self.candidates) else self.extra_disk_cache

    def _project(self, requested, *, observe_pins=False):
        count = len(self.candidates)
        observe_pins = observe_pins or self.disk_cache is not None or any(index >= count for index in requested)
        missing = [i for i in requested if i not in self.projections or (observe_pins and i not in self.pin_reactions)]
        if self.disk_cache is not None:
            for index in missing:
                values = self._contact_cache(index).read("contact", index)
                if values is not None:
                    self.projections[index], self.pin_reactions[index] = np.split(values, [len(values) - len(self.pinned)])
                    self.loaded_columns += 1
            missing = [i for i in missing if i not in self.pin_reactions]
        if missing and observe_pins:
            self._pin_blocks()
        for start in range(0, len(missing), self.response_batch_width):
            batch = missing[start:start + self.response_batch_width]
            rhs = np.zeros((len(self.free), len(batch)), order="F")
            rhs[self.free_positions[batch], np.arange(len(batch))] = 1.
            answer = self.solve_response(rhs)
            self.computed_columns += len(batch)
            reduced = answer[self.free_positions]
            for index, values in zip(batch, reduced.T, strict=True):
                self.projections[index] = values[:count].copy() if index < count else values.copy()
            if observe_pins:
                for index, values in zip(batch, (self.pinned_rows @ answer).T, strict=True):
                    self.pin_reactions[index] = values.copy()
                    if self.disk_cache is not None:
                        self._contact_cache(index).write("contact", index, np.r_[self.projections[index], values])

    def _pin_blocks(self):
        if self.pinned_rows is None:
            self.pinned_rows = self.stiffness[self.pinned][:, self.free].tocsr()
            self.pinned_columns = self.stiffness[:, self.pinned][self.free].tocsc()
            self.pinned_block = self.stiffness[self.pinned][:, self.pinned].toarray()

    def _project_releases(self, requested):
        missing = [i for i in requested if i not in self.releases]
        if self.disk_cache is not None:
            for index in missing:
                values = self.disk_cache.read("release", index)
                if values is not None:
                    self.releases[index] = tuple(np.split(values, [len(self.candidates)]))
                    self.loaded_columns += 1
            missing = [i for i in missing if i not in self.releases]
        if missing:
            self._pin_blocks()
        for start in range(0, len(missing), self.response_batch_width):
            batch = missing[start:start + self.response_batch_width]
            answer = self.solve_response(self.pinned_columns[:, batch].toarray(order="F"))
            self.computed_columns += len(batch)
            schur = self.pinned_block[:, batch] - self.pinned_rows @ answer
            projected = answer[self.free_positions[:len(self.candidates)]]
            for index, values, column in zip(batch, projected.T, schur.T, strict=True):
                self.releases[index] = (values.copy(), column.copy())
                if self.disk_cache is not None:
                    self.disk_cache.write("release", index, np.r_[values, column])

    def _contact_matrix(self, requested):
        count = len(self.candidates)
        primary = np.flatnonzero(requested < count)
        extra = np.flatnonzero(requested >= count)
        matrix = np.empty((len(requested), len(requested)))
        if len(primary):
            indices = requested[primary]
            matrix[np.ix_(primary, primary)] = np.column_stack([self.projections[i][indices] for i in indices])
        if len(extra):
            matrix[:, extra] = np.column_stack([self.projections[requested[i]][requested] for i in extra])
            matrix[np.ix_(extra, primary)] = matrix[np.ix_(primary, extra)].T
        return matrix

    def _pinned_response(self, requested, pinned_columns):
        """Get free observations of A^-1 K_fp using reciprocity for extra DOFs."""
        part = np.empty((len(requested), len(pinned_columns)))
        primary = requested < len(self.candidates)
        if len(pinned_columns) and np.any(primary):
            part[primary] = np.column_stack([self.releases[i][0][requested[primary]] for i in pinned_columns])
        if len(pinned_columns) and np.any(~primary):
            part[~primary] = np.stack([self.pin_reactions[i][pinned_columns] for i in requested[~primary]])
        return part

    def _constraint_update(self, requested, removed, target, at_pin):
        compliance = self._contact_matrix(requested)
        if not np.allclose(compliance, compliance.T, rtol=1e-8, atol=1e-14):
            raise RuntimeError("contact projections failed reciprocity")
        compliance = (compliance + compliance.T) / 2.
        if not len(removed):
            return solve(compliance, target, assume_a="pos") if len(requested) else np.empty_like(target)
        schur = np.column_stack([self.releases[index][1][removed] for index in removed])
        coupling = self._pinned_response(requested, removed)
        # Unknown released motions and added reactions solve a small symmetric saddle system.
        system = np.block([[(schur + schur.T) / 2., coupling.T], [coupling, -compliance]])
        scale = np.sqrt(np.abs(system.diagonal()))
        if np.any(scale == 0.):
            raise RuntimeError("the contact release system has an unrestrained diagonal")
        rhs_scale = scale if target.ndim == 1 else scale[:, None]
        return solve(system / scale[:, None] / scale[None, :], np.r_[at_pin, -target] / rhs_scale, assume_a="sym") / rhs_scale

    def preview(self, fixed_dofs, prescribed_displacements, observed_dofs):
        """Evaluate contact constraints with zero external nodal load and no full field recovery."""
        state = self.projected_state(fixed_dofs, prescribed_displacements, observed_dofs)
        return state.displacement, state.reactions, state.seconds

    def projected_state(self, fixed_dofs, prescribed_displacements, observed_dofs):
        """Retain the values needed to recover an accepted zero-load contact trial."""
        start = perf_counter()
        fixed = np.unique(fixed_dofs)
        if not self.accepts(fixed):
            raise ValueError("the active set must retain the lateral restraints and use known contact nodes")
        moving = dict(prescribed_displacements)
        if not set(moving).issubset(fixed) or not np.isfinite(list(moving.values())).all():
            raise ValueError("prescribed travel needs finite values at fixed DOFs")
        added = np.setdiff1d(fixed, self.pinned, assume_unique=True)
        released = np.setdiff1d(self.pinned, fixed, assume_unique=True)
        requested = np.asarray([self.lookup[dof] for dof in added], dtype=np.int64)
        removed = np.asarray([self.pinned_lookup[dof] for dof in released], dtype=np.int64)
        pinned_motion = np.array([moving.get(dof, 0.) for dof in self.pinned], dtype=float)
        moving_pins = np.flatnonzero(pinned_motion)
        self._project(requested, observe_pins=True)
        self._project_releases(np.union1d(removed, moving_pins))
        candidate_u = np.zeros(len(self.candidates))
        pinned_r = np.zeros(len(self.pinned))
        for index in moving_pins:
            projected, schur = self.releases[index]
            candidate_u -= projected * pinned_motion[index]
            pinned_r += schur * pinned_motion[index]
        target = np.array([moving.get(dof, 0.) for dof in added])
        target += self._pinned_response(requested, moving_pins) @ pinned_motion[moving_pins]
        update = self._constraint_update(requested, removed, target, -pinned_r[removed])
        for index, motion in zip(removed, update[:len(removed)], strict=True):
            projected, schur = self.releases[index]
            pinned_motion[index] = motion
            candidate_u -= projected * motion
            pinned_r += schur * motion
        load = update[len(removed):]
        for index, force in zip(requested, load, strict=True):
            candidate_u += self.projections[index][:len(self.candidates)] * force
            pinned_r += self.pin_reactions[index] * force
        pin_held = np.isin(self.pinned, fixed)
        reactions = dict(zip(self.pinned[pin_held].tolist(), pinned_r[pin_held].tolist(), strict=True))
        reactions.update(zip(added.tolist(), load.tolist(), strict=True))
        observed = [self.lookup.get(dof, -1) for dof in observed_dofs]
        if any(index >= len(candidate_u) for index in observed):
            raise ValueError("preview observations must be reference or primary candidate DOFs")
        displacement = np.array([candidate_u[index] if index >= 0 else pinned_motion[self.pinned_lookup[dof]]
                                 for dof, index in zip(observed_dofs, observed, strict=True)])
        constrained = np.array([moving.get(dof, 0.) for dof in added])
        primary = requested < len(candidate_u)
        if (not np.isfinite(displacement).all() or np.max(np.abs(pinned_r[removed]), initial=0.) > 1e-7
                or not np.allclose(candidate_u[requested[primary]], constrained[primary], rtol=0., atol=1e-10)):
            raise RuntimeError("the projected contact state failed its constraint checks")
        if np.any(~primary):
            active_pins = np.flatnonzero(pinned_motion)
            recovered = self._contact_matrix(requested)[~primary] @ load
            recovered -= self._pinned_response(requested[~primary], active_pins) @ pinned_motion[active_pins]
            if not np.allclose(recovered, constrained[~primary], rtol=0., atol=1e-10):
                raise RuntimeError("the projected tangential displacement did not satisfy its restraint")
        return ProjectedContactState(fixed, moving, displacement, reactions, perf_counter() - start,
                                     pinned_motion, self.free_positions[requested], load)

    def recover_projected(self, state):
        """Recover the field of an already solved projected state with one backsolve."""
        start = perf_counter()
        loads = np.zeros(self.stiffness.shape[0])
        motion = np.zeros_like(loads)
        for dof, value in state.prescribed.items():
            motion[dof] = value
        field = np.zeros_like(loads)
        field[self.pinned] = state.pinned_motion
        if np.any(state.pinned_motion):
            self._pin_blocks()
            rhs = -(self.pinned_columns @ state.pinned_motion)
        else:
            rhs = np.zeros(len(self.free))
        rhs[state.added_positions] += state.added_reactions
        field[self.free] = self.solve_response(rhs)
        stats = self._verified_field(state.fixed, loads, motion, field, start, 0.)
        stats["recovered_from_projected_state"] = True
        return stats, field

    def solve(self, nodal):
        """Solve an unchanged material with exact restraints and recover nodal reactions."""
        start = perf_counter()
        fixed = np.unique(nodal["fixed_dofs"])
        if not self.accepts(fixed):
            raise ValueError("the active set must retain the lateral restraints and use known contact nodes")
        loads = np.asarray(nodal["load_vector"], dtype=float)
        if loads.shape != (self.stiffness.shape[0],) or not np.isfinite(loads).all():
            raise ValueError("the load vector must match the elastic stiffness")
        motion = np.zeros(len(loads))
        fixed_set = set(fixed)
        prescribed = set()
        for dof, displacement in nodal["prescribed_displacements_m"]:
            if dof not in fixed_set or dof in prescribed or not np.isfinite(displacement):
                raise ValueError("prescribed travel needs a finite value and a distinct fixed DOF")
            prescribed.add(dof)
            motion[dof] = displacement
        base = np.zeros_like(motion)
        base[self.pinned] = motion[self.pinned]
        rhs = (loads - self.stiffness @ base)[self.free] if np.any(base) else loads[self.free].copy()
        added = np.setdiff1d(fixed, self.pinned, assume_unique=True)
        released = np.setdiff1d(self.pinned, fixed, assume_unique=True)
        requested = np.asarray([self.lookup[dof] for dof in added], dtype=np.int64)
        removed = np.asarray([self.pinned_lookup[dof] for dof in released], dtype=np.int64)
        projected_start = perf_counter()
        self._project(requested)
        self._project_releases(removed)
        projected_seconds = perf_counter() - projected_start
        positions = self.free_positions[requested]
        target = motion[added].copy()
        baseline = self.factor(rhs) if (len(added) or len(released)) and np.any(rhs) else None
        if baseline is not None:
            target -= baseline[positions]
        at_pin = np.empty(0)
        if len(released):
            self._pin_blocks()
            at_pin = loads[released] - self.pinned_block[removed] @ base[self.pinned]
            if baseline is not None:
                at_pin -= self.pinned_rows[removed] @ baseline
        update = self._constraint_update(requested, removed, target, at_pin)
        if len(released):
            base[released] = update[:len(released)]
            rhs -= self.pinned_columns[:, removed] @ base[released]
        rhs[positions] += update[len(released):]
        base[self.free] = self.factor(rhs)
        return self._verified_field(fixed, loads, motion, base, start, projected_seconds), base

    def _verified_field(self, fixed, loads, motion, field, start, projected_seconds):
        constrained = np.zeros(len(loads), dtype=bool)
        constrained[fixed] = True
        internal = self.stiffness @ field
        reaction = internal - loads
        driving = (loads - self._prescribed_force(motion))[~constrained]
        residual = float(np.linalg.norm(reaction[~constrained]) / max(np.linalg.norm(driving), 1e-30))
        force_error = loads.reshape(-1, 3).sum(axis=0) + np.bincount(fixed % 3, weights=reaction[fixed], minlength=3)
        balance_scale = max(np.linalg.norm(loads.reshape(-1, 3).sum(axis=0)), np.abs(reaction[fixed]).sum(), 1e-30)
        if (not np.isfinite(field).all() or not np.allclose(field[fixed], motion[fixed], rtol=0., atol=1e-10)
                or not np.isfinite(residual) or residual > 1e-8):
            raise RuntimeError("the condensed contact solve failed displacement or equilibrium checks")
        return {"algorithm": "Accelerate with contact constraint condensation",
                 "reaction_balance": float(np.linalg.norm(force_error) / balance_scale),
                 "relative_free_residual": residual, "strain_energy_j": .5 * float(field @ internal),
                 "prescribed_reactions_n": list(zip(fixed.tolist(), reaction[fixed].tolist(), strict=True)),
                 "time_total_s": perf_counter() - start, "time_projection_s": projected_seconds,
                 "cached_contact_columns": len(self.projections), "cached_release_columns": len(self.releases)}

    def _prescribed_force(self, motion):
        # Prescribed motion is zero outside the pins and contact candidates.
        if self.constraint_columns is None:
            self.constraint_columns = self.stiffness[:, self.constraint_dofs]
        return self.constraint_columns @ motion[self.constraint_dofs]


@contextmanager
def prepare_contact_constraints(stiffness, pinned_dofs, contact_dofs, library, *, response_batch_width=8,
                                projection_cache=None, extra_dofs=None):
    if not isinstance(response_batch_width, int) or response_batch_width <= 0:
        raise ValueError("the response batch width must be a positive integer")
    pinned = np.unique(pinned_dofs)
    count = stiffness.shape[0]
    extra_dofs = np.empty(0, dtype=np.int64) if extra_dofs is None else np.asarray(extra_dofs)
    for dofs in (pinned, np.asarray(contact_dofs), extra_dofs):
        if (dofs.ndim != 1 or not np.issubdtype(dofs.dtype, np.integer)
                or np.any(dofs < 0) or np.any(dofs >= count)):
            raise ValueError("elastic restraints require valid DOF indices")
    if stiffness.shape != (count, count) or not 0 < len(pinned) < count:
        raise ValueError("the contact factor requires square stiffness with pinned and free DOFs")
    free = np.setdiff1d(np.arange(count), pinned, assume_unique=True)
    candidates = np.setdiff1d(contact_dofs, pinned)
    additional = np.setdiff1d(extra_dofs, np.r_[pinned, candidates])
    disk_cache = None if projection_cache is None else ContactProjectionCache(projection_cache, stiffness, pinned, candidates)
    with factor_accelerate(stiffness[free][:, free].tocsr(), library) as factor:
        solver = ContactConstraintSolver(stiffness, pinned, free, candidates, factor,
                                         projection_cache=disk_cache, extra_dofs=additional)
        solver.response_batch_width = response_batch_width
        yield solver

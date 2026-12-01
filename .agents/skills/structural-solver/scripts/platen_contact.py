"""Frictionless rigid platen contact on selected nodal degrees of freedom."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve, solve_triangular
from scipy.optimize import nnls

from export_web_case import _solve_load_vectors, _symmetric_with_positive_diagonal


@dataclass(frozen=True)
class PlatenContact:
    free: np.ndarray
    response: np.ndarray
    compliance: np.ndarray
    lower: np.ndarray
    solver: str

    def solve(self, travel, gap, previous_reaction=None):
        """Return compressive nodal forces and remaining gaps, in N and m."""
        gap = np.asarray(gap, dtype=float)
        if (gap.shape != (len(self.compliance),) or not np.isfinite(gap).all() or np.any(gap < 0)
                or not np.isfinite(travel) or travel < 0):
            raise ValueError("platen travel and initial gaps must be finite nonnegative lengths")
        if previous_reaction is not None:
            previous_reaction = np.asarray(previous_reaction, dtype=float)
            if (previous_reaction.shape != gap.shape or not np.isfinite(previous_reaction).all()
                    or np.any(previous_reaction < 0)):
                raise ValueError("a previous contact reaction must match the platen nodes")
        approach = travel - gap
        if not np.any(approach > 0):
            return np.zeros(len(gap)), -approach
        tolerance = max(1e-11, 1e-8 * max(travel, float(np.max(gap))))
        # Try a fully seated platen first. For partial contact, factor the
        # quadratic objective into a nonnegative least-squares problem.
        reaction = cho_solve((self.lower, True), approach)
        force_tolerance = 1e-11 * float(np.max(np.abs(reaction)))
        if np.min(reaction) < -force_tolerance:
            initial = previous_reaction if previous_reaction is not None and np.any(previous_reaction > 0) else reaction
            reaction = self._active_reaction(approach, initial > force_tolerance, force_tolerance, tolerance)
            if reaction is None:
                target = solve_triangular(self.lower, approach, lower=True)
                reaction, _ = nnls(self.lower.T, target, maxiter=8 * len(gap))
        else:
            reaction = np.maximum(reaction, 0)
        separation = self.compliance @ reaction - approach
        loaded = reaction > 1e-10 * np.max(reaction)
        if (not np.isfinite(separation).all() or np.min(separation) < -tolerance
                or np.any(np.abs(separation[loaded]) > tolerance)):
            raise RuntimeError("platen contact failed the gap and force complementarity check")
        return reaction, separation

    def _active_reaction(self, approach, active, force_tolerance, gap_tolerance):
        """Try a bounded sequence of contact-set updates before the NNLS fallback."""
        reaction = np.zeros(len(approach))
        for _ in range(12):
            indices = np.flatnonzero(active)
            reaction.fill(0.)
            if len(indices):
                submatrix = self.compliance[np.ix_(indices, indices)]
                reaction[indices] = solve(submatrix, approach[indices], assume_a="pos", check_finite=False)
            tensile = reaction < -force_tolerance
            if np.any(tensile):
                active[tensile] = False
                continue
            reaction = np.maximum(reaction, 0)
            entering = ~active & (self.compliance @ reaction < approach - gap_tolerance)
            if not np.any(entering):
                return reaction
            active[entering] = True
        return None

    def displacement(self, reaction):
        """Recover the specimen displacement in its original DOF order."""
        displacement = np.zeros(len(self.free))
        displacement[self.free] = -(reaction @ self.response)
        return displacement


def prepare_platen(stiffness, fixed_dofs, contact_dofs):
    """@entry Condense a linear solid into its selected normal contact DOFs."""
    count = stiffness.shape[0]
    fixed = np.unique(fixed_dofs)
    contacts = np.asarray(contact_dofs)
    if (stiffness.shape != (count, count) or contacts.ndim != 1 or not len(contacts)
            or not np.issubdtype(contacts.dtype, np.integer) or not np.issubdtype(fixed.dtype, np.integer)
            or np.any(contacts < 0) or np.any(contacts >= count) or len(np.unique(contacts)) != len(contacts)
            or fixed.size == 0 or np.any(fixed < 0) or np.any(fixed >= count)
            or np.intersect1d(fixed, contacts).size):
        raise ValueError("platen contact requires distinct free contact DOFs and valid fixed DOFs")
    free = np.ones(count, dtype=bool)
    free[fixed] = False
    reduced = stiffness[free][:, free].tocsr()
    reduced.sort_indices()
    if not _symmetric_with_positive_diagonal(reduced):
        raise ValueError("platen contact requires symmetric elastic stiffness with a positive diagonal")
    positions = np.searchsorted(np.flatnonzero(free), contacts)
    forces = np.zeros((len(contacts), reduced.shape[0]))
    forces[np.arange(len(contacts)), positions] = 1
    response, _, solver = _solve_load_vectors(reduced, forces)
    compliance = response[:, positions].T
    if not np.allclose(compliance, compliance.T, rtol=1e-8, atol=1e-14):
        raise RuntimeError("the condensed platen compliance is not symmetric")
    compliance = (compliance + compliance.T) / 2
    lower = cholesky(compliance, lower=True)
    return PlatenContact(free, response, compliance, lower, solver)

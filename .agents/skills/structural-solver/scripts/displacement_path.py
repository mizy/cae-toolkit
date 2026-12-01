"""Prepare and report a proportional displacement-controlled nonlinear solid path."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from assembly import material_elasticity
from boundary import face_nodes, prescribed_displacement_cases
from nonlinear_solid import PathConvergenceError, TotalLagrangianSolid, solve_displacement_path


def solve_face_displacement_path(mesh, material, fixes, path, *, cad_faces=None,
                                 accelerate_library: Path | None = None):
    """@entry Solve prescribed face motion and report the achieved equilibrium history."""
    if not isinstance(path, dict) or path.keys() != {"displacements", "scales"}:
        raise ValueError("displacement_path requires displacements and scales")
    scales = path["scales"]
    if not isinstance(scales, list) or not scales or any(type(scale) not in (int, float) for scale in scales):
        raise ValueError("displacement_path scales must be a nonempty list of numbers")
    fixes = [fixes] if isinstance(fixes, str) else fixes
    if not isinstance(fixes, list) or not fixes or any(not isinstance(face, str) for face in fixes):
        raise ValueError("displacement_path requires at least one fixed face")

    start = perf_counter()
    fixed_nodes = np.unique(np.concatenate([face_nodes(mesh.nodes, face, cad_faces) for face in fixes]))
    supports = (3 * fixed_nodes[:, None] + np.arange(3)).ravel()
    length_factor = 1000 if mesh.units == "mm" else 1
    values, drives = prescribed_displacement_cases(
        mesh.nodes, [path["displacements"]], fixed_nodes, cad_faces=cad_faces, length_factor=length_factor,
    )
    if values is None or not np.any(values):
        raise ValueError("displacement_path requires nonzero prescribed motion")
    fixed = np.concatenate([supports, *(dofs for axes in drives.values() for dofs in axes.values())])
    motion_m = values[0, fixed]
    solid = TotalLagrangianSolid(mesh, material_elasticity(material))
    prep_seconds = perf_counter() - start

    start = perf_counter()
    failure = None
    try:
        steps = solve_displacement_path(
            solid, fixed, motion_m, np.asarray(scales, dtype=float),
            accelerate_library=accelerate_library, reuse_factorization_structure=accelerate_library is not None,
        )
    except PathConvergenceError as error:
        steps = error.steps
        failure = {
            "failed_attempt_scale": error.failed_scale, "last_converged_scale": steps[-1].scale,
            "first_unmet_requested_scale": next(scale for scale in scales if scale > steps[-1].scale),
            "reason": str(error.__cause__),
        }
    solve_seconds = perf_counter() - start
    records = []
    work = 0.
    previous_scale, previous_force = 0., 0.
    requested = set(scales)
    for step in steps:
        state = step.state
        scale = step.scale
        work_force = float(state.force_n[fixed] @ motion_m)
        work += .5 * (work_force + previous_force) * (scale - previous_scale)
        previous_scale, previous_force = scale, work_force
        support = state.force_n[supports].reshape(-1, 3).sum(axis=0)
        net = np.bincount(fixed % 3, weights=state.force_n[fixed], minlength=3)
        records.append({
            "scale": scale, "requested": scale in requested,
            "displacement_reactions": [
                {"face": face, "displacement_m": {axis: float(step.displacement_m[dofs[0]])
                                                 for axis, dofs in axes.items()},
                 "reaction_n": {axis: float(state.force_n[dofs].sum()) for axis, dofs in axes.items()}}
                for face, axes in drives.items()
            ],
            "fixed_support_reaction_n": support.tolist(), "force_balance_n": net.tolist(),
            "relativeResidual": step.free_relative_residual, "strain_energy_j": state.energy_j,
            "integrated_work_j": work, "minimum_deformation_jacobian": state.min_det_f,
            "maximum_green_strain_norm": state.max_strain_norm,
            "newton_solves": step.newton_solves, "tangent_builds": step.tangent_builds,
            "symbolic_refactors": step.symbolic_refactors,
        })

    width = 10 if mesh.order == 2 else 4
    return {
        "analysis": "geometrically_nonlinear_displacement_path",
        "converged": failure is None, "failure": failure, "steps": records,
        "coordinates": mesh.nodes.tolist(), "elements": mesh.elements[:, :width].tolist(),
        "solution": steps[-1].displacement_m.tolist(), "solution_scale": steps[-1].scale,
        "metadata": {"order": mesh.order, "nodes": len(mesh.nodes), "elements": len(mesh.elements),
                     "model_unit": mesh.units, "coordinate_unit": "m", "displacement_unit": "m", "force_unit": "N",
                     "dof_order": "node-major xyz", "connectivity_index_base": 0,
                     "constitutive_model": "elastic St. Venant–Kirchhoff",
                     "preferred_factorization": "Accelerate sparse Cholesky" if accelerate_library else "SciPy splu",
                     "preparation_seconds": prep_seconds, "solve_seconds": solve_seconds},
    }

#!/usr/bin/env python3
"""Export an assembled linear-elastic case for the browser solver prototype."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import warnings

import numpy as np
from scipy.sparse.linalg import splu, spsolve

from assembly import MATERIALS, Material, apply_dirichlet, assemble, material_elasticity
from boundary import build_load_vector, face_nodes, parse_load, prescribed_displacement_cases, resolve_series_compliance
from mesh_tet import build_tet_mesh
from loads import gravity_load, cylinder_load
from native_solver import NATIVE_BIN, NATIVE_CHOLESKY, solve_native_csr
from orthotropic import OrthotropicMaterial
from stress_probe import compile_stress_probes


def resolve_material(material: str | dict) -> Material | OrthotropicMaterial:
    """Resolve a preset or a measured material with moduli expressed in MPa."""
    if isinstance(material, str):
        if material not in MATERIALS:
            raise ValueError(f"unknown material preset {material!r}")
        return MATERIALS[material]
    if isinstance(material, dict) and material.keys() & {"young_moduli_mpa", "poisson_ratios", "shear_moduli_mpa", "axes"}:
        return OrthotropicMaterial.from_properties(material)
    if not isinstance(material, dict) or material.keys() != {"young_modulus_mpa", "poisson_ratio"}:
        raise ValueError("material requires a preset name or isotropic or orthotropic properties")
    modulus, poisson = material["young_modulus_mpa"], material["poisson_ratio"]
    if type(modulus) not in (int, float) or type(poisson) not in (int, float):
        raise ValueError("young_modulus_mpa and poisson_ratio must be numbers")
    try:
        return Material("custom", modulus * 1e6, poisson)
    except OverflowError as error:
        raise ValueError("young_modulus_mpa must be finite") from error


def _reference_displacement(stiffness, rhs, native_reference):
    load_norm = np.linalg.norm(rhs)
    if native_reference and NATIVE_BIN.is_file():
        try:
            displacement, algorithm = solve_native_csr(stiffness, rhs)
            residual = np.linalg.norm(stiffness @ displacement - rhs) / load_norm
            if np.isfinite(residual) and residual <= 1e-7 and np.isfinite(displacement).all():
                return displacement, residual, algorithm
            raise RuntimeError(f"native reference residual {residual:.3g} is too large")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            warnings.warn(f"Native reference failed ({error}); using SciPy", stacklevel=2)

    displacement = spsolve(stiffness, rhs)
    if not np.isfinite(displacement).all():
        raise ValueError("Reference solve failed; check the mesh and constraints")
    residual = np.linalg.norm(stiffness @ displacement - rhs) / load_norm
    if not np.isfinite(residual) or residual > 1e-7:
        raise ValueError(f"Reference solve residual {residual:.3g} is too large; check constraints and mesh")
    return displacement, residual, "SciPy spsolve"


def _symmetric_with_positive_diagonal(stiffness):
    """Match the diagonal and symmetry checks in the equation core."""
    diagonal = stiffness.diagonal()
    if not np.all(np.isfinite(diagonal) & (diagonal > 0)):
        return False
    delta = (stiffness - stiffness.T).tocoo()
    tolerance = 1e-9 * np.sqrt(diagonal[delta.row] * diagonal[delta.col])
    return bool(np.all(np.abs(delta.data) <= tolerance))


def _local_cpu_result(stiffness, rhs, reference, residual, solver):
    """Reuse a local native result under the CPU equation-solver checks."""
    if solver not in NATIVE_CHOLESKY or not residual <= 1e-8:
        return None
    # The native CSR reader already checked indices, layout and finite values.
    if not _symmetric_with_positive_diagonal(stiffness):
        return None
    load_norm = np.hypot.reduce(rhs)
    if not np.isfinite(load_norm) or load_norm <= 0:
        return None
    residual = np.hypot.reduce(stiffness @ reference - rhs) / load_norm
    if not residual <= 1e-8:
        return None
    return {"solution": reference.tolist(), "iterations": 0, "relativeResidual": float(residual),
            "converged": True, "backend": "rust-cpu-reference-f64", "fallbackReason": None}


def _face_loads(mesh, fixed_nodes, load_specs, *, cad_faces=None, cad_bores=None, bearing=()):
    rhs, loads = build_load_vector(mesh.nodes, 3 * len(mesh.nodes), load_specs, cad_faces=cad_faces,
                                  bearing_loads=[parse_load(spec) for spec in bearing], cad_bores=cad_bores)
    if not np.isfinite(rhs).all():
        raise ValueError("Load must contain finite values")
    if cad_faces is None:
        for record in loads:
            if np.intersect1d(fixed_nodes, face_nodes(mesh.nodes, record["face"])).size:
                raise ValueError(f"Load face {record['face']} overlaps a fixed face; choose disjoint faces")
    return rhs, loads


def _add_distributed_loads(rhs, mesh, order, fixed_dofs, gravity, density, cylinder):
    details = {}
    if gravity is not None:
        if density is None:
            raise ValueError("Self weight requires density in kg/m3")
        force, details["gravity"] = gravity_load(mesh.nodes, mesh.elements, order, density, gravity)
        rhs += force
    if cylinder:
        traction, bore = cylinder_load(mesh.nodes, mesh.elements, order, cylinder)
        if np.any(traction[fixed_dofs]):
            raise ValueError("Cylinder load overlaps fixed degrees of freedom")
        bore.pop("region_nodes")
        details["cylinder"] = bore
        rhs += traction
    return details


def _load_balance(rhs, fixed_dofs, reaction, *, prescribed=False):
    total = rhs.reshape(-1, 3).sum(axis=0)
    if prescribed:
        nodes, components = np.divmod(fixed_dofs, 3)
        support_nodes, rows = np.unique(nodes, return_inverse=True)
        support = np.zeros((len(support_nodes), 3))
        support[rows, components] = reaction[fixed_dofs]
    else:
        support = reaction[fixed_dofs].reshape(-1, 3)
    reaction_sum = support.sum(axis=0)
    scale = np.sum(np.linalg.norm(rhs.reshape(-1, 3), axis=1))
    if prescribed:
        scale = max(scale, np.sum(np.linalg.norm(support, axis=1)))
    return {"total_force_n": total.tolist(), "reference_reaction_n": reaction_sum.tolist(),
            "reference_force_balance": float(np.linalg.norm(total + reaction_sum) / scale) if scale else 0.0}


def _mesh_metadata(mesh, geometry, units, mesh_size, order, mat, fixes, nnz):
    material_properties = mat.report()
    material_name = material_properties.pop("name")
    return {"geometry": geometry, "units": units, "mesh_size": mesh_size, "order": order,
            "material": material_name, "material_properties": material_properties,
            "fix": fixes[0], "fixes": fixes, "nodes": len(mesh.nodes), "elements": len(mesh.elements),
            "dofs": 3 * len(mesh.nodes), "nnz": nnz, "coordinate_unit": "m", "displacement_unit": "m",
            "force_unit": "N", "dof_order": "node-major xyz"}


def assemble_case(geometry: str, units: str, mesh_size: float, order: int,
                  mat: Material | OrthotropicMaterial, fix: str | list[str], load: str | list[str], *,
                  mesh=None, gravity=None, density=None, cylinder=None, native_reference=False,
                  cpu_only=False, cad_faces=None, cad_bores=None, bearing=()) -> dict:
    """Assemble in SI units and build CSR plus a direct solve of the same equations."""
    fixes = [fix] if isinstance(fix, str) else fix
    load_specs = [load] if isinstance(load, str) else load
    if not fixes or not (load_specs or bearing or gravity is not None or cylinder):
        raise ValueError("At least one fixed face and one load are required")
    mesh = mesh if mesh is not None else build_tet_mesh(geometry, mesh_size, order, units)
    fixed_nodes = np.unique(np.concatenate([face_nodes(mesh.nodes, f, cad_faces) for f in fixes]))
    fixed_dofs = (3 * fixed_nodes[:, None] + np.arange(3)).ravel()
    rhs, loads = _face_loads(mesh, fixed_nodes, load_specs, cad_faces=cad_faces, cad_bores=cad_bores, bearing=bearing)
    stiffness, _ = assemble(mesh.nodes, mesh.elements, material_elasticity(mat), order)
    load_details = _add_distributed_loads(rhs, mesh, order, fixed_dofs, gravity, density, cylinder)
    original_stiffness, original_rhs = stiffness, rhs.copy()
    stiffness, rhs = apply_dirichlet(stiffness, rhs, fixed_dofs)
    if not np.any(rhs):
        raise ValueError("No load remains on free degrees of freedom")
    stiffness.sort_indices()
    reference, residual, reference_solver = _reference_displacement(stiffness, rhs, native_reference)
    reaction = original_stiffness @ reference - original_rhs
    load_details.update(_load_balance(original_rhs, fixed_dofs, reaction))
    load_distribution = "consistent integrated loads"
    if loads:
        load_distribution = "prescribed CAD tractions" if cad_faces is not None else "equal nodal forces"
    case = {
        "coordinates": mesh.nodes.tolist(),
        "metadata": {
            **_mesh_metadata(mesh, geometry, units, mesh_size, order, mat, fixes, stiffness.nnz),
            "loads": loads, "load_distribution": load_distribution,
            "integrated_loads": load_details, "reference_relative_residual": float(residual),
            "reference_solver": reference_solver,
        },
    }
    cpu_result = _local_cpu_result(stiffness, rhs, reference, residual, reference_solver) if cpu_only else None
    if cpu_result is not None:
        case["cpu_result"] = cpu_result
    else:
        case.update(rowPtr=stiffness.indptr.tolist(), colIdx=stiffness.indices.tolist(),
                    values=stiffness.data.tolist(), rhs=rhs.tolist(), reference=reference.tolist())
    return case


def _solve_load_vectors(stiffness, forces):
    load_norms = np.hypot.reduce(forces, axis=1)
    if np.any(~np.isfinite(load_norms) | (load_norms <= 0)):
        raise ValueError("each case must have a finite, nonzero load on free DOFs")

    def residuals(displacements):
        delta = (stiffness @ displacements.T).T - forces
        return np.hypot.reduce(delta, axis=1) / load_norms

    if NATIVE_BIN.is_file():
        try:
            displacements, solver = solve_native_csr(stiffness, forces)
            error = residuals(displacements)
            if np.all(error <= 1e-8):
                return displacements, error, solver
            raise RuntimeError("a native load-case result exceeded the CPU residual tolerance")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
            warnings.warn(f"Native batch solve failed ({error}); using SciPy", stacklevel=2)

    displacements = splu(stiffness.tocsc()).solve(forces.T).T
    error = residuals(displacements)
    if not np.all(error <= 1e-8):
        raise ValueError("a load case failed the CPU residual check; check the mesh and constraints")
    return displacements, error, "SciPy splu"


def _solve_prescribed_cases(stiffness, rhs, values, constrained_dofs):
    free = np.ones(stiffness.shape[0], dtype=bool)
    free[constrained_dofs] = False
    free_rows = stiffness[free]
    reduced = free_rows[:, free].tocsr()
    reduced.sort_indices()
    forces = rhs[:, free] - (free_rows @ values.T).T
    active = np.any(forces != 0, axis=1)
    errors = np.zeros(len(rhs))
    solutions = values.copy()
    solver = "prescribed values"
    if np.any(active):
        if not _symmetric_with_positive_diagonal(reduced):
            raise ValueError("load cases require a symmetric stiffness matrix with a positive diagonal")
        displacements, residuals, solver = _solve_load_vectors(reduced, forces[active])
        solutions[np.ix_(active, free)] = displacements
        errors[active] = residuals
    return solutions, errors, solver, reduced.nnz


def _solve_compliant_cases(stiffness, rhs, commands, constrained_dofs, compliant_drives):
    """Condense the springs to one generalized displacement per compliant component."""
    count = len(commands)
    groups, compliance = zip(*compliant_drives)
    compliance = np.array(compliance)
    commanded = np.column_stack([commands[:, dofs[0]] for dofs in groups])
    boundary_values = np.concatenate((commands, np.zeros((len(groups), commands.shape[1]))))
    for index, dofs in enumerate(groups):
        boundary_values[:count, dofs] = 0
        boundary_values[count + index, dofs] = 1
    loads = np.concatenate((rhs, np.zeros((len(groups), rhs.shape[1]))))
    fields, _, solver, nnz = _solve_prescribed_cases(stiffness, loads, boundary_values, constrained_dofs)

    # The first fields hold the compliant components at zero. The remaining
    # fields give the response to unit motion on each compliant component.
    trial_reactions = np.column_stack([
        ((stiffness[dofs] @ fields.T).T - loads[:, dofs]).sum(axis=1) for dofs in groups
    ])
    response = trial_reactions[count:].T
    # q + C (r0 + H q) = command. Scaling by sqrt(C) gives I + sqrt(C) H sqrt(C).
    root = np.sqrt(compliance)
    system = np.eye(len(root)) + root[:, None] * response * root
    scaled_rhs = commanded / root - trial_reactions[:count] * root
    try:
        part_motion = np.linalg.solve(system, scaled_rhs.T).T * root
    except np.linalg.LinAlgError as error:
        raise ValueError("the compliant displacement response could not be solved") from error
    solutions = fields[:count] + part_motion @ fields[count:]
    reactions = (stiffness @ solutions.T).T - rhs
    drive_reactions = np.column_stack([reactions[:, dofs].sum(axis=1) for dofs in groups])
    if not np.allclose(part_motion + compliance * drive_reactions, commanded, rtol=1e-8, atol=1e-14):
        raise ValueError("a load case failed the series compliance check")

    free = np.ones(stiffness.shape[0], dtype=bool)
    free[constrained_dofs] = False
    coupling = stiffness[:, constrained_dofs][free]
    lifted_rhs = rhs[:, free] - (coupling @ solutions[:, constrained_dofs].T).T
    error = np.hypot.reduce(reactions[:, free], axis=1)
    scale = np.hypot.reduce(lifted_rhs, axis=1)
    relative = np.divide(error, scale, out=np.where(error == 0, 0.0, np.inf), where=scale > 0)
    if not np.isfinite(solutions).all() or not np.all(relative <= 1e-8):
        raise ValueError("a compliant load case failed the CPU residual check")
    return solutions, relative, solver, nnz


def assemble_load_cases(geometry, units, mesh_size, order, mat, fixes, shared_loads, cases, *,
                        mesh=None, gravity=None, density=None, cylinder=None, cad_faces=None, cad_bores=None,
                        bearing=(), probe_bounds=(), series_compliance=None):
    """@entry Solve named load cases with one stiffness assembly and factorization."""
    fixes = [fixes] if isinstance(fixes, str) else fixes
    shared_loads = [shared_loads] if isinstance(shared_loads, str) else shared_loads
    if not fixes:
        raise ValueError("load cases require at least one fixed face")
    mesh = mesh if mesh is not None else build_tet_mesh(geometry, mesh_size, order, units)
    fixed_nodes = np.unique(np.concatenate([face_nodes(mesh.nodes, face, cad_faces) for face in fixes]))
    fixed_dofs = (3 * fixed_nodes[:, None] + np.arange(3)[None, :]).ravel()
    length_factor, stress_factor = (1000, 1e-6) if units == "mm" else (1, 1)
    prescribed, driven = prescribed_displacement_cases(
        mesh.nodes, [case.get("displacements", {}) for case in cases], fixed_nodes,
        cad_faces=cad_faces, length_factor=length_factor)
    compliance = resolve_series_compliance(series_compliance, driven, length_factor) if series_compliance is not None else {}
    if driven:
        fixed_dofs = np.concatenate([fixed_dofs, *(dofs for axes in driven.values() for dofs in axes.values())])
    common_rhs, common_records = _face_loads(mesh, fixed_nodes, shared_loads,
                                             cad_faces=cad_faces, cad_bores=cad_bores, bearing=bearing)
    common_details = _add_distributed_loads(common_rhs, mesh, order, fixed_dofs, gravity, density, cylinder)
    loads_by_case = [_face_loads(mesh, fixed_nodes, case.get("loads", []), cad_faces=cad_faces,
                                 cad_bores=cad_bores, bearing=case.get("bearing", ())) for case in cases]
    original_rhs = np.stack([common_rhs + rhs for rhs, _ in loads_by_case])
    elasticity = material_elasticity(mat)
    original_stiffness, _ = assemble(mesh.nodes, mesh.elements, elasticity, order)
    if prescribed is None:
        stiffness, forces = apply_dirichlet(original_stiffness, original_rhs, fixed_dofs)
        stiffness.sort_indices()
        if not _symmetric_with_positive_diagonal(stiffness):
            raise ValueError("load cases require a symmetric stiffness matrix with a positive diagonal")
        results, errors, solver = _solve_load_vectors(stiffness, forces)
        nnz = stiffness.nnz
    elif compliance:
        compliant_drives = [(driven[face][axis], value) for face, axes in compliance.items() for axis, value in axes.items()]
        results, errors, solver, nnz = _solve_compliant_cases(
            original_stiffness, original_rhs, prescribed, fixed_dofs, compliant_drives)
    else:
        results, errors, solver, nnz = _solve_prescribed_cases(original_stiffness, original_rhs, prescribed, fixed_dofs)
    probes = compile_stress_probes(mesh, probe_bounds, length_factor)
    case_results = []
    solved_cases = zip(cases, loads_by_case, original_rhs, results, errors, strict=True)
    for index, (case, (_, records), rhs, solution, error) in enumerate(solved_cases):
        reaction = original_stiffness @ solution - rhs
        result = {"name": case["name"], "loads": common_records + records, "solution": solution.tolist(),
                  "relativeResidual": float(error), "converged": True,
                  "integrated_loads": {**common_details, **_load_balance(rhs, fixed_dofs, reaction,
                                                                       prescribed=bool(driven))}}
        if driven:
            result["displacement_reactions"] = [
                {"face": face, "displacement_m": {axis: float(solution[dofs[0]]) for axis, dofs in axes.items()},
                 "reaction_n": {axis: float(reaction[dofs].sum()) for axis, dofs in axes.items()}}
                for face, axes in driven.items()]
            for drive in result["displacement_reactions"]:
                face = drive["face"]
                if face in compliance:
                    drive["series_compliance_m_per_n"] = compliance[face]
                    drive["commanded_displacement_m"] = {
                        axis: float(prescribed[index, driven[face][axis][0]]) for axis in compliance[face]}
        if probes:
            result["stress_probes"] = [probe.evaluate(solution, elasticity, stress_factor) for probe in probes]
        case_results.append(result)
    metadata = _mesh_metadata(mesh, geometry, units, mesh_size, order, mat, fixes, nnz)
    metadata["reference_solver"] = solver
    if probes:
        metadata["stress_unit"] = "MPa" if units == "mm" else "Pa"
    return {
        "coordinates": mesh.nodes.tolist(),
        "metadata": metadata,
        "cases": case_results,
    }


def export_case(geometry: str, units: str, mesh_size: float, order: int,
                material: str | dict, fix: str | list[str], load: str | list[str], output: Path, *,
                mesh=None, gravity=None, density=None, cylinder=None) -> dict:
    """@entry Write a prepared equation case for reuse outside the local service."""
    case = assemble_case(geometry, units, mesh_size, order, resolve_material(material), fix, load,
                         mesh=mesh, gravity=gravity, density=density, cylinder=cylinder)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(case, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return case["metadata"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", default="box:0.1,0.01,0.01")
    parser.add_argument("--units", choices=("m", "mm"), default="m")
    parser.add_argument("--mesh-size", type=float, default=0.005)
    parser.add_argument("--order", type=int, choices=(1, 2), default=2)
    parser.add_argument("--material", choices=sorted(MATERIALS), default="steel")
    parser.add_argument("--fix", action="append", help="clamp a face, e.g. x_min; repeatable")
    parser.add_argument("--load", action="append", help="total face force, e.g. 'x_max: fz=-100'; repeatable")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export_case(args.geometry, args.units, args.mesh_size, args.order,
                                 args.material, args.fix or ["x_min"],
                                 args.load or ["x_max: fx=1000"], args.output), indent=2))


if __name__ == "__main__":
    main()

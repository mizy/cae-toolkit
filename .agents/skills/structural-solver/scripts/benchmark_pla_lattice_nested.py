#!/usr/bin/env python3
"""Refine an existing lattice mesh and compare its compliance on nested T10 spaces."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from assembly import GAUSS4_W, TET10_GAUSS_DN, elasticity_D, physical_gradients, strain_displacement_matrix
from benchmark_pla_flexure import LOAD_N, ThreePointBendGeometry
from benchmark_pla_lattice_transfer import POISSON_RATIO, compare_transfers, run_mesh
from mesh_tet import TetMesh, elevate_tet_mesh, read_msh22


ENERGY_FRACTION = .5


def strain_energy_by_element(mesh, displacement_m, modulus_mpa):
    """Integrate elastic strain energy at the same T10 quadrature as the solver."""
    material = elasticity_D(modulus_mpa * 1e6, POISSON_RATIO)
    result = np.zeros(len(mesh.elements))
    displacement = np.asarray(displacement_m).reshape(-1, 3)
    for begin in range(0, len(result), 512):
        batch = slice(begin, begin + 512)
        element = mesh.elements[batch]
        nodes = mesh.nodes[element]
        movement = displacement[element].reshape(-1, 30, 1)
        for gradient, weight in zip(TET10_GAUSS_DN, GAUSS4_W, strict=True):
            derivatives, determinant = physical_gradients(nodes, gradient, 2)
            strain = (strain_displacement_matrix(derivatives) @ movement)[..., 0]
            result[batch] += weight * determinant * np.sum((strain @ material) * strain, axis=1) / 12.
    return result


def refine_nested(mesh, energy, *, marking_scores=None):
    """Bisect the smallest set of cells carrying half the supplied indicator."""
    from skfem import MeshTet

    scores = energy if marking_scores is None else np.asarray(marking_scores)
    if (scores.shape != (len(mesh.elements),) or not np.isfinite(scores).all()
            or np.any(scores < 0.) or scores.sum() <= 0.):
        raise ValueError("refinement requires finite, nonnegative marking scores with a positive sum")
    ranking = np.argsort(scores, kind="stable")[::-1]
    count = int(np.searchsorted(np.cumsum(scores[ranking]), ENERGY_FRACTION * scores.sum()) + 1)
    corners = mesh.elements[:, :4]
    active, local = np.unique(corners, return_inverse=True)
    initial = MeshTet(np.ascontiguousarray(mesh.nodes[active].T),
                      np.ascontiguousarray(local.reshape(corners.shape).T))
    refined = initial.refined(ranking[:count].astype(np.int32))
    refined_cells = refined.t.T.copy()
    xyz = refined.p.T[refined_cells]
    determinants = np.linalg.det(xyz[:, 1:] - xyz[:, :1])
    if not np.all(np.isfinite(determinants) & (determinants != 0.)):
        raise ValueError("nested bisection created a degenerate tetrahedron")
    reversed_cells = determinants < 0.
    refined_cells[reversed_cells] = refined_cells[reversed_cells][:, [0, 2, 1, 3]]
    volume = float(np.abs(determinants).sum() / 6)
    initial_xyz = mesh.nodes[corners]
    previous_volume = float(np.linalg.det(initial_xyz[:, 1:] - initial_xyz[:, :1]).sum() / 6.)
    if len(refined_cells) <= len(corners) or not np.isclose(volume, previous_volume, rtol=1e-10, atol=0.):
        raise ValueError("nested refinement must add cells while preserving material volume")
    return elevate_tet_mesh(refined.p.T, refined_cells, mesh.units, mesh.geometry), {
        "marked_elements": count, "energy_fraction_marked": float(energy[ranking[:count]].sum() / energy.sum()),
        "score_fraction_marked": float(scores[ranking[:count]].sum() / scores.sum()),
        "material_volume_mm3": volume * 1e9, "minimum_t4_jacobian_mm3": float(np.min(np.abs(determinants)) * 1e9),
    }


def compare_nested_transfers(benchmark, results):
    """Replay the held-out geometry comparison using the latest checked nested solutions."""
    cases = {}
    for name, rows in results.items():
        solved = [(i, row) for i, row in enumerate(rows["rounds"], start=1)
                  if row.get("passed_reaction_check")]
        if not solved:
            continue
        number, finest = solved[-1]
        cases[name] = {"comparison": {
            **benchmark["specimens"][name]["comparison"],
            "finest_t10_stiffness_n_per_mm": finest["stiffness_n_per_mm"],
            "finest_reaction_checked_t10": f"nested-round-{number}",
            "t10_stiffness_change_by_step": [{"relative_change": finest["relative_change_from_parent"]}],
        }}
    return compare_transfers(cases, benchmark["coupon_modulus_mpa"])


def main():
    """@entry Test targeted refinement while retaining the original mesh geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-stage", choices=("t10_refined", "t10_fine", "t10_finer"), default="t10_refined")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    if min(args.rounds, args.repetitions) < 1:
        parser.error("positive refinement rounds and repetitions are required")
    benchmark = json.loads((args.benchmark_dir / "benchmark.json").read_text())
    modulus = benchmark["coupon_modulus_mpa"]
    report = {"dataset": benchmark["dataset"], "coupon_modulus_mpa": modulus, "energy_fraction": ENERGY_FRACTION,
              "base_solve": args.base_stage, "specimens": {}}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.output_dir / "nested.json"
    for name, case in benchmark["specimens"].items():
        base = case["simulations"].get(args.base_stage, {})
        result = report["specimens"][name] = {"base": base, "rounds": []}
        if not base.get("passed_reaction_check"):
            result["status"] = "No reaction-checked base mesh"
            continue
        source = args.benchmark_dir / name / args.base_stage.removeprefix("t10_")
        nodes, elements, order = read_msh22(source / "lattice-t10.msh")
        mesh = TetMesh(nodes, elements, order, "m", name)
        geometry = ThreePointBendGeometry(**case["test_geometry_mm"])
        measured = case["comparison"]["published_median_stiffness_n_per_mm"]
        previous = base
        for iteration in range(1, args.rounds + 1):
            folder = args.output_dir / name / f"round-{iteration}"
            folder.mkdir(parents=True, exist_ok=True)
            start = perf_counter()
            displacement = np.fromfile(source / "t10-result.u.bin", dtype="<f8")
            energy = strain_energy_by_element(mesh, displacement, modulus)
            external_work = LOAD_N**2 / (1000 * previous["stiffness_n_per_mm"])
            energy_error = abs(2 * energy.sum() / external_work - 1.)
            if energy_error > 1e-6:
                raise ValueError(f"strain energy and force–displacement work differ for {name}")
            mesh, audit = refine_nested(mesh, energy)
            overhead = perf_counter() - start
            run = run_mesh(mesh, geometry, modulus, folder, 2, args.repetitions)
            run.update(audit, refinement_seconds=overhead, input_energy_balance_relative_error=float(energy_error))
            result["rounds"].append(run)
            if "error" in run:
                result["status"] = "Native solve failed"
                break
            if not run.get("passed_reaction_check"):
                result["status"] = "Refined mesh failed the reaction check"
                break
            stiffness = run["stiffness_n_per_mm"]
            previous_stiffness = previous["stiffness_n_per_mm"]
            run["relative_change_from_parent"] = stiffness / previous_stiffness - 1.
            run["relative_error_to_measured_median"] = stiffness / measured - 1.
            if stiffness > previous_stiffness * (1. + 1e-6):
                raise ValueError(f"nested stiffness increased for {name} under the same loading")
            print(f"{name} round {iteration}, {run['elements']} tetrahedra, "
                  f"{stiffness:.3f} N/mm, {run['seconds']['wall']:.3f} s", flush=True)
            previous, source = run, folder
        result_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    report["cross_geometry_calibration"] = compare_nested_transfers(benchmark, report["specimens"])
    result_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(result_path)


if __name__ == "__main__":
    main()

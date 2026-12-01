#!/usr/bin/env python3
"""Benchmark T10 structural accuracy and native wall time on fixed inputs."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

import gmsh
import numpy as np

from assembly import Material
from boundary import build_load_vector, face_nodes
from mesh_tet import build_tet_mesh, write_msh22
from solve import NATIVE_BIN
from step_volume import inspect_step, mesh_step


def make_bracket_step(path):
    """Generate a 56 × 24 × 8 mm mounting lug with a through-hole."""
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        # The STEP writer can retain the OpenCASCADE unit from an earlier import.
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.add("footed_lug")
        occ = gmsh.model.occ
        base = occ.addBox(0, 0, 0, 18, 24, 8)
        arm = occ.addBox(12, 2, 4, 44, 20, 4)
        body, _ = occ.fuse([(3, base)], [(3, arm)])
        hole = occ.addCylinder(46, 12, 3, 0, 0, 6, 3.2)
        occ.cut(body, [(3, hole)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def reference_solution(mesh, material, rhs, fixed):
    """Independently assemble curved P2 elasticity at higher quadrature order."""
    from skfem import Basis, ElementTetP2, ElementVector, MeshTet2, condense, solve
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    reference = MeshTet2(mesh.nodes.T.copy(), mesh.elements.T.copy())
    element = ElementTetP2()
    basis = Basis(reference, ElementVector(element), intorder=5)
    # scikit-fem renumbers vertices and edge DOFs on import. Use connectivity
    # to recover the exact permutation, including curved midside points.
    permutation = np.empty(len(mesh.nodes), dtype=np.int64)
    permutation[mesh.elements.T] = reference.dofs.element_dofs
    if not np.array_equal(reference.doflocs[:, permutation].T, mesh.nodes):
        raise ValueError("reference mesh node mapping does not match the input mesh")
    vector_dofs = np.column_stack(basis.split_indices())[permutation].ravel()
    reference_rhs = np.empty_like(rhs)
    reference_rhs[vector_dofs] = rhs
    stiffness = linear_elasticity(*lame_parameters(material.E, material.nu)).assemble(basis)
    displacement = solve(*condense(stiffness, reference_rhs, D=vector_dofs[fixed]))
    return displacement[vector_dofs]


def measure_native(label, binary, backend, mesh_path, directory, conditions, repetitions, *, timeout=60.):
    condition_path = directory / f"{label}-conditions.json"
    condition_path.write_text(json.dumps({**conditions, "backend": backend}), encoding="utf-8")
    # The binary replaces the final extension. A disposable suffix makes
    # labels such as ratio-0.25 and ratio-0.5 retain distinct output stems.
    prefix = directory / f"{label}-result.run"
    samples = []
    for _ in range(repetitions):
        start = perf_counter()
        try:
            run = subprocess.run([binary, mesh_path, condition_path, prefix], capture_output=True,
                                 text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"error": f"native process exceeded {timeout:g} seconds",
                    "wall_seconds_until_failure": perf_counter() - start}, None
        if run.returncode:
            return {"error": run.stderr.strip() or f"process exited with {run.returncode}",
                    "wall_seconds_until_failure": perf_counter() - start}, None
        sample = json.loads(prefix.with_suffix(".summary.json").read_text(encoding="utf-8"))
        samples.append({"wall": perf_counter() - start, "native": sample["time_total_s"],
                        "assembly": sample["time_assembly_s"], "linear_solve": sample["time_lu_s"],
                        "stress_and_reactions": sample["time_stress_s"]})
    return {
        "algorithm": sample.get("algorithm", "faer sparse LU" if backend == "cpu" else "wgpu PCG"),
        "reaction_balance": sample["reaction_balance"],
        "mean_von_mises_pa": sample["mean_von_mises_pa"],
        "max_von_mises_pa": sample["max_von_mises_pa"],
        "gpu_convergence": sample.get("gpu_convergence"),
        "equilibrium_refinement": sample.get("equilibrium_refinement"),
        "relative_free_residual": sample.get("relative_free_residual"),
        "prescribed_reactions_n": sample.get("prescribed_reactions_n"),
        "strain_energy_j": sample.get("strain_energy_j"),
        "seconds": {stage: median(r[stage] for r in samples) for stage in samples[0]},
        "wall_samples_s": [r["wall"] for r in samples],
    }, np.fromfile(prefix.with_suffix(".u.bin"), dtype="<f8")


def benchmark(name, output, mesh, mesh_seconds, material, fix, load, binaries,
              repetitions, *, cad_faces=None, analytical=None):
    directory = output / name
    directory.mkdir(exist_ok=True)
    mesh_path = directory / "mesh.msh"
    write_msh22(mesh.nodes, mesh.elements, mesh.order, mesh_path)
    fixed = (3 * face_nodes(mesh.nodes, fix, cad_faces)[:, None] + np.arange(3)).ravel()
    rhs, loads = build_load_vector(mesh.nodes, 3 * len(mesh.nodes), [load], cad_faces=cad_faces)
    loaded = face_nodes(mesh.nodes, loads[0]["face"], cad_faces)
    force = np.array(loads[0]["force_total"])
    force_norm = np.linalg.norm(force)
    conditions = {"material": {"E": material.E, "nu": material.nu}, "nodal": {
        "fixed_dofs": fixed.tolist(), "load_vector": rhs.tolist(), "load_nodes": loaded.tolist(),
    }}

    def effective_displacement(u):
        return float(u @ rhs / force_norm)

    start = perf_counter()
    reference = reference_solution(mesh, material, rhs, fixed)
    reference_seconds = perf_counter() - start
    reference_delta = effective_displacement(reference)
    result = {"nodes": len(mesh.nodes), "elements": len(mesh.elements), "dofs": 3 * len(mesh.nodes),
              "mesh_seconds": mesh_seconds,
              "fixed_face": fix, "loads": loads, "material": conditions["material"],
              "reference": {"displacement_mm": reference_delta * 1000, "seconds": reference_seconds},
              "analytical": analytical, "solves": {}}
    for label, binary, backend in binaries:
        sample, displacement = measure_native(label, binary, backend, mesh_path, directory, conditions, repetitions)
        result["solves"][label] = sample
        if displacement is None:
            sample["passed"] = False
            continue
        delta = effective_displacement(displacement)
        sample["displacement_mm"] = delta * 1000
        sample["reference_relative_error"] = abs(delta - reference_delta) / abs(reference_delta)
        sample["displacement_field_relative_error"] = float(
            np.linalg.norm(displacement - reference) / np.linalg.norm(reference))
        sample["passed"] = bool(sample["displacement_field_relative_error"] < 0.005
                                and sample["reference_relative_error"] < 0.005
                                and sample["reaction_balance"] < 0.001)
        if analytical is not None:
            error = abs(delta * 1000 - analytical["displacement_mm"]) / analytical["displacement_mm"]
            sample["analytical_error"] = error
            sample["passed"] &= error < analytical["displacement_tolerance"]
            if "mean_stress_pa" in analytical:
                error = abs(sample["mean_von_mises_pa"] / analytical["mean_stress_pa"] - 1)
                sample["analytical_stress_error"] = error
                sample["passed"] &= error < 0.03
    return result


def main():
    """@entry Run the reproducible analytical and printed-part geometry cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--before", type=Path, help="optional previous native release binary")
    parser.add_argument("--before-gpu", type=Path, help="optional previous native release binary to run in GPU mode")
    parser.add_argument("--gpu", action="store_true", help="also measure the native GPU route")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if not NATIVE_BIN.is_file():
        parser.error("build native/ in release mode first")
    if args.before is not None and not args.before.is_file():
        parser.error("--before must be an existing native binary")
    if args.before_gpu is not None and (not args.gpu or not args.before_gpu.is_file()):
        parser.error("--before-gpu requires --gpu and an existing native binary")
    try:
        import skfem
    except ImportError:
        parser.error("install the benchmark-only dependency scikit-fem==12.0.2")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    binaries = [("cpu", NATIVE_BIN, "cpu")]
    if args.before:
        binaries.insert(0, ("before", args.before.resolve(), "cpu"))
    if args.before_gpu:
        binaries.append(("before_gpu", args.before_gpu.resolve(), "gpu"))
    if args.gpu:
        binaries.append(("gpu", NATIVE_BIN, "gpu"))
    cases = {}
    steel = Material("steel", 210e9, 0.3)
    length, side, force = 0.1, 0.01, 1000.0
    axial_mm = 1000 * force * length / (steel.E * side**2)
    bending_mm = 1000 * force * length**3 / (3 * steel.E * side**4 / 12)
    for name, size, load, analytical in (
        ("tension", 0.005, "x_max: fx=1000", {"displacement_mm": axial_mm,
         "displacement_tolerance": 0.01, "mean_stress_pa": force / side**2}),
        ("cantilever", 0.0025, "x_max: fz=-1000", {"displacement_mm": bending_mm,
         "displacement_tolerance": 0.05}),
    ):
        start = perf_counter()
        mesh = build_tet_mesh("box:0.1,0.01,0.01", size, 2, "m")
        cases[name] = benchmark(name, output, mesh, perf_counter() - start, steel, "x_min", load,
                                binaries, args.repetitions, analytical=analytical)

    bracket = output / "print-bracket.step"
    make_bracket_step(bracket)
    faces = inspect_step(bracket, "mm")["faces"]
    base = next(f["id"] for f in faces if abs(f["center"][2]) < 1e-6)
    bore = next(f["id"] for f in faces if f["type"] == "Cylinder")
    polymer = Material("example polymer", 2.4e9, 0.36)
    bracket_cases = []
    for size in (3, 2, 1.5):
        name = f"bracket-{size:g}mm"
        start = perf_counter()
        mesh, regions, _ = mesh_step(bracket, "mm", size, 2)
        result = benchmark(name, output, mesh, perf_counter() - start, polymer, base,
                           f"{bore}: fx=10,fz=-10", binaries, args.repetitions, cad_faces=regions)
        result["mesh_size_mm"] = size
        cases[name] = result
        bracket_cases.append(result)

    change = None
    medium, fine = [case["solves"]["cpu"].get("displacement_mm") for case in bracket_cases[-2:]]
    if medium is not None and fine:
        change = abs(medium - fine) / abs(fine)
    convergence = {"mesh_sizes_mm": [2, 1.5], "relative_change": change,
                   "tolerance": 0.01, "passed": change is not None and change < 0.01}

    report = {"platform": platform.platform(), "repetitions": args.repetitions, "gmsh": gmsh.__version__,
              "reference": f"scikit-fem {skfem.__version__}, P2, quadrature order 5, identical nodal loads",
              "tolerances": {"reference_relative": 0.005, "reaction_balance": 0.001},
              "bracket_displacement_convergence": convergence, "cases": cases}
    report_path = output / "benchmark.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(report_path)
    return 0 if convergence["passed"] and all(case["solves"]["cpu"]["passed"] for case in cases.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

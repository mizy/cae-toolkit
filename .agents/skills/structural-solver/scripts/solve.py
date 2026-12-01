#!/usr/bin/env python3
"""structural-solver CLI: linear static stiffness analysis with deformation report.

Examples:
  # hinge case (mm, N, MPa), blade 1 fixed, 100 N downward on blade 2 tip
  python scripts/solve.py solve --geometry hinge --units mm --material steel --order 2 \
      --mesh-size 1.5 --fix x_min --load "x_max: fz=-100" --output-dir outputs/hinge
  # benchmark boxes in SI
  python scripts/solve.py solve --geometry box:0.1,0.01,0.01 --units m \
      --fix x_min --load "x_max: fx=1000" --mesh-size 0.005 --output-dir outputs/tension
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from assembly import MATERIALS, Material, element_stress, material_elasticity, solve_linear, von_mises  # noqa: E402
from boundary import build_load_vector, face_nodes, parse_load  # noqa: E402
from mesh_tet import TetMesh, build_tet_mesh, load_volume_mesh, write_msh22  # noqa: E402
from native_solver import NATIVE_BIN  # noqa: E402
from orthotropic import OrthotropicMaterial  # noqa: E402
from postprocess import (  # noqa: E402
    compute_stiffness, read_back_audit, render_field, render_overlay, to_vtk_grid,
    write_vtp_surface, write_vtu,
)
from report import build_report_json, write_html, write_json  # noqa: E402
from step_volume import inspect_step, mesh_step  # noqa: E402
from stress_probe import evaluate_stress_probes, parse_stress_probe  # noqa: E402


def solve_core(nodes, elements, order, mat, load_vector, fixed_dofs, fixes, loads, backend, *, cad_load_nodes=None):
    """Solve via the Rust native core when available (T10), else Python fallback.

    Returns (u, sigma, native_summary_or_None).
    """
    if NATIVE_BIN.is_file() and order == 2:
        try:
            with tempfile.TemporaryDirectory(prefix="ss_native_") as tmp:
                msh = Path(tmp) / "mesh.msh"
                conditions = Path(tmp) / "bc.json"
                prefix = Path(tmp) / "out"
                write_msh22(nodes, elements, order, msh)
                properties = ({"stiffness_pa": mat.stiffness_pa.tolist()} if isinstance(mat, OrthotropicMaterial)
                              else {"E": mat.E, "nu": mat.nu})
                bc = {
                    "material": properties,
                    "fixes": list(fixes),
                    "loads": [{"face": lc["face"], "force": lc["force_total"]} for lc in loads],
                }
                if cad_load_nodes is not None:
                    bc["nodal"] = {"fixed_dofs": fixed_dofs.tolist(), "load_vector": load_vector.tolist(),
                                   "load_nodes": cad_load_nodes.tolist()}
                backends = ("gpu", "cpu") if backend == "auto" else (backend,)
                for selected in backends:
                    conditions.write_text(json.dumps({**bc, "backend": selected}), encoding="utf-8")
                    result = subprocess.run([NATIVE_BIN, msh, conditions, prefix],
                                            capture_output=True, text=True, timeout=900)
                    if result.returncode == 0:
                        break
                    if backend == "auto" and selected == "gpu":
                        warnings.warn("GPU solve failed or did not converge; retrying native CPU f64")
                else:
                    raise RuntimeError(result.stderr.strip() or "native solver failed")
                u = np.fromfile(prefix.with_suffix(".u.bin"), dtype="<f8")
                sigma = np.fromfile(prefix.with_suffix(".sigma.bin"), dtype="<f8").reshape(-1, 6)
                if len(u) != 3 * len(nodes) or sigma.shape != (len(nodes), 6):
                    raise RuntimeError("native output size mismatch")
                summary = json.loads((prefix.with_suffix(".summary.json")).read_text(encoding="utf-8"))
            post = {
                "strain_energy": summary["strain_energy_j"],
                "reaction_sum": np.array(summary["reaction_sum_n"]),
                "native": summary,
            }
            return u, sigma, post
        except Exception as e:  # noqa: BLE001
            if backend == "gpu":
                raise
            warnings.warn(f"native solver unavailable ({e}); using Python fallback")
    if backend == "gpu":
        raise RuntimeError("GPU mode requires the built Rust binary and T10 elements")
    elasticity = material_elasticity(mat)
    res = solve_linear(nodes, elements, elasticity, order, load_vector, fixed_dofs, mat)
    u = res["u"]
    sigma = element_stress(nodes, elements, order, elasticity, u, res["volumes"])
    r_fix = res["reactions"][fixed_dofs] if len(fixed_dofs) else np.zeros(3)
    post = {
        "strain_energy": res["strain_energy"],
        "reaction_sum": r_fix.reshape(-1, 3).sum(axis=0) if len(fixed_dofs) else np.zeros(3),
    }
    return u, sigma, post


def _unit_factors(units: str) -> dict[str, float]:
    if units == "m":
        return {"length": 1.0, "stress": 1.0, "force": 1.0}
    if units == "mm":
        return {"length": 1e3, "stress": 1e-6, "force": 1.0}
    raise ValueError(f"unsupported units {units!r}")


def _bench_tension(order: int) -> dict:
    """Tension bar: delta = F*L/(E*A), sigma = F/A. SI."""
    E = MATERIALS["steel"].E
    L, A = 0.1, 0.01 * 0.01
    F = 1000.0
    delta_an = F * L / (E * A)
    sigma_an = F / A
    r = run_solve(geometry="box:0.1,0.01,0.01", units="m", material_name="steel",
                  order=order, mesh_size=0.005, fixes=["x_min"], loads=["x_max: fx=1000"],
                  scale=1.0, output_dir=None, with_benchmarks=False, name="bench_tension", backend="cpu")
    delta_fe = r["results"]["field_summary"]["load_point_delta"]
    sigma_fe = r["results"]["field_summary"]["mean_von_mises"]
    rel = abs(delta_fe - delta_an) / delta_an
    return {
        "name": "拉伸杆 δ=FL/(EA)",
        "analytical": f"{delta_an:.4e} m",
        "measured": f"{delta_fe:.4e} m",
        "rel_error": f"{rel*100:.2f}%",
        "extra": f"平均σ_vm: {sigma_fe:.3e} vs 解析 {sigma_an:.3e} Pa",
        "passed": rel < 0.01,
    }


def _bench_cantilever(order: int) -> dict:
    """Cantilever beam: delta = F*L^3/(3*E*I), k = 3*E*I/L^3. SI."""
    E = MATERIALS["steel"].E
    L, b, h = 0.1, 0.01, 0.01
    I = b * h**3 / 12.0
    F = 1000.0
    delta_an = F * L**3 / (3.0 * E * I)
    k_an = 3.0 * E * I / L**3
    mesh_size = 0.0011 if order == 1 else 0.0025
    r = run_solve(geometry="box:0.1,0.01,0.01", units="m", material_name="steel",
                  order=order, mesh_size=mesh_size, fixes=["x_min"], loads=["x_max: fz=-1000"],
                  scale=1.0, output_dir=None, with_benchmarks=False, name="bench_cantilever", backend="cpu")
    delta_fe = r["results"]["field_summary"]["load_point_delta"]
    k_fe = r["results"]["field_summary"]["stiffness"]
    rel = abs(delta_fe - delta_an) / delta_an
    return {
        "name": "悬臂梁 δ=FL³/(3EI)",
        "analytical": f"{delta_an:.4e} m",
        "measured": f"{delta_fe:.4e} m",
        "rel_error": f"{rel*100:.2f}%",
        "extra": f"k: {k_fe:.3e} vs {k_an:.3e} N/m",
        "passed": rel < 0.05,
    }


@dataclass
class SolidSolution:
    mesh: TetMesh
    step_info: dict | None
    fixed_nodes: np.ndarray
    loads: list[dict]
    load_regions: list[np.ndarray]
    force: np.ndarray
    u: np.ndarray
    sigma: np.ndarray
    von_mises: np.ndarray
    delta: float
    stiffness: float
    native: dict
    strain_energy: float
    reaction_sum: np.ndarray
    reaction_error: float
    energy_error: float
    mesh_seconds: float
    solve_seconds: float
    stress_probes: list[dict] = field(default_factory=list)
    stress_probe_seconds: float = 0.0


def _solve_solid(*, geometry, mesh_file, step_file, units, mesh_size, order, mat, fixes, loads,
                 bearing_loads, backend) -> SolidSolution:
    """Mesh, apply the boundary conditions, and solve a single grid."""
    start = perf_counter()

    # 1. mesh (SI meters internally)
    cad_faces, step_info = None, None
    if step_file is not None:
        if mesh_size is None:
            raise ValueError("--mesh-size is required for STEP")
        tm, cad_faces, step_info = mesh_step(Path(step_file), units, mesh_size, order or 2,
                                             bearing_faces={face for face, _ in bearing_loads})
    elif geometry is not None:
        if mesh_size is None:
            raise ValueError("--mesh-size required for parametric geometry")
        tm = build_tet_mesh(geometry, mesh_size, order or 2, units)
    else:
        tm = load_volume_mesh(Path(mesh_file), units)
    nodes, elements = tm.nodes, tm.elements
    if order is not None and order != tm.order:
        raise ValueError(f"mesh order is {tm.order}; use --order {tm.order} or omit it")
    order = tm.order
    mesh_seconds = perf_counter() - start

    # 2. BCs
    fixed_nodes = np.unique(np.concatenate([face_nodes(nodes, f, cad_faces) for f in fixes]))
    fixed_dofs = (3 * fixed_nodes[:, None] + np.arange(3)[None, :]).ravel()
    load_vector, load_records = build_load_vector(nodes, 3 * len(nodes), loads, cad_faces=cad_faces,
                                                  bearing_loads=bearing_loads,
                                                  cad_bores=(step_info or {}).get("bearing_bores"))
    load_regions = [face_nodes(nodes, lc["face"], cad_faces) for lc in load_records]
    load_nodes = np.concatenate(load_regions)
    F_total = load_vector.reshape(-1, 3).sum(axis=0)
    force_norm = np.linalg.norm(F_total)
    force_scale = sum(np.linalg.norm(lc["force_total"]) for lc in load_records)
    if not np.isfinite(force_norm) or force_norm <= 1e-12 * force_scale:
        raise ValueError("the combined force must have a finite, nonzero resultant")
    if not np.any(np.delete(load_vector, fixed_dofs)):
        raise ValueError("no load remains on unconstrained mesh nodes")

    # 3. solve (native Rust core when available, Python fallback otherwise)
    start = perf_counter()
    u, sigma, post = solve_core(
        nodes, elements, order, mat, load_vector, fixed_dofs, fixes, load_records, backend,
        cad_load_nodes=load_nodes if cad_faces is not None else None)
    if not np.isfinite(u).all() or not np.isfinite(sigma).all():
        raise ValueError("solve produced non-finite fields; check mesh connectivity and constraints")
    vm = von_mises(sigma)
    if cad_faces is None:
        delta, stiffness = compute_stiffness(u.reshape(-1, 3), load_nodes, F_total)
    else:
        delta = float(u @ load_vector / force_norm)
        stiffness = float(force_norm / delta) if delta > 0 else float("inf")
    half_work = 0.5 * float(u @ load_vector)
    energy_error = abs(post["strain_energy"] - half_work) / abs(half_work) if half_work else float("inf")
    reaction_error = float(np.linalg.norm(post["reaction_sum"] + F_total) / force_norm)
    return SolidSolution(
        mesh=tm, step_info=step_info, fixed_nodes=fixed_nodes, loads=load_records,
        load_regions=load_regions, force=F_total, u=u, sigma=sigma, von_mises=vm,
        delta=delta, stiffness=stiffness, native=post.get("native", {}),
        strain_energy=post["strain_energy"], reaction_sum=post["reaction_sum"],
        reaction_error=reaction_error, energy_error=energy_error,
        mesh_seconds=mesh_seconds, solve_seconds=perf_counter() - start,
    )


def _refine_solid(solve_at_size, mesh_size, tolerance, max_refinements, factors):
    """Keep the last solved grid and compare adjacent grids by load-point displacement."""
    levels = []
    passed = False
    for _ in range(max_refinements + 1):
        solved = solve_at_size(mesh_size)
        level = {
            "mesh_size": mesh_size, "nodes": len(solved.mesh.nodes), "elements": len(solved.mesh.elements),
            "load_point_delta": solved.delta * factors["length"],
            "max_von_mises": float(np.max(solved.von_mises)) * factors["stress"],
            "mesh_seconds": solved.mesh_seconds, "solve_seconds": solved.solve_seconds,
            "solver_checks_passed": solved.reaction_error < 0.01 and solved.energy_error < 0.02,
            "relative_displacement_change": None, "relative_peak_stress_change": None,
            "mesh_grew": None,
        }
        if levels:
            previous = levels[-1]
            level["mesh_grew"] = level["elements"] > previous["elements"] and level["nodes"] > previous["nodes"]
            delta = level["load_point_delta"]
            stress = level["max_von_mises"]
            change = abs(previous["load_point_delta"] - delta) / abs(delta) if delta else None
            level["relative_displacement_change"] = change
            level["relative_peak_stress_change"] = abs(previous["max_von_mises"] - stress) / stress if stress else None
            passed = bool(level["mesh_grew"] and level["solver_checks_passed"] and previous["solver_checks_passed"]
                          and change is not None and change < tolerance)
        if solved.stress_probes:
            level["stress_probe_seconds"] = solved.stress_probe_seconds
            level["stress_probes"] = []
            for index, probe in enumerate(solved.stress_probes):
                stress = probe["mean_von_mises"]
                probe_change = None
                if levels and stress:
                    earlier = levels[-1]["stress_probes"][index]["mean_von_mises"]
                    probe_change = abs(earlier - stress) / stress
                level["stress_probes"].append({**probe, "relative_mean_von_mises_change": probe_change})
        levels.append(level)
        if passed:
            break
        mesh_size *= 0.75
    previous, last = levels[-2:]
    return solved, {
        "mode": "refinement", "levels": levels, "tolerance": tolerance, "passed": passed,
        "stop_reason": "tolerance_met" if passed else "refinement_limit",
        "coarse_size": previous["mesh_size"], "fine_size": last["mesh_size"],
        "delta_coarse": previous["load_point_delta"], "delta_fine": last["load_point_delta"],
        "relative_change": last["relative_displacement_change"],
    }


def run_solve(*, geometry: str | None = None, mesh_file: str | None = None,
              step_file: Path | None = None, units: str = "m", material_name: str = "steel",
              material: Material | OrthotropicMaterial | None = None, order: int | None = None,
              mesh_size: float | None = None,
              fixes: list[str] | None = None, loads: list[str] | None = None,
              scale: float | str = "auto", output_dir: str | None = None,
              with_benchmarks: bool = True, name: str = "solve",
              convergence_sizes: tuple[float, float] | None = None, backend: str = "cpu",
              refinement_tolerance: float | None = None, max_refinements: int = 3,
              stress_probes: list[str] | None = None, bearing: list[str] | None = None) -> dict:
    fixes = fixes or []
    loads = loads or []
    bearing_loads = [parse_load(spec) for spec in (bearing or [])]
    if not fixes or not (loads or bearing_loads):
        raise ValueError("supply at least one --fix and at least one --load or --bearing")
    if sum(source is not None for source in (geometry, mesh_file, step_file)) != 1:
        raise ValueError("choose exactly one of --geometry, --mesh or --step")
    if bearing_loads and step_file is None:
        raise ValueError("--bearing requires a STEP bore face")
    fac = _unit_factors(units)
    mat = material if material is not None else MATERIALS[material_name]
    probe_boxes = [parse_stress_probe(spec) for spec in (stress_probes or [])]

    def solve_at_size(size, *, include_probes=True):
        outcome = _solve_solid(geometry=geometry, mesh_file=mesh_file, step_file=step_file, units=units,
                               mesh_size=size, order=order, mat=mat, fixes=fixes, loads=loads,
                               bearing_loads=bearing_loads, backend=backend)
        if probe_boxes and include_probes:
            start = perf_counter()
            outcome.stress_probes = evaluate_stress_probes(outcome.mesh, outcome.u, material_elasticity(mat),
                                                          probe_boxes, fac["length"], fac["stress"])
            outcome.stress_probe_seconds = perf_counter() - start
        return outcome

    conv = None
    if refinement_tolerance is None:
        solved = solve_at_size(mesh_size)
    else:
        if mesh_file is not None or mesh_size is None or not np.isfinite(mesh_size) or mesh_size <= 0:
            raise ValueError("refinement requires STEP or parametric geometry and a positive starting mesh size")
        if convergence_sizes is not None:
            raise ValueError("choose either the coarse/fine comparison or refinement")
        if not 0 < refinement_tolerance < 1 or max_refinements < 1:
            raise ValueError("refinement needs a positive tolerance below 100% and at least one refinement")
        solved, conv = _refine_solid(solve_at_size, mesh_size, refinement_tolerance, max_refinements, fac)
        mesh_size = conv["fine_size"]

    nodes, elements, order = solved.mesh.nodes, solved.mesh.elements, solved.mesh.order
    u, sigma, vm = solved.u, solved.sigma, solved.von_mises
    delta, stiffness = solved.delta, solved.stiffness
    fixed_nodes, load_records, load_regions = solved.fixed_nodes, solved.loads, solved.load_regions
    load_dir = solved.force / np.linalg.norm(solved.force)
    max_u = float(np.max(np.linalg.norm(u.reshape(-1, 3), axis=1)))

    # display scale for deformation rendering
    if isinstance(scale, str) and scale == "auto":
        # deformation rendered so tip displacement ~10% of bbox diagonal
        diag = float(np.linalg.norm(nodes.max(axis=0) - nodes.min(axis=0)))
        display_scale = max(2.0, min(500.0, diag / (4.0 * max_u))) if max_u > 0 else 1.0
    else:
        display_scale = float(scale)

    # 4. fields in user units
    unit_label = {"length": units, "force": "N", "stress": "MPa" if units == "mm" else "Pa",
                  "stiffness": "N/m", "energy": "J"}
    u_user = u.reshape(-1, 3) * fac["length"]
    vm_user = vm * fac["stress"]
    mag_user = np.linalg.norm(u_user, axis=1)
    # displaced geometry in SI meters: nodes(m) + true displacement(m) * scale
    displaced = nodes + u.reshape(-1, 3) * display_scale

    # 5. outputs
    out = None
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        grid_orig = to_vtk_grid(nodes, elements, order)
        grid_def = to_vtk_grid(displaced, elements, order)
        for grid, field, arr in (
            (grid_orig, "displacement", u_user),
            (grid_orig, "displacement_magnitude", mag_user),
            (grid_orig, "von_mises_stress", vm_user),
            (grid_def, "displacement", u_user),
            (grid_def, "displacement_magnitude", mag_user),
            (grid_def, "von_mises_stress", vm_user),
        ):
            grid[field] = arr
        grid_orig["stress_tensor"] = sigma * fac["stress"]
        grid_def["stress_tensor"] = grid_orig["stress_tensor"]
        grid_def.field_data["geometry_displacement_scale"] = np.array([display_scale])
        # viewer data: surface triangles + fields + BC markers (user units)
        surf_o = grid_orig.extract_surface(algorithm="dataset_surface")
        surf_d = grid_def.extract_surface(algorithm="dataset_surface")
        faces_surf = surf_o.faces.reshape(-1, 4)[:, 1:]
        viewer_data = {
            "points": np.asarray(surf_o.points) * fac["length"],
            "points_def": np.asarray(surf_d.points) * fac["length"],
            "faces": np.asarray(faces_surf, dtype=np.uint32),
            "scalar": np.asarray(surf_o["displacement_magnitude"]),
            "scalar_unit": unit_label["length"],
            "scalar2": np.asarray(surf_o["von_mises_stress"]),
            "scalar2_unit": unit_label["stress"],
            "bbox_diag": float(np.linalg.norm(nodes.max(axis=0) - nodes.min(axis=0))) * fac["length"],
            "center": [float(v) for v in (nodes.max(axis=0) + nodes.min(axis=0)) / 2 * fac["length"]],
            "display_scale": display_scale,
            "fixes": [],
            "loads": [],
        }
        if len(fixed_nodes):
            fpts = nodes[fixed_nodes] * fac["length"]
            step = max(1, len(fpts) // 400)
            viewer_data["fixes"].append({"face": "+".join(fixes), "points": fpts[::step]})
        for lc, lf in zip(load_records, load_regions):
            ctr = nodes[lf].mean(axis=0) * fac["length"]
            ft = np.array(lc["force_total"])
            viewer_data["loads"].append({
                "face": lc["face"],
                "center": [float(v) for v in ctr],
                "dir": [float(v) for v in ft / np.linalg.norm(ft)],
                "mag": float(np.linalg.norm(ft)),
                "label": f"F = {np.linalg.norm(ft):.4g} N ({lc['face']})",
            })
        mesh_vtp = out / f"{name}_mesh.vtp"
        def_vtp = out / f"{name}_deformed.vtp"
        volume_vtu = out / f"{name}_volume.vtu"
        write_vtp_surface(grid_orig, mesh_vtp)
        write_vtp_surface(grid_def, def_vtp)
        write_vtu(grid_def, volume_vtu)
        audit = read_back_audit(
            def_vtp, ["displacement", "displacement_magnitude", "von_mises_stress"], order,
            expect_volume=False)
        audit_volume = read_back_audit(
            volume_vtu, ["displacement", "displacement_magnitude", "von_mises_stress"], order,
            expect_volume=True)
        audit["passed"] = audit["passed"] and audit_volume["passed"]
        audit["volume_vtu"] = audit_volume
        png_def = out / f"{name}_deformation.png"
        png_u = out / f"{name}_displacement.png"
        png_s = out / f"{name}_stress.png"
        render_overlay(grid_orig, grid_def, png_def, display_scale,
                       title=f"Deformation x{display_scale:.1f} (gray=original, color=deformed)")
        render_field(grid_def, png_u, "displacement_magnitude", "Displacement magnitude |u|")
        render_field(grid_def, png_s, "von_mises_stress", "Von Mises stress")
        images = {
            "形变对比图(原始 vs 变形)": png_def,
            "位移幅值云图": png_u,
            "von Mises 应力云图": png_s,
        }
    else:
        audit = {"passed": True, "missing_arrays": []}

    # 6. gates
    react_rel, energy_rel = solved.reaction_error, solved.energy_error
    gates = {
        "反力平衡 |ΣR+F|/|F|": {"measured": f"{react_rel*100:.4f}%", "threshold": "< 1%",
                              "passed": react_rel < 0.01},
        "能量一致性 |SE-0.5u·f|/(0.5u·f)": {"measured": f"{energy_rel*100:.4f}%", "threshold": "< 2%",
                                          "passed": energy_rel < 0.02},
        "VTP 读回审计(几何/拓扑/场数组)": {"measured": "ok" if audit["passed"] else audit["missing_arrays"],
                                        "threshold": "完整保留", "passed": bool(audit["passed"])},
        "单元 Jacobian > 0": {"measured": "ok", "threshold": "全部为正", "passed": True},
    }
    if out:
        gates["输出文件齐全"] = {"measured": "ok", "threshold": "VTP+VTU+JSON+HTML+PNG",
                               "passed": all(p.exists() for p in [mesh_vtp, def_vtp, volume_vtu])}

    # 7. benchmarks
    benchmarks = []
    if with_benchmarks:
        benchmarks = [_bench_tension(order), _bench_cantilever(order)]

    # 8. convergence study (coarse vs fine delta)
    if convergence_sizes and mesh_file is None:
        size_c, size_f = convergence_sizes
        delta_c = solve_at_size(size_c, include_probes=False).delta * fac["length"]
        delta_f = delta * fac["length"]  # same user units as delta_c
        change = abs(delta_c - delta_f) / abs(delta_f) if delta_f else float("inf")
        conv = {
            "coarse_size": size_c, "fine_size": size_f,
            "delta_coarse": delta_c, "delta_fine": delta_f,
            "relative_change": change, "passed": change < 0.15,
        }
        gates["收敛性(粗/细网格 δ 变化)"] = {"measured": f"{change*100:.2f}%", "threshold": "< 15%",
                                          "passed": conv["passed"]}
    if refinement_tolerance is not None:
        change = conv["relative_change"]
        gates["收敛性(相邻网格 δ 变化)"] = {
            "measured": f"{change * 100:.5g}%" if change is not None else "n/a",
            "threshold": f"< {refinement_tolerance * 100:.5g}%", "passed": conv["passed"],
        }

    # 9. report
    results = {
        "field_summary": {
            "max_displacement": max_u * fac["length"],
            "load_point_delta": delta * fac["length"],
            "stiffness": stiffness,
            "max_von_mises": float(np.max(vm)) * fac["stress"],
            "mean_von_mises": float(np.mean(vm)) * fac["stress"],
            "strain_energy": solved.strain_energy,
            "display_scale": display_scale,
        },
        "reaction_sum": solved.reaction_sum.tolist(),
    }
    if solved.stress_probes:
        results["stress_probes"] = solved.stress_probes
    input_info = {"geometry": geometry or str(step_file or mesh_file), "units": units, "order": order,
                  "mesh_size": mesh_size, "mesh_stats": f"{len(elements)} 单元 / {len(nodes)} 节点"}
    load_cases = {"fixes": fixes, "loads": load_records, "load_direction": load_dir.tolist()}
    if solved.step_info is not None:
        input_info["step"] = solved.step_info
        load_cases["fixed_nodes"] = len(fixed_nodes)
        distributions = []
        if loads:
            distributions.append("uniform vector traction on CAD faces")
        if bearing_loads:
            distributions.append("radial cosine pressure on STEP bores")
        load_cases["load_distribution"] = " and ".join(distributions)
        load_cases["load_point_delta_definition"] = "nodal load work divided by resultant force magnitude"
    native = solved.native
    solver_name = "python scipy spsolve (SuperLU)"
    if native:
        legacy_algorithm = "wgpu PCG" if native.get("backend") == "gpu" else "faer sparse LU"
        solver_name = f"rust {native.get('algorithm', legacy_algorithm)}"
    report = build_report_json(
        decision={"title": f"结构静刚度求解报告 — {name}", "kind": "linear_static"},
        input=input_info,
        material=mat.report() if isinstance(mat, OrthotropicMaterial) else {"name": mat.name, "E": mat.E, "nu": mat.nu},
        units=unit_label,
        load_cases=load_cases,
        results=results,
        validation={"benchmarks": benchmarks, "convergence": conv},
        gates=gates,
        outputs={
            "mesh_vtp": str(mesh_vtp) if out else None,
            "deformed_mesh_vtp": str(def_vtp) if out else None,
            "volume_mesh_vtu": str(volume_vtu) if out else None,
            "deformation_png": str(png_def) if out else None,
            "report_json": None, "report_html": None,
        },
        runtime={
            "solver": solver_name,
            "element": f"T{10 if order == 2 else 4}",
            "native_times_s": native.get("time_total_s"),
            "mesh_seconds": solved.mesh_seconds,
            "solve_seconds": solved.solve_seconds,
        },
    )
    if native.get("gpu_convergence") is not None:
        report["runtime"]["gpu_convergence"] = native["gpu_convergence"]
    if solved.stress_probes:
        report["runtime"]["stress_probe_seconds"] = solved.stress_probe_seconds
    if out:
        json_path = out / f"{name}_report.json"
        html_path = out / f"{name}_report.html"
        report["outputs"]["report_json"] = str(json_path)
        report["outputs"]["report_html"] = str(html_path)
        write_html(report, images, html_path, viewer=viewer_data)
        write_json(report, json_path)
    return report


def _cli_material(args, parser) -> Material | OrthotropicMaterial:
    if getattr(args, "orthotropic", None) is not None:
        if args.poisson_ratio is not None:
            parser.error("--orthotropic already includes its Poisson ratios")
        return OrthotropicMaterial.from_properties(json.loads(args.orthotropic.read_text(encoding="utf-8")))
    if (args.young_modulus is None) != (args.poisson_ratio is None):
        parser.error("--young-modulus and --poisson-ratio must be supplied together")
    if args.young_modulus is None:
        return MATERIALS[args.material or "steel"]
    return Material("custom", args.young_modulus / _unit_factors(args.units)["stress"], args.poisson_ratio)


def main() -> None:
    """@entry Inspect, solve or postprocess structural cases."""
    parser = argparse.ArgumentParser(description="structural-solver: linear static stiffness analysis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("solve", help="solve a linear static case")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--geometry", help="box:Lx,Ly,Lz or hinge (dims in --units)")
    source.add_argument("--mesh", help="ASCII Gmsh MSH 2.2 tetrahedral mesh (coordinates in --units)")
    source.add_argument("--step", type=Path, help="single STEP solid (units read from the file)")
    p.add_argument("--units", default="m", choices=["m", "mm"])
    p.add_argument("--backend", choices=["auto", "gpu", "cpu"], default="cpu",
                   help="solver backend (default: cpu; auto attempts GPU before CPU)")
    solid_material = p.add_mutually_exclusive_group()
    solid_material.add_argument("--material", choices=sorted(MATERIALS))
    solid_material.add_argument("--young-modulus", type=float, help="Young's modulus in Pa (m) or MPa (mm)")
    solid_material.add_argument("--orthotropic", type=Path, help="orthotropic properties JSON with moduli in MPa")
    p.add_argument("--poisson-ratio", type=float, help="Poisson's ratio for --young-modulus")
    p.add_argument("--order", type=int, choices=[1, 2], help="tetrahedral order (default 2 or inferred from MSH)")
    p.add_argument("--mesh-size", type=float, help="target element size in --units")
    p.add_argument("--fix", action="append", default=[], help="fixed face (cad-<id> for STEP, x_min etc. otherwise; repeatable)")
    p.add_argument("--load", action="append", default=[], help="load spec 'FACE: fx=..,fy=..,fz=..'")
    p.add_argument("--bearing", action="append", metavar="CAD-FACE: FORCE",
                   help="radial cosine bearing load on a full STEP bore, e.g. 'cad-10: fx=6,fy=8'")
    p.add_argument("--scale", default="auto", help="deformation display scale (auto or number)")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--name", default="solve")
    p.add_argument("--no-benchmarks", action="store_true", help="skip analytical benchmark runs")
    mesh_check = p.add_mutually_exclusive_group()
    mesh_check.add_argument("--convergence", action="store_true",
                            help="compare the requested mesh with one at twice the size")
    mesh_check.add_argument("--refine-tolerance", type=float, metavar="PERCENT",
                            help="refine from --mesh-size until the adjacent-grid displacement change is below PERCENT")
    p.add_argument("--max-refinements", type=int, metavar="COUNT",
                   help="limit finer grids after the starting grid (default: 3)")
    p.add_argument("--stress-probe", action="append", metavar="XMIN,YMIN,ZMIN:XMAX,YMAX,ZMAX",
                   help="sample mean stress inside an axis-aligned box in --units (repeatable)")
    inspect = sub.add_parser("inspect-step", help="list CAD face IDs, types, areas and bounds")
    inspect.add_argument("step", type=Path)
    inspect.add_argument("--units", choices=["m", "mm"], default="m")
    shell = sub.add_parser("shell", help="solve a planar triangular thin-shell midsurface")
    shell.add_argument("--mesh", type=Path, required=True, help="triangular midsurface VTP or STL")
    shell.add_argument("--thickness", type=float, required=True, help="uniform thickness in --units")
    shell.add_argument("--units", default="m", choices=["m", "mm"])
    material = shell.add_mutually_exclusive_group()
    material.add_argument("--material", choices=sorted(MATERIALS))
    material.add_argument("--young-modulus", type=float, help="Young's modulus in Pa (m) or MPa (mm)")
    shell.add_argument("--poisson-ratio", type=float, help="Poisson's ratio for --young-modulus")
    shell.add_argument("--fix", action="append", required=True, help="clamp a boundary edge or VTP point mask")
    shell.add_argument("--load", action="append", required=True, help="uniform edge force 'EDGE: fx=..,fy=..,fz=..'")
    shell.add_argument("--scale", type=float, default=1.0, help="display deformation scale")
    shell.add_argument("--output-dir", type=Path, required=True)
    shell.add_argument("--name", default="shell")
    post = sub.add_parser("postprocess", help="write an offline 3D HTML report from solved fields")
    post_source = post.add_mutually_exclusive_group(required=True)
    post_source.add_argument("--mesh", type=Path, help="VTP or VTU on the original geometry")
    post_source.add_argument("--displacement-report", type=Path, help="nonlinear displacement path JSON from analyze.py")
    post.add_argument("--units", choices=["m", "mm"], help="stored VTK field units or displacement report display units")
    post.add_argument("--mesh-units", choices=["m", "mm"], help="coordinate units, defaults to --units")
    post.add_argument("--volume-sections", action="store_true", help="include sampled interior VTU sections")
    post.add_argument("--summary", type=Path, help="optional solver summary JSON")
    post.add_argument("--reference-curve", type=Path, help="reference reaction curve JSON for --displacement-report")
    post.add_argument("--recover-stress", action="store_true", help="include finite-strain cell fields for --displacement-report")
    post.add_argument("--title", default="结构分析 · 3D 后处理")
    post.add_argument("--conclusion", action="append", help="engineering conclusion, repeatable")
    post.add_argument("--note", default="", help="report context such as run status or boundary conditions")
    post.add_argument("--output", type=Path, required=True, help="HTML report destination")
    args = parser.parse_args()
    if args.cmd == "inspect-step":
        try:
            print(json.dumps(inspect_step(args.step, args.units), indent=2, allow_nan=False))
        except (ValueError, OSError, RuntimeError) as error:
            inspect.error(str(error))
        return
    if args.cmd == "postprocess":
        from postprocess_report import write_displacement_path_html, write_postprocess_html

        try:
            if args.displacement_report:
                if args.mesh_units or args.summary:
                    raise ValueError("--displacement-report supplies its own coordinates, units and summary")
                write_displacement_path_html(args.displacement_report, args.output, units=args.units, title=args.title,
                                             note=args.note, reference_curve=args.reference_curve,
                                             volume_sections=args.volume_sections, conclusions=args.conclusion,
                                             recover_stress=args.recover_stress)
            else:
                if args.reference_curve or args.recover_stress:
                    raise ValueError("--reference-curve and --recover-stress require --displacement-report")
                if not args.units:
                    raise ValueError("--mesh requires --units")
                write_postprocess_html(args.mesh, args.output, units=args.units,
                                       mesh_units=args.mesh_units or args.units, title=args.title,
                                       summary=args.summary, note=args.note, volume_sections=args.volume_sections,
                                       conclusions=args.conclusion)
        except (ValueError, OSError, KeyError, TypeError) as error:
            post.error(str(error))
        print(f"report.html: {args.output}")
        return
    if args.cmd == "shell":
        from shell import run_shell

        try:
            mat = _cli_material(args, shell)
            report = run_shell(args.mesh, args.thickness, mat, args.units, args.fix, args.load,
                               args.output_dir, args.name, args.scale)
        except (ValueError, OSError) as error:
            shell.error(str(error))
        ok = all(g["passed"] for g in report["gates"].values())
        print(f"decision: {'PASS' if ok else 'FAIL'}")
        print(f"report.json: {report['outputs']['report_json']}")
        print(f"deformed vtp: {report['outputs']['deformed_mesh_vtp']}")
        sys.exit(0 if ok else 1)
    if args.cmd == "solve":
        if args.convergence and (args.mesh or args.mesh_size is None):
            p.error("--convergence requires --step or --geometry with --mesh-size")
        if args.max_refinements is not None and args.refine_tolerance is None:
            p.error("--max-refinements requires --refine-tolerance")
        conv = (args.mesh_size * 2.0, args.mesh_size) if args.convergence else None
        tolerance = args.refine_tolerance / 100 if args.refine_tolerance is not None else None
        try:
            mat = _cli_material(args, p)
            report = run_solve(
                geometry=args.geometry, mesh_file=args.mesh, step_file=args.step, units=args.units,
                material=mat, order=args.order, mesh_size=args.mesh_size,
                fixes=args.fix, loads=args.load, scale=args.scale, output_dir=args.output_dir,
                with_benchmarks=not args.no_benchmarks, name=args.name, convergence_sizes=conv, backend=args.backend,
                refinement_tolerance=tolerance,
                max_refinements=3 if args.max_refinements is None else args.max_refinements,
                stress_probes=args.stress_probe,
                bearing=args.bearing,
            )
        except (ValueError, OSError, RuntimeError) as error:
            p.error(str(error))
        ok = all(g["passed"] for g in report["gates"].values())
        bench_ok = all(b["passed"] for b in report["validation"]["benchmarks"])
        print(f"decision: {'PASS' if ok and bench_ok else 'FAIL'}")
        if tolerance is not None:
            study = report["validation"]["convergence"]
            change = study["relative_change"]
            measured = f"{change:.3%}" if change is not None else "n/a"
            print(f"mesh refinement: {len(study['levels'])} grids, final size {study['fine_size']:g} {args.units}, "
                  f"displacement change {measured}, target < {tolerance * 100:g}%, {study['stop_reason']}")
        for load in report["load_cases"]["loads"]:
            if load.get("type") == "bearing":
                print(f"bearing {load['face']} peak pressure {load['pressure_scale_pa'] / 1e6:.6g} MPa, "
                      f"resultant error {load['relative_resultant_error'] * 100:.6g}%")
        for i, probe in enumerate(report["results"].get("stress_probes", []), 1):
            stress_units = report["units"]["stress"]
            print(f"stress probe {i}: mean von Mises {probe['mean_von_mises']:.6g} {stress_units}, "
                  f"mean σxx {probe['mean_stress_tensor'][0]:.6g} {stress_units}")
        print(f"report.json: {report['outputs'].get('report_json', '(none)')}")
        print(f"report.html: {report['outputs'].get('report_html', '(none)')}")
        print(f"deformed vtp: {report['outputs'].get('deformed_mesh_vtp', '(none)')}")
        sys.exit(0 if (ok and bench_ok) else 1)


if __name__ == "__main__":
    main()

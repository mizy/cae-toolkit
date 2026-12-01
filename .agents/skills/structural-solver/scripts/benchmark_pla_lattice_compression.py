#!/usr/bin/env python3
"""Check Tapia PLA lattice compression and transfer the elastic scale across load modes."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import trimesh

from assembly import assemble, elasticity_D
from benchmark_lattice_fixture_compliance import score
from benchmark_pla_lattice_transfer import DATASET, FORCE_BALANCE_LIMIT, POISSON_RATIO, loading_branch, loading_slope, mesh_lattice
from benchmark_print import measure_native
from export_web_case import _solve_prescribed_cases
from mesh_tet import write_msh22
from native_solver import NATIVE_BIN
from prepare_pla_compression_data import finite_number


SHAPES = ("Cubic", "BCC", "ARA")
FORCE_WINDOWS = ((250., 400.), (400., 600.), (600., 800.))
SHORTENING_MM = .1


def read_compression(path, *, force_stations_n=None):
    from openpyxl import load_workbook

    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        table = workbook["Results"].iter_rows(max_col=19, values_only=True)
        labels, units = next(table), next(table)
        if (labels[7] != "Pmax" or labels[15:19] != ("l", "b", "t", "A")
                or units[7] != "N" or units[15:19] != ("mm", "mm", "mm", "mm²")):
            raise ValueError(f"unexpected compression results table in {path.name}")
        results = []
        for row in table:
            name = row[0]
            if not isinstance(name, str) or not name.startswith("EC ") or not name[-1].isdigit():
                continue
            data = workbook[name].iter_rows(min_row=2, min_col=3, max_col=4, values_only=True)
            if (next(data), next(data)) != (("Deformation", "Standard force"), ("mm", "N")):
                raise ValueError(f"unexpected compression channels for {name}")
            travel, force = np.array([r for r in data if all(finite_number(v) for v in r)]).T
            peak = float(force.max())
            if not np.isclose(peak, row[7], rtol=1e-7):
                raise ValueError(f"raw compression and reported peak differ for {name}")
            fits = {f"{lo:g}–{hi:g} N": loading_slope(travel, force, (lo / peak, hi / peak))
                    for lo, hi in FORCE_WINDOWS}
            fits["15–30% peak"] = loading_slope(travel, force, (.15, .30))
            sample = {"id": name, "dimensions_mm": row[15:18], "recorded_peak_n": peak, "fits": fits}
            if force_stations_n is not None:
                forces, positions = loading_branch(travel, force)
                if np.min(force_stations_n) < forces[0] or np.max(force_stations_n) > forces[-1]:
                    raise ValueError(f"the loading branch for {name} does not span the requested force stations")
                sample["deformation_mm"] = np.interp(force_stations_n, forces, positions).tolist()
            results.append(sample)
        if len(results) != 6:
            raise ValueError(f"expected six measured compression runs in {path.name}")
        parameters = {row[0]: [item for item in row[1:] if item is not None]
                      for row in workbook["Parameters"].values if isinstance(row[0], str)}
        return {"source_sha256": sha256(path.read_bytes()).hexdigest(), "samples": results, "parameters": parameters}
    finally:
        workbook.close()


def audit_surface(path, specimen_sizes):
    from mesh_metrics import edge_topology
    from source_projected_validation import exact_self_intersection_report

    surface = trimesh.load_mesh(path, process=True)
    incidence, _ = edge_topology(surface.faces)
    intersections = exact_self_intersection_report(surface.vertices, surface.faces)
    axis = int(np.argmin(surface.extents))
    transverse = [i for i in range(3) if i != axis]
    if not np.allclose(surface.extents[transverse + [axis]], np.median(specimen_sizes, axis=0), rtol=.002, atol=0.):
        raise ValueError(f"the geometry box disagrees with the measured specimen dimensions for {path.name}")
    area = surface.extents[transverse].prod()
    bearing = [
        float(surface.area_faces[np.all(np.isclose(surface.triangles[..., axis], limit, atol=1e-5, rtol=0.), axis=1)].sum())
        for limit in surface.bounds[:, axis]
    ]
    valid = (surface.is_volume and len(surface.split()) == 1 and intersections["passed"]
             and not any(incidence[key] for key in ("non_manifold_edges", "non_manifold_vertices", "boundary_edges"))
             and np.allclose(bearing, area, rtol=1e-5, atol=0.))
    return {
        "valid_for_solid_solve": bool(valid), "axis": axis, "extents_mm": surface.extents.tolist(),
        "source_sha256": sha256(path.read_bytes()).hexdigest(), "signed_triangle_volume_mm3": float(surface.volume),
        "end_surface_areas_mm2": bearing, "edge_topology": incidence, "self_intersection": intersections,
    }


def platen_conditions(nodes, axis, *, stick):
    """Constrain normal movement and add the three in-plane rigid-body anchors."""
    height = nodes[:, axis]
    bottom = np.flatnonzero(np.isclose(height, height.min(), atol=1e-9, rtol=0.))
    top = np.flatnonzero(np.isclose(height, height.max(), atol=1e-9, rtol=0.))
    if len(bottom) < 3 or len(top) < 3 or np.intersect1d(bottom, top).size:
        raise ValueError("the two platen faces must be distinct and fully meshed")
    ends = np.r_[bottom, top]
    if stick:
        return bottom, top, (3 * ends[:, None] + np.arange(3)).ravel()
    a, b = [i for i in range(3) if i != axis]
    first, second = bottom[np.argmin(nodes[bottom, a])], bottom[np.argmax(nodes[bottom, a])]
    if first == second:
        raise ValueError("cannot fix the in-plane rigid rotation")
    return bottom, top, np.r_[3 * ends + axis, 3 * first + a, 3 * first + b, 3 * second + b]


def solve_grid(path, source, modulus, level, *, solver="prepared"):
    start = perf_counter()
    mesh, quality = mesh_lattice(path, source["signed_triangle_volume_mm3"], refinement=level)
    mesh_time = perf_counter() - start
    solve = solve_native_platen_mesh if solver == "native" else solve_platen_mesh
    return {"refinement": level, "nodes": len(mesh.nodes), "elements": len(mesh.elements),
            "quality": quality, "meshing_seconds": mesh_time, **solve(mesh, source["axis"], modulus)}


def platen_response(nodal_force, doubled_energy, axis, bottom, top, fixed):
    compression = -float(nodal_force[3 * top + axis].sum())
    if not np.isfinite(compression) or compression <= 0.:
        raise ValueError("the upper platen must exert a finite compressive reaction")
    imbalance = np.linalg.norm(np.bincount(fixed % 3, weights=nodal_force[fixed], minlength=3)) / compression
    energy_error = abs(doubled_energy / (compression * SHORTENING_MM / 1000.) - 1.)
    if not np.isfinite(imbalance + energy_error) or max(imbalance, energy_error) > FORCE_BALANCE_LIMIT:
        raise ValueError("compression reactions must balance and match the elastic strain energy")
    return {"stiffness_n_per_mm": compression / SHORTENING_MM,
            "upper_reaction_n": compression, "lower_reaction_n": float(nodal_force[3 * bottom + axis].sum()),
            "force_imbalance": float(imbalance), "energy_work_error": energy_error,
            "strain_energy_j": .5 * doubled_energy}


def check_platen_pair(tests):
    if tests["sliding"]["stiffness_n_per_mm"] > tests["sticking"]["stiffness_n_per_mm"] * (1. + 1e-8):
        raise ValueError("adding lateral platen constraints reduced the compression stiffness")


def solve_platen_mesh(mesh, axis, modulus, *, displacement_output=None):
    wall_start = perf_counter()
    stiffness, _ = assemble(mesh.nodes, mesh.elements, elasticity_D(modulus * 1e6, POISSON_RATIO), 2)
    assembly_time = perf_counter() - wall_start
    tests = {}
    for name, stick in (("sliding", False), ("sticking", True)):
        bottom, top, fixed = platen_conditions(mesh.nodes, axis, stick=stick)
        prescribed = np.zeros((1, stiffness.shape[0]))
        prescribed[0, 3 * top + axis] = -SHORTENING_MM / 1000.
        start = perf_counter()
        fields, errors, solver, nnz = _solve_prescribed_cases(
            stiffness, np.zeros_like(prescribed), prescribed, np.sort(fixed),
        )
        elapsed = perf_counter() - start
        u = fields[0]
        nodal_force = stiffness @ u
        response = platen_response(nodal_force, float(u @ nodal_force), axis, bottom, top, fixed)
        tests[name] = {**response, "solve_wall_seconds": elapsed, "solver": solver, "free_nnz": nnz,
                       "relative_free_residual": float(errors[0])}
        if displacement_output is not None:
            displacement_output[name] = u
    check_platen_pair(tests)
    return {"assembly_seconds": assembly_time, "wall_seconds": perf_counter() - wall_start, "conditions": tests}


def solve_native_platen_mesh(mesh, axis, modulus, *, displacement_output=None):
    """Assemble and solve each checked platen condition inside the native CPU binary."""
    if not NATIVE_BIN.is_file():
        raise RuntimeError("build the native CPU solver before selecting the native platen path")
    wall_start = perf_counter()
    tests = {}
    with TemporaryDirectory(prefix="structural-native-platen-") as temp:
        directory = Path(temp)
        mesh_path = directory / "lattice.msh"
        write_msh22(mesh.nodes, mesh.elements, mesh.order, mesh_path)
        material = {"E": modulus * 1e6, "nu": POISSON_RATIO}
        for name, stick in (("sliding", False), ("sticking", True)):
            tests[name], u = solve_native_platen_case(mesh, axis, material, mesh_path, stick=stick)
            if displacement_output is not None:
                displacement_output[name] = u
    check_platen_pair(tests)
    return {"assembly_seconds": sum(case["assembly_seconds"] for case in tests.values()),
            "wall_seconds": perf_counter() - wall_start, "conditions": tests}


def solve_native_platen_case(mesh, axis, material, mesh_path, *, stick):
    """Run a single end-displacement case on a saved mesh with a native material payload."""
    bottom, top, fixed = platen_conditions(mesh.nodes, axis, stick=stick)
    driven = 3 * top + axis
    ndof = 3 * len(mesh.nodes)
    shortening_m = -SHORTENING_MM / 1000.
    condition = {"material": material, "nodal": {
        "fixed_dofs": fixed.tolist(), "load_vector": [0.] * ndof, "load_nodes": [],
        "prescribed_displacements_m": [(int(i), shortening_m) for i in driven],
    }}
    name = "sticking" if stick else "sliding"
    stats, u = measure_native(name, NATIVE_BIN, "cpu", mesh_path, mesh_path.parent, condition, 1)
    if u is None or not stats.get("prescribed_reactions_n"):
        raise RuntimeError(stats.get("error", "the native solver did not return platen reactions"))
    if not np.allclose(u[driven], shortening_m, rtol=0., atol=1e-14):
        raise ValueError("native upper platen displacement differs from the prescribed value")
    if np.max(np.abs(u[np.setdiff1d(fixed, driven)]), initial=0.) > 1e-14:
        raise ValueError("native fixed supports must remain at zero displacement")
    reactions = stats["prescribed_reactions_n"]
    if {dof for dof, _ in reactions} != set(fixed):
        raise ValueError("native reactions must cover the constrained DOFs")
    nodal_force = np.zeros(ndof)
    for dof, force in reactions:
        nodal_force[dof] = force
    response = platen_response(nodal_force, 2. * stats["strain_energy_j"], axis, bottom, top, fixed)
    residual = stats["relative_free_residual"]
    if residual is None or not np.isfinite(residual) or residual > FORCE_BALANCE_LIMIT:
        raise ValueError("the native platen free residual exceeded the benchmark tolerance")
    return {**response, "solver": stats["algorithm"], "relative_free_residual": residual,
            "solve_wall_seconds": stats["seconds"]["linear_solve"],
            "native_process_wall_seconds": stats["seconds"]["wall"],
            "assembly_seconds": stats["seconds"]["assembly"]}, u


def compare(compression, grids, bending):
    stiffness = {name: rows[-1]["conditions"]["sliding"]["stiffness_n_per_mm"] for name, rows in grids.items() if rows}
    bands = tuple(compression["Cubic"]["samples"][0]["fits"])
    windows = {}
    for band in bands:
        measured = {name: np.array([row["fits"][band]["stiffness"] for row in document["samples"]])
                    for name, document in compression.items()}
        medians = {name: float(np.median(values)) for name, values in measured.items()}
        cases = {"observed_median_n_per_mm": medians}
        cases["coupon_relative_errors"] = {name: k / medians[name] - 1. for name, k in stiffness.items()}
        cases["cross_geometry"] = []
        for train, own in stiffness.items():
            scale = own / medians[train]
            series = max(0., 1. / medians[train] - 1. / own)
            for held_out, target in stiffness.items():
                if train == held_out:
                    continue
                cases["cross_geometry"].append({
                    "calibration_geometry": train, "held_out_geometry": held_out,
                    "equivalent_series_compliance_mm_per_n": series,
                    "coupon_with_series_compliance": score({"material_compliance_scale": 1.,
                        "common_series_compliance_mm_per_n": series}, measured[held_out], target),
                    "shared_modulus": score({"material_compliance_scale": scale,
                        "common_series_compliance_mm_per_n": 0.}, measured[held_out], target),
                })
        windows[band] = cases
    middle = "400–600 N"
    fixed_fixture = []
    for row in windows[middle]["cross_geometry"]:
        held = row["held_out_geometry"]
        fit = {"material_compliance_scale": 1.,
               "common_series_compliance_mm_per_n": row["equivalent_series_compliance_mm_per_n"]}
        fixed_fixture.append({
            "calibration_geometry": row["calibration_geometry"], "held_out_geometry": held,
            "calibration_window": middle, "fit": fit,
            "absolute_force_windows": {band: score(fit, np.array([
                sample["fits"][band]["stiffness"] for sample in compression[held]["samples"]
            ]), stiffness[held]) for band in bands if band.endswith(" N")},
        })
    transfers = {}
    for name, k in stiffness.items():
        comp_observed = windows["15–30% peak"]["observed_median_n_per_mm"][name]
        bend_observed = bending["fits_by_window"]["15–30% peak"]["observed_median_n_per_mm"][name]
        bend_k = bending["checked_reference_meshes"][name]["stiffness_n_per_mm"]
        transfers[name] = {
            "compression_effective_modulus_mpa": bending["coupon_modulus_mpa"] * comp_observed / k,
            "bending_effective_modulus_mpa": bending["coupon_modulus_mpa"] * bend_observed / bend_k,
            "compression_to_bending_relative_error": bend_k * comp_observed / (k * bend_observed) - 1.,
            "bending_to_compression_relative_error": k * bend_observed / (bend_k * comp_observed) - 1.,
        }
    return windows, transfers, fixed_fixture


def plot_compression(report, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.7, 4.1), layout="constrained")
    windows = report["compression_by_window"]
    bands = list(windows)
    x = np.arange(len(bands))
    colors = {"Cubic": "#a25946", "BCC": "#426182", "ARA": "#157566"}
    for name, color in colors.items():
        measured = [row["observed_median_n_per_mm"][name] for row in windows.values()]
        left.plot(x, measured, ".-", color=color, label=f"{name} measured")
        grids = report["meshes"][name]
        if grids:
            left.axhline(grids[-1]["conditions"]["sliding"]["stiffness_n_per_mm"], color=color,
                         lw=1., ls="--", label=f"{name} coupon FEM")
    left.set(yscale="log", ylabel="Compression stiffness (N/mm, log scale)", title="Coupon-based elastic model")
    left.legend(frameon=False, fontsize=8)
    held_out_shapes = [row["held_out_geometry"] for row in windows[bands[0]]["cross_geometry"]]
    for held in held_out_shapes:
        for key, label, linestyle in (("shared_modulus", "Modulus scale", "--"),
                                       ("coupon_with_series_compliance", "Series compliance", "-")):
            relative_errors = [next(r for r in window["cross_geometry"] if r["held_out_geometry"] == held)
                               [key]["relative_error_to_median"] for window in windows.values()]
            right.plot(x, np.array(relative_errors) * 100., marker=".", ls=linestyle,
                       color=colors[held], label=f"{held} • {label}")
    right.axhline(0., color="#606060", lw=.8)
    right.set(title="Cross-geometry predictions", ylabel="Held-out median stiffness error (%)")
    if held_out_shapes:
        right.legend(loc="center left", frameon=False, fontsize=8)
    for axis in (left, right):
        axis.set_xticks(x, bands, rotation=14)
        axis.grid(axis="y", alpha=.23)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    """@entry Replay coupon-based compression of the original lattice geometry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--bending-benchmark", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--refinements", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--solver", choices=("prepared", "native"), default="prepared")
    args = parser.parse_args()
    repair = Path(__file__).resolve().parents[2] / "mesh-watertight-repair" / "scripts"
    sys.path.insert(0, str(repair))
    bending = json.loads(args.bending_benchmark.read_text())
    if bending["dataset"] != DATASET:
        raise ValueError("bending and compression must use the same published dataset")
    modulus = bending["coupon_modulus_mpa"]
    observations, geometry, meshes, mesh_failures = {}, {}, {}, {}
    report = {"dataset": DATASET, "coupon_modulus_mpa": modulus, "shortening_mm": SHORTENING_MM,
              "solver_path": args.solver,
              "poisson_ratio_assumed": POISSON_RATIO, "bending_benchmark_sha256":
                  sha256(args.bending_benchmark.read_bytes()).hexdigest(),
              "observations": observations, "geometry": geometry, "meshes": meshes,
              "mesh_failures": mesh_failures}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "benchmark.json"
    for name in SHAPES:
        observations[name] = read_compression(args.source_dir / f"EC {name} MPa.xlsx")
        stl = args.source_dir / f"EC {name}.stl"
        geometry[name] = audit_surface(stl, [row["dimensions_mm"] for row in observations[name]["samples"]])
        meshes[name] = []
        if geometry[name]["valid_for_solid_solve"]:
            for level in range(args.refinements + 1):
                try:
                    result = solve_grid(stl, geometry[name], modulus, level, solver=args.solver)
                except (RuntimeError, ValueError) as error:
                    mesh_failures[name] = {"refinement": level, "error": str(error)}
                    print(name, level, str(error), flush=True)
                    break
                meshes[name].append(result)
                print(name, level, result["elements"],
                      result["conditions"]["sliding"]["stiffness_n_per_mm"], flush=True)
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    windows, transfers, fixed_fixture = compare(observations, meshes, bending)
    report["compression_by_window"] = windows
    report["load_mode_transfer_15_to_30_percent_peak"] = transfers
    report["fixed_fixture_cross_geometry"] = fixed_fixture
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_compression(report, args.output_dir / "comparison.png")
    print(output)


if __name__ == "__main__":
    main()

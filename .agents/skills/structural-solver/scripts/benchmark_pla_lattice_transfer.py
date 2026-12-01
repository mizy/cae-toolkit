#!/usr/bin/env python3
"""Transfer tensile coupon stiffness to three printed lattice bending geometries."""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import trimesh

from benchmark_pla_flexure import LOAD_N, ThreePointBendGeometry, nodal_conditions
from benchmark_print import measure_native
from mesh_tet import elevate_tet_mesh, write_msh22
from prepare_pla_compression_data import finite_number
from solve import NATIVE_BIN


DATASET = "https://doi.org/10.17632/dbzdkz95f8.1"
STL_AXES = {"Cubic": (2, 0, 1), "BCC": (2, 0, 1), "ARA": (1, 0, 2)}
POISSON_RATIO = .37
BENDING_WINDOWS = ((.10, .25), (.15, .30), (.20, .40))
TENSILE_WINDOW = (.20, .40)
FORCE_BALANCE_LIMIT = 1e-7
REFINEMENTS = (
    ("t10_refined", 5., 2.8, 12000),
    ("t10_fine", 2.5, 2.6, 24000),
    ("t10_finer", 1.25, 2.5, 45000),
)


def loading_branch(displacement, force):
    """Represent the rising branch by the first time each force is reached."""
    peak = int(np.argmax(force))
    ascending, keep = np.unique(np.maximum.accumulate(force[:peak + 1]), return_index=True)
    return ascending, displacement[keep]


def loading_slope(displacement, force, window):
    ascending, travel = loading_branch(displacement, force)
    fit_force = np.linspace(*window, 31) * ascending[-1]
    if (len(ascending) < 3 or ascending[0] >= fit_force[0]
            or fit_force[-1] > ascending[-1] or ascending[-1] <= 0.):
        raise ValueError("loading branch does not cover the fit interval")
    fit_travel = np.interp(fit_force, ascending, travel)
    compliance, origin = np.polyfit(fit_force, fit_travel, 1)
    if compliance <= 0.:
        raise ValueError("nonpositive fitted compliance")
    residual = fit_travel - (origin + compliance * fit_force)
    return {"stiffness": float(1. / compliance), "intercept": float(origin),
            "r_squared": float(1. - (residual @ residual) / np.sum((fit_travel - fit_travel.mean())**2))}


def read_experiment(path, *, tensile_direction=None, force_windows_n=()):
    from openpyxl import load_workbook

    tensile = tensile_direction is not None
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if tensile:
            selected = {f"{tensile_direction}{i}": None for i in range(1, 8)}
        else:
            table = workbook["Results"].iter_rows(max_col=10, values_only=True)
            heading, units = next(table), next(table)
            if (heading[1:10] != ("Pm", "Fm", "sm", "Emod", "FYield", "sYield", "S", "b", "d")
                    or (units[1], units[4], units[7]) != ("N", "N/mm", "mm")):
                raise ValueError(f"unexpected Results table in {path.name}")
            selected = {row[0]: row for row in table if isinstance(row[0], str)
                        and row[0].startswith("EF ") and row[0][-1].isdigit()}
            if len(selected) != 6:
                raise ValueError(f"expected six measured specimens in {path.name}")
        samples = []
        for name, reference in selected.items():
            rows = workbook[name].iter_rows(min_row=2, max_col=2, values_only=True)
            heading, units = next(rows), next(rows)
            expected = (("Deformación", "Fuerza estándar"), ("%", "MPa")) if tensile else (
                ("Deformation", "Standard force"), ("mm", "N")
            )
            if (heading, units) != expected:
                raise ValueError(f"unexpected raw data headings in {path.name}, {name}")
            values = np.asarray([row for row in rows if all(finite_number(value) for value in row)])
            travel, force = values.T
            if tensile:
                fitted = loading_slope(travel / 100, force, TENSILE_WINDOW)
                samples.append({"id": name, "young_modulus_mpa": fitted["stiffness"],
                                "fit_r_squared": fitted["r_squared"]})
                continue
            if not np.isclose(force.max(), reference[1], rtol=1e-7):
                raise ValueError(f"raw peak and Results table disagree in {path.name}, {name}")
            result = {
                "id": name, "span_mm": reference[7], "width_mm": reference[8], "depth_mm": reference[9],
                "published_stiffness_n_per_mm": reference[4], "peak_load_n": float(force.max()),
                "fits_by_fraction_of_peak": {
                    f"{low:g}–{high:g}": loading_slope(travel, force, (low, high)) for low, high in BENDING_WINDOWS
                },
            }
            if force_windows_n:
                result["fits_by_force_n"] = {
                    f"{low:g}–{high:g}": loading_slope(travel, force, (low / force.max(), high / force.max()))
                    for low, high in force_windows_n
                }
            samples.append(result)
        document = {"source_sha256": sha256(path.read_bytes()).hexdigest(), "samples": samples}
        if force_windows_n:
            document["parameters"] = {row[0]: [item for item in row[1:] if item is not None]
                                      for row in workbook["Parameters"].values if isinstance(row[0], str)}
        return document
    finally:
        workbook.close()


def insert_fixture_line(vertices, faces, x, z):
    """Split the flat outer skin and conform its neighboring facets to the new line."""
    edge_nodes, points = {}, vertices.tolist()
    skin = np.all(vertices[faces, 2] == z, axis=1)
    for face in faces[skin]:
        for a, b in zip(face, np.roll(face, -1), strict=True):
            dx_a, dx_b = vertices[[a, b], 0] - x
            edge = tuple(sorted((a, b)))
            if dx_a * dx_b < 0. and edge not in edge_nodes:
                point = vertices[a] + dx_a / (dx_a - dx_b) * (vertices[b] - vertices[a])
                point[0] = x
                edge_nodes[edge] = len(points)
                points.append(point.tolist())
    divided_faces = []
    for face in faces:
        inserted = [edge_nodes.get(tuple(sorted((a, b)))) for a, b in zip(face, np.roll(face, -1), strict=True)]
        count = sum(point is not None for point in inserted)
        if count == 0:
            divided_faces.append(face)
        elif count == 1:
            edge_index = next(i for i, point in enumerate(inserted) if point is not None)
            a, b, c = np.roll(face, -edge_index)
            p = inserted[edge_index]
            divided_faces.extend(((a, p, c), (p, b, c)))
        else:
            edge_index = inserted.index(None)
            a, b, c = np.roll(face, -edge_index)
            p, q = inserted[(edge_index + 1) % 3], inserted[(edge_index + 2) % 3]
            divided_faces.extend(((a, b, p), (a, p, q), (p, c, q)))
    return np.asarray(points), np.asarray(divided_faces)


def fixture_surface(source, out, axes, span):
    original = trimesh.load_mesh(source, process=True)
    if not original.is_volume:
        raise ValueError(f"expected a closed solid surface in {source.name}")
    vertices = original.vertices[:, axes].copy()
    vertices[:, 0] -= .5 * (vertices[:, 0].min() + vertices[:, 0].max())
    vertices[:, 1:] -= vertices[:, 1:].min(axis=0)
    geom = ThreePointBendGeometry(*np.ptp(vertices, axis=0), support_span=span)
    faces = original.faces.copy()
    if np.linalg.det(np.eye(3)[list(axes)]) < 0.:
        faces = faces[:, ::-1]
    for x, z in ((-span / 2, 0.), (span / 2, 0.), (0., geom.thickness)):
        vertices, faces = insert_fixture_line(vertices, faces, x, z)
    surface = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    if not surface.is_volume or not np.isclose(surface.volume, original.volume, rtol=1e-10, atol=0.):
        raise ValueError("fixture lines changed the closed surface or its volume")
    surface.export(out)
    return geom, float(original.volume)


def mesh_lattice(path, surface_volume_mm3, *, refinement=0):
    from tetgen import TetGen

    surface = trimesh.load_mesh(path, process=True)
    if not surface.is_volume:
        raise ValueError("STL round-trip produced an invalid surface")
    mesher = TetGen(surface.vertices, surface.faces.astype(np.int32))
    if refinement:
        _, max_volume, quality, max_points = REFINEMENTS[refinement - 1]
        controls = {"nobisect": False, "steinerleft": max_points, "minratio": quality,
                    "maxvolume": max_volume, "fixedvolume": True}
    else:
        controls = {"nobisect": True, "steinerleft": 20000}
    nodes, tets, _, _ = mesher.tetrahedralize(nomergefacet=True, epsilon=1e-12, **controls)
    coordinates = nodes[tets]
    determinant = np.linalg.det(coordinates[:, 1:] - coordinates[:, :1])
    volume = float(determinant.sum() / 6.)
    if np.any(determinant <= 0) or not np.isclose(volume, surface_volume_mm3, rtol=1e-6, atol=0.):
        raise ValueError("volume mesh has invalid Jacobians or fails to preserve the source volume")
    mesh = elevate_tet_mesh(nodes / 1000, tets, "mm", str(path))
    return mesh, {"material_volume_mm3": volume, "minimum_t4_jacobian_mm3": float(determinant.min()),
                  "tetgen_controls": controls}


def audit_fixture(mesh, fixture):
    """Verify every straight support and load segment is an actual exterior mesh edge."""
    corners = mesh.elements[:, :4]
    faces = corners[:, [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]].reshape(-1, 3)
    faces, uses = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
    if np.any(uses > 2):
        raise ValueError("volume mesh contains a face shared by more than two tetrahedra")
    surface = faces[uses == 1]
    fixed = np.asarray(fixture["fixed_dofs"])
    support = fixed[fixed % 3 == 2] // 3
    lines = {"left": support[mesh.nodes[support, 0] < 0.], "load": np.asarray(fixture["load_nodes"]),
             "right": support[mesh.nodes[support, 0] > 0.]}
    result = {}
    for name, ids in lines.items():
        ids = ids[np.argsort(mesh.nodes[ids, 1])]
        if len(ids) < 3 or len(ids) % 2 == 0:
            raise ValueError(f"{name} fixture line has incomplete T10 edges")
        for a, mid, b in zip(ids[:-2:2], ids[1::2], ids[2::2], strict=True):
            touching = mesh.elements[(corners == a).any(axis=1) & (corners == b).any(axis=1)]
            on_boundary = np.any((surface == a).any(axis=1) & (surface == b).any(axis=1))
            if not on_boundary or not np.any(touching[:, 4:] == mid):
                raise ValueError(f"{name} fixture line has a segment off the exterior mesh")
        x, y, z = (mesh.nodes[ids] * 1000).T
        result[name] = {"segments": (len(ids) - 1) // 2, "width_mm": float(np.ptp(y)),
                        "mean_x_mm": float(x.mean()), "mean_z_mm": float(z.mean())}
    return result


def run_mesh(mesh, geometry, modulus, directory, order, repetitions, *, timeout=60.):
    fixture, rhs = nodal_conditions(mesh.nodes, geometry, line_tolerance_mm=.003)
    fixture_audit = audit_fixture(mesh, fixture)
    if order == 1:
        ids, inverse = np.unique(mesh.elements[:, :4], return_inverse=True)
        nodes, tets = mesh.nodes[ids], inverse.reshape(-1, 4)
        # Re-evaluate the line quadrature on T4 corner nodes so both orders
        # integrate the same traction. T10 alternates edge end and mid-node.
        loaded = np.asarray(fixture["load_nodes"])[::2]
        y = mesh.nodes[loaded, 1]
        weights = np.diff(y) / np.ptp(y) / 2.
        rhs = np.zeros((len(mesh.nodes), 3))
        np.add.at(rhs[:, 2], loaded[:-1], -LOAD_N * weights)
        np.add.at(rhs[:, 2], loaded[1:], -LOAD_N * weights)
        local = np.full(len(mesh.nodes), -1, dtype=int)
        local[ids] = np.arange(len(ids))
        fixed = np.asarray(fixture["fixed_dofs"])
        retained = local[fixed // 3] >= 0
        fixture = {"fixed_dofs": (3 * local[fixed[retained] // 3] + fixed[retained] % 3).tolist(),
                   "load_nodes": local[loaded].tolist(), "load_vector": rhs[ids].ravel().tolist()}
        rhs = rhs[ids].ravel()
    else:
        nodes, tets = mesh.nodes, mesh.elements
    mesh_path = directory / f"lattice-t{4 if order == 1 else 10}.msh"
    write_msh22(nodes, tets, order, mesh_path)
    conditions = {"material": {"E": modulus * 1e6, "nu": POISSON_RATIO}, "nodal": fixture}
    stats, displacement = measure_native(f"t{4 if order == 1 else 10}", NATIVE_BIN, "cpu", mesh_path, directory,
                                         conditions, repetitions, timeout=timeout)
    base = {"nodes": len(nodes), "elements": len(tets), "fixture_audit": fixture_audit, **stats}
    if displacement is None:
        return base
    delta = float(rhs @ displacement) * 1000 / LOAD_N
    valid = np.isfinite(delta) and delta > 0
    return {**base,
            "stiffness_n_per_mm": LOAD_N / delta if valid else None,
            "passed_reaction_check": bool(valid and stats["reaction_balance"] <= FORCE_BALANCE_LIMIT)}


def compare(bend, simulations, modulus, by_direction):
    samples = bend["samples"]
    observed = np.array([row["published_stiffness_n_per_mm"] for row in samples])
    initial = simulations["t10_initial"]
    refined = simulations["t10_refined"]
    predicted = refined["stiffness_n_per_mm"] if refined.get("passed_reaction_check") else None
    t10 = [(key, run["stiffness_n_per_mm"]) for key, run in simulations.items()
           if key.startswith("t10") and run.get("passed_reaction_check")]
    finest = t10[-1] if t10 else None
    return {
        "published_median_stiffness_n_per_mm": float(np.median(observed)),
        "published_stiffness_range_n_per_mm": [float(observed.min()), float(observed.max())],
        "t10_refined_relative_error_to_published_median": None if predicted is None else float(
            predicted / np.median(observed) - 1.
        ),
        "t10_refined_mean_absolute_relative_error_to_published_replicates": None if predicted is None else float(
            np.mean(np.abs(predicted / observed - 1.))
        ),
        "raw_curve_window_medians_n_per_mm": {
            key: float(np.median([row["fits_by_fraction_of_peak"][key]["stiffness"] for row in samples]))
            for key in samples[0]["fits_by_fraction_of_peak"]
        },
        "t10_refined_stiffness_by_coupon_direction_n_per_mm": None if predicted is None else {
            axis: predicted * young / modulus for axis, young in by_direction.items()},
        "t10_relative_stiffness_change_under_refinement": (
            predicted / initial["stiffness_n_per_mm"] - 1.
            if predicted is not None and initial.get("passed_reaction_check") else None
        ),
        "finest_reaction_checked_t10": None if finest is None else finest[0],
        "finest_t10_stiffness_n_per_mm": None if finest is None else finest[1],
        "t10_stiffness_change_by_step": [
            {"from": a, "to": b, "relative_change": second / first - 1.}
            for (a, first), (b, second) in zip(t10, t10[1:])
        ],
    }


def compare_transfers(specimens, coupon_modulus):
    """Fit on one geometry and score on a different, fully held-out geometry."""
    records = {name: case["comparison"] for name, case in specimens.items()
               if case["comparison"]["finest_t10_stiffness_n_per_mm"] is not None}
    results = {}
    for basis in ("published", "15–30% peak"):
        measured = {
            name: row["published_median_stiffness_n_per_mm"] if basis == "published"
            else row["raw_curve_window_medians_n_per_mm"]["0.15–0.3"]
            for name, row in records.items()
        }
        results[basis] = []
        for train, holdout in permutations(records, 2):
            training = records[train]["finest_t10_stiffness_n_per_mm"]
            target = records[holdout]["finest_t10_stiffness_n_per_mm"]
            scale = measured[train] / training
            compliance = 1. / measured[train] - 1. / training
            results[basis].append({
                "calibration_geometry": train, "holdout_geometry": holdout,
                "holdout_measured_n_per_mm": measured[holdout],
                "calibration_mesh": records[train]["finest_reaction_checked_t10"],
                "holdout_mesh": records[holdout]["finest_reaction_checked_t10"],
                "calibration_last_mesh_stiffness_change": next(
                    (row["relative_change"] for row in reversed(records[train]["t10_stiffness_change_by_step"])), None
                ),
                "holdout_last_mesh_stiffness_change": next(
                    (row["relative_change"] for row in reversed(records[holdout]["t10_stiffness_change_by_step"])), None
                ),
                "effective_young_modulus_mpa": coupon_modulus * scale,
                "effective_modulus_holdout_n_per_mm": target * scale,
                "effective_modulus_holdout_relative_error": target * scale / measured[holdout] - 1.,
                "series_compliance_mm_per_n": compliance,
                "series_compliance_holdout_n_per_mm": None if compliance < 0 else 1. / (1. / target + compliance),
            })
    return results


def plot_comparison(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, ax = plt.subplots(figsize=(9., 4.8), layout="constrained")
    cases = list(report["specimens"].items())
    for i, (_, case) in enumerate(cases):
        measured = [row["published_stiffness_n_per_mm"] for row in case["measured"]["samples"]]
        ax.scatter(np.full(len(measured), i - .24), measured, color="#3b4f63", marker="_", s=120,
                   label="Measured, published fit" if i == 0 else None)
        values = list(case["comparison"]["raw_curve_window_medians_n_per_mm"].values())
        ax.scatter(np.full(len(values), i - .12), values, color="#6b8198", marker="x", s=30,
                   label="Measured, alternate fit windows" if i == 0 else None)
        for shift, key, label, color in (
            (0., "t10_initial", "T10 initial", "#276783"),
            (.10, "t10_refined", "T10 refined", "#16825a"),
            (.20, "t10_fine", "T10 fine", "#785396"),
            (.30, "t10_finer", "T10 finer", "#a65b29"),
        ):
            data = case["simulations"].get(key, {})
            if data.get("passed_reaction_check"):
                ax.scatter(i + shift, data["stiffness_n_per_mm"], marker="D", color=color, s=34,
                           label=label if i == 0 else None)
            elif key == "t10_refined":
                ax.text(i, .48, "T10 refinement failed", transform=ax.get_xaxis_transform(),
                        ha="center", color="#734a39", fontsize=9)
    ax.set_xticks(range(len(cases)), [name for name, _ in cases])
    ax.set_xlim(-.42, len(cases) - .58)
    ax.set_yscale("log")
    ax.set_ylabel("Bending stiffness (N/mm, log scale)")
    ax.set_title("Lattice bending predictions from independent PLA tensile coupons")
    ax.grid(axis="y", alpha=.22)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    figure.savefig(path, dpi=175)
    plt.close(figure)


def main():
    """@entry Estimate stiffness on each lattice using independent tensile coupons."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--refinement-levels", type=int, choices=range(1, len(REFINEMENTS) + 1), default=1)
    args = parser.parse_args()
    if args.repetitions < 1 or not NATIVE_BIN.is_file():
        parser.error("positive repetitions and the native release binary are required")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tension = {
        axis: read_experiment(args.source_dir / f"Tensile PLA +45 {axis}.xlsx", tensile_direction=axis)
        for axis in "XYZ"
    }
    by_axis = {axis: float(np.median([sample["young_modulus_mpa"] for sample in data["samples"]]))
               for axis, data in tension.items()}
    modulus = float(np.median([sample["young_modulus_mpa"] for data in tension.values() for sample in data["samples"]]))
    report = {"dataset": DATASET, "poisson_ratio_assumed": POISSON_RATIO, "force_balance_limit": FORCE_BALANCE_LIMIT,
              "coupon_modulus_mpa": modulus, "coupon_median_modulus_mpa_by_direction": by_axis,
              "coupon_fit_fraction_of_peak": TENSILE_WINDOW, "coupon_material_tests": tension, "specimens": {}}
    output = args.output_dir / "benchmark.json"
    for name, axes in STL_AXES.items():
        directory = args.output_dir / name
        directory.mkdir(exist_ok=True)
        source = args.source_dir / f"EF {name}.stl"
        fixture = directory / "fixture.stl"
        bend = read_experiment(args.source_dir / f"EF {name} PLA.xlsx")
        spans = {row["span_mm"] for row in bend["samples"]}
        if len(spans) != 1:
            raise ValueError("all repeats must have the same support span")
        start = perf_counter()
        geometry, volume = fixture_surface(source, fixture, axes, spans.pop())
        mesh, quality = mesh_lattice(fixture, volume)
        mesh_seconds = perf_counter() - start
        simulations = {label: run_mesh(mesh, geometry, modulus, directory, order, args.repetitions)
                       for label, order in (("t4", 1), ("t10_initial", 2))}
        for level, (key, *_controls) in enumerate(REFINEMENTS[:args.refinement_levels], start=1):
            refined_dir = directory / key.removeprefix("t10_")
            refined_dir.mkdir(exist_ok=True)
            start = perf_counter()
            try:
                refined_mesh, refined_quality = mesh_lattice(fixture, volume, refinement=level)
            except (ValueError, RuntimeError) as error:
                simulations[key] = {"error": str(error), "mesh_seconds": perf_counter() - start}
                continue
            refined_mesh_seconds = perf_counter() - start
            simulations[key] = {**run_mesh(refined_mesh, geometry, modulus, refined_dir, 2, args.repetitions),
                                "mesh_seconds": refined_mesh_seconds, "mesh_quality": refined_quality}
        report["specimens"][name] = {
            "stl_axes_length_width_depth": axes,
            "source_stl_sha256": sha256(source.read_bytes()).hexdigest(), "solid_volume_mm3": volume,
            "test_geometry_mm": vars(geometry), "measured": bend, "mesh_seconds": mesh_seconds, "mesh_quality": quality,
            "simulations": simulations, "comparison": compare(bend, simulations, modulus, by_axis),
        }
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(name, {key: value.get("stiffness_n_per_mm") if value.get("passed_reaction_check") else "unverified"
                     for key, value in simulations.items()}, flush=True)
    report["cross_geometry_calibration"] = compare_transfers(report["specimens"], modulus)
    plot_comparison(report, args.output_dir / "comparison.png")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()

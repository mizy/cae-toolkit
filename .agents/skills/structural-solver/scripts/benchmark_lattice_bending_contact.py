#!/usr/bin/env python3
"""Check paired bending slopes and bound BCC stiffening from seating on the modeled line."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_lattice_cross_mode_shear import BENDING_DECKS, FINE_BCC_DECK
from benchmark_lattice_layer_shear import energy_fractions, material_for_ratio
from benchmark_pla_lattice_compression import SHAPES
from benchmark_pla_lattice_transfer import DATASET, FORCE_BALANCE_LIMIT, read_experiment
from benchmark_print import measure_native
from mesh_tet import TetMesh, read_msh22
from native_solver import NATIVE_BIN


WINDOWS = ((15., 30.), (30., 50.), (50., 70.))
WINDOW_LABELS = tuple(f"{a:g}–{b:g}" for a, b in WINDOWS)
TRAVEL_M = .0001
PAD_HALF_WIDTH_MM = 3.
PAD_CASES = {"load-pad": (True, False), "support-pads": (False, True), "all-pads": (True, True)}


def paired_slopes(samples):
    stiffness = np.array([[row["fits_by_force_n"][label]["stiffness"] for label in WINDOW_LABELS] for row in samples])
    if not np.isfinite(stiffness).all() or np.any(stiffness <= 0.):
        raise ValueError("each bending slope must be finite and positive")
    median = np.median(stiffness, axis=0)
    low, high = stiffness.min(axis=1), stiffness.max(axis=1)
    change = 1000. * (1. / stiffness[:, -1] - 1. / stiffness[:, 0])
    return {"specimen_ids": [row["id"] for row in samples], "stiffness_n_per_mm": stiffness.tolist(),
            "median_stiffness_n_per_mm": median.tolist(),
            "relative_stiffness_change": (stiffness[:, -1] / stiffness[:, 0] - 1.).tolist(),
            "compliance_change_um_per_n": change.tolist(),
            "compliance_change_range_um_per_n": [float(change.min()), float(change.max())],
            "best_constant_max_relative_error_by_specimen": ((high - low) / (high + low)).tolist(),
            "best_constant_max_relative_error_of_medians": float(np.ptp(median) / (median.min() + median.max()))}


def rigid_fixture_conditions(case, modulus, ratio, *, contact_nodes=None, support_nodes=()):
    """Prescribe the load head travel and preserve the original lateral restraints."""
    nodal = case["nodal"]
    line = [3 * node + 2 for node in nodal["load_nodes"]]
    force = np.asarray(nodal["load_vector"])
    if not np.array_equal(np.flatnonzero(force), np.sort(line)):
        raise ValueError("the loading line must use free vertical DOFs")
    loaded = nodal["load_nodes"] if contact_nodes is None else contact_nodes
    moving = [3 * node + 2 for node in loaded]
    fixed = list(dict.fromkeys([*nodal["fixed_dofs"], *(3 * node + 2 for node in support_nodes)]))
    if np.intersect1d(moving, fixed).size or not set(line).issubset(moving):
        raise ValueError("the moving pad must include the original loading line and clear the supports")
    return {"material": material_for_ratio(modulus, 2, ratio), "nodal": {
        "fixed_dofs": [*fixed, *moving], "load_nodes": loaded,
        "load_vector": [0.] * len(force), "prescribed_displacements_m": [[i, -TRAVEL_M] for i in moving],
    }}


def rigid_fixture_response(conditions, stats, displacement):
    """Extract the moving reactions and verify prescribed displacement and work."""
    imposed, values = zip(*conditions["nodal"]["prescribed_displacements_m"], strict=True)
    if (stats["reaction_balance"] > FORCE_BALANCE_LIMIT
            or displacement.shape != (len(conditions["nodal"]["load_vector"]),)
            or not np.allclose(displacement[list(imposed)], values, atol=1e-12, rtol=0.)):
        raise ValueError("the fully seated fixture failed displacement or force balance")
    reactions = dict(stats["prescribed_reactions_n"])
    force = np.array([reactions[dof] for dof in imposed])
    work = float(force @ values)
    if work <= 0. or not np.isclose(work, 2. * stats["strain_energy_j"], rtol=1e-6, atol=0.):
        raise ValueError("the moving contact surface failed the load-work check")
    moving_dofs = set(imposed)
    supports = [value for dof, value in reactions.items() if dof % 3 == 2 and dof not in moving_dofs]
    tension = float(force[force > 0.].sum() - sum(value for value in supports if value < 0.))
    return {"line_nodes": len(imposed), "stiffness_n_per_mm": -float(force.sum()) / (1000. * TRAVEL_M),
            "force_range_n": [float(force.min()), float(force.max())], "line_nodes_in_tension": int(np.sum(force > 0.)),
            "support_nodes_in_tension": int(sum(value < 0. for value in supports)),
            "tension_to_net_head_force": tension / -float(force.sum()),
            "reaction_balance": stats["reaction_balance"], "relative_load_work_error": abs(2. * stats["strain_energy_j"] / work - 1.)}


def solve_rigid_fixture(mesh, output, label, conditions, *, reuse):
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"{label}-result"
    if reuse and archive.with_suffix(".summary.json").exists():
        if json.loads((output / f"{label}-conditions.json").read_text()) != {**conditions, "backend": "cpu"}:
            raise ValueError(f"archived {label} conditions differ from the deck in {output}")
        stats = json.loads(archive.with_suffix(".summary.json").read_text())
        u = np.fromfile(archive.with_suffix(".u.bin"), dtype="<f8")
        seconds = stats["time_total_s"]
    else:
        stats, u = measure_native(label, NATIVE_BIN, "cpu", mesh, output, conditions, 1, timeout=450.)
        if u is None:
            raise RuntimeError(f"the {label} solve failed in {output}: {stats['error']}")
        seconds = stats["seconds"]["native"]
    return {"mesh": str(mesh), "mesh_sha256": sha256(mesh.read_bytes()).hexdigest(), "native_seconds": seconds,
            **rigid_fixture_response(conditions, stats, u)}


def pad_nodes(nodes, case, half_width_mm):
    """Select flat exterior nodes within centered strips on the unchanged bending mesh."""
    nodal = case["nodal"]
    fixed = np.asarray(nodal["fixed_dofs"])
    supports = fixed[fixed % 3 == 2] // 3
    lines = {"head": np.asarray(nodal["load_nodes"]), "left": supports[nodes[supports, 0] < 0.],
             "right": supports[nodes[supports, 0] > 0.]}
    selected, footprints = {}, {}
    x_mm, y_mm, z_mm = 1000. * nodes.T
    for name, original in lines.items():
        plane = z_mm.max() if name == "head" else z_mm.min()
        center = float(np.mean(x_mm[original]))
        indices = np.flatnonzero((abs(z_mm - plane) <= 1e-6) & (abs(x_mm - center) <= half_width_mm))
        if not set(original).issubset(indices) or len(indices) == len(original):
            raise ValueError(f"the {name} pad must expand the original contact line on the outer plane")
        selected[name] = indices.tolist()
        footprints[name] = {"nodes": len(indices), "xmin_mm": float(x_mm[indices].min()),
                            "xmax_mm": float(x_mm[indices].max()), "width_y_mm": float(np.ptp(y_mm[indices]))}
    return selected, footprints


def compression_only_bound(mesh, conditions, stats, stiffness, modulus, ratio):
    """Reduce the tied fixture energy along a feasible direction for flat, zero-gap contact."""
    start = perf_counter()
    moving = {dof for dof, _ in conditions["nodal"]["prescribed_displacements_m"]}
    tensile = [(dof, force) for dof, force in stats["prescribed_reactions_n"]
               if dof % 3 == 2 and (force > 0. if dof in moving else force < 0.)]
    if not tensile:
        return {"zero_gap_compression_only_upper_n_per_mm": stiffness, "release_step_m": 0.,
                "release_check_seconds": perf_counter() - start}

    ids, force = zip(*tensile, strict=True)
    direction = np.zeros(3 * len(mesh.nodes))
    direction[list(ids)] = -np.asarray(force) / np.max(np.abs(force))
    # Top nodes can move down from the head and bottom nodes can lift from the supports.
    # The other displacement components stay at the fully seated solution.
    touched = np.any((direction[2::3] != 0.)[mesh.elements], axis=1)
    region = TetMesh(mesh.nodes, mesh.elements[touched], mesh.order, mesh.units, mesh.geometry)
    fractions, energy = energy_fractions(region, direction, modulus)
    curvature = 2. * energy * (1. - (1. - ratio) * float(fractions[1:].sum()))
    slope = float(direction[list(ids)] @ force)
    step = -slope / curvature
    saved_energy = .5 * curvature * step**2
    released_stiffness = stiffness - 2. * saved_energy / (1000. * TRAVEL_M**2)
    if not 0. < released_stiffness < stiffness:
        raise ValueError("the feasible release must reduce the pad energy and keep positive stiffness")
    return {"zero_gap_compression_only_upper_n_per_mm": released_stiffness, "release_step_m": step,
            "release_check_seconds": perf_counter() - start}


def solve_pad_variants(mesh, case, output, modulus, ratio, *, reuse):
    nodes, cells, order = read_msh22(mesh)
    if order != 2 or 3 * len(nodes) != len(case["nodal"]["load_vector"]):
        raise ValueError("the pads require the original T10 bending deck")
    pads, footprints = pad_nodes(nodes, case, PAD_HALF_WIDTH_MM)
    solid = TetMesh(nodes, cells, order, "m", "BCC bending")
    results = {}
    for label, (wide_load, wide_support) in PAD_CASES.items():
        conditions = rigid_fixture_conditions(case, modulus, ratio, contact_nodes=pads["head"] if wide_load else None,
                                             support_nodes=pads["left"] + pads["right"] if wide_support else ())
        result = solve_rigid_fixture(mesh, output, label, conditions, reuse=reuse)
        stats = json.loads((output / f"{label}-result.summary.json").read_text())
        result.update(compression_only_bound(solid, conditions, stats, result["stiffness_n_per_mm"], modulus, ratio))
        results[label] = result
        print(output.name, label, result["stiffness_n_per_mm"], result["native_seconds"], flush=True)
    return {"expanded_footprints": footprints, "cases": results}


def compare_pad_bounds(pads, lines, scale, fixture, measured):
    """Score each expanded fixture and assess transfer of the line mesh correction."""
    correction = lines["6"]["stiffness_n_per_mm"] / lines["5"]["stiffness_n_per_mm"]
    for number, grid in pads.items():
        cases = grid["cases"]
        line = lines[number]["stiffness_n_per_mm"]
        if any(cases[key]["stiffness_n_per_mm"] < line * (1. - 1e-6) for key in ("load-pad", "support-pads")):
            raise ValueError("a widened fixture must bound the line on the same grid")
        both = cases["all-pads"]["stiffness_n_per_mm"]
        if any(both < row["stiffness_n_per_mm"] * (1. - 1e-6) for row in cases.values()):
            raise ValueError("the combined pad fixture must bound both single changes")
        for row in cases.values():
            if row["mesh_sha256"] != lines[number]["mesh_sha256"]:
                raise ValueError("the patch and line results must use the same mesh")
            raw = row["stiffness_n_per_mm"]
            upper = 1. / (scale / raw + fixture)
            row["calibrated_upper_stiffness_n_per_mm"] = upper
            row["specimens_above_bound_by_window"] = (measured > upper).sum(axis=0).tolist()
            released = 1. / (scale / row["zero_gap_compression_only_upper_n_per_mm"] + fixture)
            row["calibrated_zero_gap_compression_only_upper_n_per_mm"] = released
    for label, fine in pads["6"]["cases"].items():
        coarse = pads["5"]["cases"][label]["stiffness_n_per_mm"]
        corrected = coarse * correction
        reference = fine["stiffness_n_per_mm"]
        fine["coarse_relative_stiffness_error"] = coarse / reference - 1.
        fine["line_corrected_relative_stiffness_error"] = corrected / reference - 1.
    return {"nominal_strip_length_along_beam_mm": 2. * PAD_HALF_WIDTH_MM, "line_stiffness_mesh_correction": correction,
            "grids": pads}


def plot_report(report, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pads = report.get("fully_seated_bcc_pads")
    fig, axes = plt.subplots(1, 3 if pads else 2, figsize=(13.6 if pads else 9.8, 3.8), layout="constrained")
    left, right = axes[:2]
    x = np.arange(len(WINDOW_LABELS))
    for name, color in (("Cubic", "#3e6c89"), ("BCC", "#9a593a"), ("ARA", "#24766a")):
        data = np.asarray(report["measurements"][name]["stiffness_n_per_mm"])
        normalized = 100. * (data / data[:, :1] - 1.)
        left.plot(x, normalized.T, color=color, alpha=.2)
        left.plot(x, np.median(normalized, axis=0), "o-", color=color, label=name)
        if name == "BCC":
            right.plot(x, data.T, color=color, alpha=.25)
            right.plot(x, np.median(data, axis=0), "o-", color=color, label="Measured median")
    bound = report["fully_seated_bcc_line"]["6"]["calibrated_upper_stiffness_n_per_mm"]
    right.axhline(bound, color="#3e6c89", ls="--", label="Fully seated line upper bound")
    left.set(ylabel="Paired change from 15–30 N (%)", title="Measured slopes by geometry")
    right.set(ylabel="Stiffness (N/mm)", title="BCC with Cubic/ARA calibration")
    for ax in axes[:2]:
        ax.set(xlabel="Force window (N)", xticks=x, xticklabels=WINDOW_LABELS)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=8)
    if pads:
        panel = axes[2]
        settings = ["Lines", "Head pad", "Support\npads", "All pads"]
        high = np.asarray(report["measurements"]["BCC"]["stiffness_n_per_mm"])[:, -1]
        panel.axhspan(high.min(), high.max(), color="#9a593a", alpha=.18, label="Measured at 50–70 N")
        for number, grid in pads["grids"].items():
            values = [report["fully_seated_bcc_line"][number]["calibrated_upper_stiffness_n_per_mm"],
                      *(row["calibrated_upper_stiffness_n_per_mm"] for row in grid["cases"].values())]
            panel.plot(settings, values, "o-", label=f"Grid {number}")
        panel.set(title="BCC fully seated fixtures", ylabel="Upper stiffness (N/mm)")
        panel.grid(axis="y", alpha=.2)
        panel.legend(frameon=False, fontsize=8)
    fig.savefig(destination, dpi=170)
    plt.close(fig)


def main():
    """@entry Compare paired loading slopes and bound BCC stiffness for the existing contact line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reuse-line-solves", action="store_true", help="reuse matching solved fixture decks")
    parser.add_argument("--verify-pads", action="store_true", help="also check 6 mm nodal strips on the head and supports")
    args = parser.parse_args()
    root, output = args.outputs_root, args.output_dir
    cross_path = root / "structural-lattice-cross-mode-shear/benchmark.json"
    cross = json.loads(cross_path.read_text())
    if cross["dataset"] != DATASET or tuple(cross["bending_force_window_n"]) != WINDOWS[0]:
        raise ValueError("the cross-mode report must share the benchmark and first bending window")
    measured_path = root / "structural-lattice-measurement-audit/benchmark.json"
    raw_measurements = measured_path.read_bytes()
    if sha256(raw_measurements).hexdigest() not in cross["input_report_sha256"].values():
        raise ValueError("the measurement audit differs from the one used by the cross-mode report")
    reference = json.loads(raw_measurements)
    sources = root / "structural-pla-lattice-transfer/source"
    measurements = {}
    for name in SHAPES:
        measured = read_experiment(sources / f"EF {name} PLA.xlsx", force_windows_n=WINDOWS)
        if measured["source_sha256"] != reference["measured"][name]["source_sha256"]:
            raise ValueError(f"{name} workbook differs from the cross-mode experiment")
        measurements[name] = {"source_sha256": measured["source_sha256"], **paired_slopes(measured["samples"])}
    fold = cross["refined_geometry_holdouts"]["BCC"]
    ratio = fold["selected_ratio"]
    material_ratio = float(ratio)
    modulus = cross["coupon_modulus_mpa"]
    fit = fold["fits_by_ratio"][ratio]
    scale = fit["material_compliance_scale"]
    fixture = fit["common_series_compliance_mm_per_n"]["bending"]
    fine = cross["bcc_bending_refinement"]
    check, pads = {}, {}
    bcc = np.asarray(measurements["BCC"]["stiffness_n_per_mm"])
    for number, source in (("5", BENDING_DECKS["BCC"][0]), ("6", FINE_BCC_DECK)):
        directory = root / source
        mesh = directory / "lattice-t10.msh"
        case = json.loads((directory / "t10-conditions.json").read_text())
        folder = output / f"round-{number}"
        conditions = rigid_fixture_conditions(case, modulus, material_ratio)
        test = solve_rigid_fixture(mesh, folder, "rigid-line", conditions, reuse=args.reuse_line_solves)
        raw = test["stiffness_n_per_mm"]
        upper = 1. / (scale / raw + fixture)
        uniform = fine["ratios"][ratio]["coarse_stiffness_n_per_mm" if number == "5" else "fine_stiffness_n_per_mm"]
        if raw < uniform * (1. - 1e-6) or (number == "6" and test["mesh_sha256"] != fine["fine_deck"]["reference_mesh_sha256"]):
            raise ValueError("the fully seated line must bound the uniform-load solution on the same deck")
        check[number] = {**test, "uniform_line_load_stiffness_n_per_mm": uniform,
                         "calibrated_upper_stiffness_n_per_mm": upper,
                         "specimens_above_bound_by_window": (bcc > upper).sum(axis=0).tolist()}
        print("BCC round", number, "rigid line", raw, "calibrated bound", upper, flush=True)
        if args.verify_pads:
            pads[number] = solve_pad_variants(mesh, case, folder, modulus, material_ratio, reuse=args.reuse_line_solves)
    if check["6"]["stiffness_n_per_mm"] > check["5"]["stiffness_n_per_mm"] * (1. + 1e-6):
        raise ValueError("the fully seated line stiffened after nested grid refinement")
    change_ranges = [row["compliance_change_range_um_per_n"] for row in measurements.values()]
    report = {"dataset": DATASET, "cross_mode_report_sha256": sha256(cross_path.read_bytes()).hexdigest(),
              "snapshot": {"calibration_geometries": fold["calibration_geometries"], "shear_ratio": material_ratio,
                           "material_compliance_scale": scale, "series_compliance_mm_per_n": fixture},
              "force_windows_n": WINDOWS, "measurements": measurements,
              "shared_compliance_change_intersects_all_specimen_ranges": max(r[0] for r in change_ranges) <= min(r[1] for r in change_ranges),
              "fully_seated_bcc_line": check}
    if args.verify_pads:
        report["fully_seated_bcc_pads"] = compare_pad_bounds(pads, check, scale, fixture, bcc)
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    plot_report(report, output / "comparison.png")


if __name__ == "__main__":
    main()

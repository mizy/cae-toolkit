#!/usr/bin/env python3
"""Check elastic compression predictions across two independent PLA print batches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.special import ellipe

from export_web_case import assemble_load_cases, resolve_material
from mesh_tet import tet10_from_hexes


SOURCE = "https://doi.org/10.3390/app14177673"
LENGTH_MM = 280.0
# Axial compression coupon moduli and Poisson ratio, Tables 5 and 6.
MODULI_MPA = {"PLA1": 2696.0, "PLA2": 3070.0}
POISSON = 0.325
WINDOW = (.20, .40)
MESH_LEVELS = {"base": (96, 16), "fine": (144, 26)}


def _section_radii(dimensions):
    major, minor, thickness = dimensions
    if not (np.isfinite(major) and 0 < minor <= major and 0 < thickness < minor**2 / (2 * major)):
        raise ValueError("ellipse wall thickness must stay below the minimum radius of curvature")
    return major / 2, minor / 2, thickness


def ellipse_profiles(dimensions, count):
    a, b, thickness = _section_radii(dimensions)
    radii = np.array([a, b])
    angles = np.arange(count) * (2 * np.pi / count)
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    outside = direction * radii
    normals = direction / radii
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return outside, outside - thickness * normals


def section_area(dimensions):
    """Exact area of the wall between an ellipse and its inward normal offset."""
    a, b, thickness = _section_radii(dimensions)
    perimeter = 4 * a * ellipe(1 - (b / a)**2)
    # The parallel perimeter falls by 2π times the offset distance.
    return float(thickness * (perimeter - np.pi * thickness))


def sweep_tube(dimensions, sectors, layers, *, wall_profile=None, axial_fractions=None):
    """Sweep a normal-offset annulus and share midside nodes between T10 cells."""
    if axial_fractions is None:
        height = (1 - np.cos(np.linspace(0, np.pi, layers + 1))) * (LENGTH_MM / 2)
    else:
        fractions = np.asarray(axial_fractions, dtype=float)
        if (fractions.shape != (layers + 1,) or fractions[0] != 0 or fractions[-1] != 1
                or not np.all(np.diff(fractions) > 0)):
            raise ValueError("axial fractions must increase strictly from 0 to 1 with one value per ring")
        height = fractions * LENGTH_MM
    outside, inside = ellipse_profiles(dimensions, sectors)
    if wall_profile is None:
        cross_sections = np.tile(np.vstack((outside, inside)), (layers + 1, 1))
    else:
        angles = np.arange(sectors) * (2 * np.pi / sectors)
        thickness = np.broadcast_to(wall_profile(height[:, None] / LENGTH_MM, angles[None, :]), (layers + 1, sectors))
        major, minor, mean = dimensions
        if (not np.isfinite(thickness).all() or np.any(thickness <= 0)
                or np.any(thickness >= minor**2 / (2 * major))):
            raise ValueError("wall profile exceeds the admissible ellipse offset")
        normals = (outside - inside) / mean
        interior = outside - thickness[..., None] * normals
        exterior = np.broadcast_to(outside, interior.shape)
        cross_sections = np.stack((exterior, interior), axis=1).reshape(-1, 2)
    points = np.column_stack((cross_sections, np.repeat(height, 2*sectors))) / 1000
    grid = np.arange(len(points)).reshape(layers + 1, 2, sectors)
    following = np.roll(grid, -1, axis=2)
    cells = np.stack((grid[:-1, 0], following[:-1, 0], grid[:-1, 1], following[:-1, 1],
                      grid[1:, 0], following[1:, 0], grid[1:, 1], following[1:, 1]), axis=-1)
    mesh, volume = tet10_from_hexes(points, cells, "mm", "elliptical-tube")
    return mesh, volume * 1e9 / LENGTH_MM


def loading_stiffness(case, window):
    force = np.asarray(case["force_n"])
    travel = np.asarray(case["platen_displacement_mm"])
    last = np.argmax(force) + 1
    rising, first = np.unique(np.maximum.accumulate(force[:last]), return_index=True)
    samples = np.linspace(*window, 31) * case["published_peak_n"]
    if samples[0] < rising[0] or samples[-1] > rising[-1]:
        raise ValueError("published curve does not span the requested force interval")
    shortening = np.interp(samples, rising, travel[first])
    compliance, offset = np.polyfit(samples, shortening, 1)
    residual = shortening - (compliance * samples + offset)
    if not np.isfinite(compliance) or compliance <= 0:
        raise ValueError("the published force interval has a non-positive compliance")
    return {"stiffness_n_per_mm": float(1 / compliance), "offset_mm": float(offset),
            "fit_r_squared": float(1 - np.sum(residual**2) / np.sum((shortening-shortening.mean())**2))}


def run_stiffness(dimensions, modulus, *, level="base", lock_platen=False, compliance=0):
    start = perf_counter()
    mesh, mesh_area = sweep_tube(dimensions, *MESH_LEVELS[level])
    mesh_seconds = perf_counter() - start
    material = resolve_material({"young_modulus_mpa": modulus, "poisson_ratio": POISSON})
    amount = 0.2
    prescribed = {"z": -amount, "x": 0, "y": 0} if lock_platen else {"z": -amount}
    cases = [{"name": "0.2 mm compression", "displacements": {"z_max": prescribed}}]
    opts = {"z_max": {"z": compliance}} if compliance else None
    start = perf_counter()
    result = assemble_load_cases("elliptical-tube", "mm", LENGTH_MM / MESH_LEVELS[level][1], 2, material, ["z_min"], [], cases,
                                 mesh=mesh, series_compliance=opts)
    solve_seconds = perf_counter() - start
    case, = result["cases"]
    drive, = case["displacement_reactions"]
    reaction = -drive["reaction_n"]["z"]
    if reaction <= 0 or case["relativeResidual"] > 1e-8 or case["integrated_loads"]["reference_force_balance"] > 1e-8:
        raise RuntimeError("the axial tube solve failed its force or equation check")
    analytic_area = section_area(dimensions)
    return {"stiffness_n_per_mm": reaction / amount, "elements": len(mesh.elements), "dofs": 3 * len(mesh.nodes),
            "mesh_area_mm2": mesh_area, "offset_section_area_mm2": analytic_area,
            "relative_mesh_area_error": mesh_area / analytic_area - 1,
            "uniaxial_reference_n_per_mm": analytic_area * modulus / LENGTH_MM,
            "mesh_seconds": mesh_seconds, "solve_seconds": solve_seconds,
            "solver": result["metadata"]["reference_solver"], "relative_residual": case["relativeResidual"]}


def score(records, window):
    grouped = {"all": list(records.values())}
    grouped.update({batch: [row for row in records.values() if row["batch"] == batch] for batch in MODULI_MPA})
    scores = {}
    for name, cases in grouped.items():
        measured = np.array([loading_stiffness(row["curve"], window)["stiffness_n_per_mm"] for row in cases])
        scores[name] = {}
        for model in cases[0]["predictions_n_per_mm"]:
            predicted = np.array([row["predictions_n_per_mm"][model] for row in cases])
            scores[name][model] = float(np.mean(np.abs(predicted / measured - 1)))
    return scores


def main():
    """@entry Compare two published PLA printing temperatures using their axial properties."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--transfer", type=Path, required=True, help="PLA+ corrugated tube fit for transfer sensitivity")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    experiment = json.loads(args.experiment.read_text())
    if experiment["source"] != SOURCE:
        raise ValueError("expected the McCann et al. elliptical tube dataset")
    fit = json.loads(args.transfer.read_text())["fit"]
    transfer_e = fit["series_fit_effective_e_mpa"]
    transfer_c = fit["series_fit_extra_compliance_mm_per_n"]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = {}
    for name, curve in experiment["cases"].items():
        modulus = MODULI_MPA[curve["batch"]]
        measured = run_stiffness(curve["measured_mm"], modulus)
        nominal = run_stiffness(curve["nominal_mm"], modulus)
        stiffness = measured["stiffness_n_per_mm"]
        transferred = stiffness * transfer_e / modulus
        records[name] = {"batch": curve["batch"], "curve": curve, "experiment": loading_stiffness(curve, WINDOW),
                         "measured_geometry": measured, "nominal_geometry": nominal,
                         "predictions_n_per_mm": {"measured_and_batch_coupon": stiffness,
                                                  "nominal_and_batch_coupon": nominal["stiffness_n_per_mm"],
                                                  "transfer_modulus_only": transferred,
                                                  "transfer_modulus_and_series": 1/(1/transferred + transfer_c)}}
        print(f"{name}: experiment {records[name]['experiment']['stiffness_n_per_mm']:.0f} N/mm, "
              f"batch-coupon FE {stiffness:.0f} N/mm", flush=True)
    checks = {}
    # These three instrumented specimens span the three aspect ratios in Figure 16.
    for name in ("EHS10", "EHS01", "EHS16"):
        case = records[name]
        base = case["measured_geometry"]["stiffness_n_per_mm"]
        modulus = MODULI_MPA[case["batch"]]
        dimensions = case["curve"]["measured_mm"]
        fine = run_stiffness(dimensions, modulus, level="fine")["stiffness_n_per_mm"]
        locked = run_stiffness(dimensions, modulus, lock_platen=True)["stiffness_n_per_mm"]
        checks[name] = {"relative_grid_change": fine / base - 1, "relative_platen_lock_change": locked / base - 1}
    direct = run_stiffness(records["EHS01"]["curve"]["measured_mm"], transfer_e, compliance=transfer_c)
    direct_difference = direct["stiffness_n_per_mm"] / records["EHS01"]["predictions_n_per_mm"]["transfer_modulus_and_series"] - 1
    assert abs(direct_difference) < 1e-8
    summary = {"source": SOURCE, "published_fit_window_peak_fraction": WINDOW,
               "tube_length_mm": LENGTH_MM, "measurement": "Published vector curves of upper-platen displacement",
               "coupon_moduli_mpa": MODULI_MPA, "poisson_ratio": POISSON,
               "transported_pla_plus_fit": {"e_mpa": transfer_e, "compliance_mm_per_n": transfer_c},
               "mape": score(records, WINDOW),
               "window_sensitivity": [{"window": window, "mape": score(records, window)} for window in ((.15, .35), (.25, .45))],
               "verification": checks, "direct_series_relative_difference": direct_difference,
               "median_measured_geometry_seconds": median(row["measured_geometry"]["mesh_seconds"] +
                                                            row["measured_geometry"]["solve_seconds"] for row in records.values()),
               "specimens": records}
    path = args.output_dir / "benchmark.json"
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(path)
    return int(any(abs(row["relative_grid_change"]) > .01 for row in checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())

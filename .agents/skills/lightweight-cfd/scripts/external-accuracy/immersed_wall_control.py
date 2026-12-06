"""@entry Compare two steady immersed-wall GPU runs with identical voxel occupancy."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import trimesh
from immersed_wall_audit import (
    audit,
    face_values,
    fnv1a64,
    read_snapshot,
    surface_quadrature,
)


def make_case(folder, name, offset, span_cells):
    cell = 0.01
    dt = 0.003
    cells = (96, 40, span_cells)
    # Keep uniform spacing and place the prism at the chosen lattice's midspan.
    edges = [cell * np.arange(n + 1) for n in cells]
    lengths = np.array([0.08, 0.06, 0.04])
    lower = np.array([0.36, 0.15, (span_cells * cell - lengths[2]) / 2])
    shear = np.array([[1, 0, 0], [0.5, 1, 0], [0, 0, 1]])
    transform = np.eye(4)
    transform[:3, :3] = shear
    transform[:3, 3] = lower + offset + shear @ (lengths / 2)
    mesh = trimesh.creation.box(extents=lengths, transform=transform)
    stl = folder / f"{name}.stl"
    stl.write_bytes(trimesh.exchange.stl.export_stl(mesh))
    mesh = trimesh.load_mesh(stl, file_type="stl", process=True)
    fingerprint = fnv1a64(stl.read_bytes())

    centres = [(e[1:] + e[:-1]) / 2 for e in edges]
    zz, yy, xx = np.meshgrid(*centres[::-1], indexing="ij")
    coordinates = np.stack((xx, yy, zz), axis=-1)
    local = (coordinates - (lower + offset)) @ np.linalg.inv(shear).T
    mask = ((local > 0) & (local < lengths)).all(axis=-1)
    flips = np.flatnonzero(np.diff(np.r_[False, mask.ravel(), False]))
    runs = np.column_stack((flips[::2], flips[1::2] - flips[::2]))
    points, _, areas = surface_quadrature(mesh.triangles, np.full(3, 0.92 * cell))
    case = {
        "version": 1,
        "grid_cells": cells,
        "cell_edges_m": [e.tolist() for e in edges],
        "cell_size_m": cell,
        "time_step_s": dt,
        "max_fractional_volume_imbalance_per_step": 0.0003 * dt,
        "density_kg_m3": 1.0,
        "kinematic_viscosity_m2_s": 0.003,
        "inlet_speed_m_s": 0.35,
        "inlet": "uniform",
        "pressure": "learned",
        "wall": "slip",
        "span": "full",
        "outlet_pressure_pa": 0.0,
        "geometry": {"type": "voxel_body", "solid_runs": runs.tolist()},
        "source_mesh": {
            "source_fnv1a64": fingerprint,
            "raster_fnv1a64": fnv1a64(mask.astype(np.uint8).tobytes()),
            "bounds_m": mesh.bounds.tolist(),
            "triangle_count": len(mesh.faces),
            "mesh_volume_m3": mesh.volume,
            "scale_to_m": 1.0,
            "cell_size_m": cell,
        },
        "immersed_wall": {
            "source_fnv1a64": fingerprint,
            "markers": np.column_stack((points, areas)).tolist(),
        },
    }
    path = folder / f"{name}.json"
    path.write_text(json.dumps(case))
    return path, stl, mask, points, areas


def run(binary, folder, name, case, stl, policy):
    record = folder / f"{name}-steady.json"
    with record.open("w") as output:
        subprocess.run([binary, "--steady", case, policy], stdout=output, check=True)
    settled = json.loads(record.read_text())["steady"]
    snapshot = folder / f"{name}.vtr"
    with snapshot.open("wb") as output:
        subprocess.run([binary, "--case", record, "--vtr"], stdout=output, check=True)
    wall, _, solid = audit(snapshot, stl)
    _, fields = read_snapshot(snapshot)
    return settled, wall, solid, face_values(fields)


def max_departure(steady, quantity):
    return max(
        check["max_departure"]
        for window in steady["windows"][-steady["policy"]["consecutive_windows"] :]
        for check in window["checks"]
        if check["quantity"] == quantity
    )


def unforced_wall_rms(stl):
    # Uniform streamwise flow is the steady solution in the empty slip tunnel.
    # Its projection on the virtual prism gives a no-wall comparison at the exact surface.
    mesh = trimesh.load_mesh(stl, file_type="stl", process=True)
    normal_fraction = mesh.face_normals[:, 0]
    normal_mse = float(np.average(normal_fraction**2, weights=mesh.area_faces))
    return {
        "normal_rms_over_inlet_speed": float(np.sqrt(normal_mse)),
        "tangential_rms_over_inlet_speed": float(np.sqrt(1 - normal_mse)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="native release executable")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--span-cells", type=int, choices=(8, 64), default=8)
    parser.add_argument("--max-steps", type=int, default=4000)
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=True)
    policy = folder / "steady-policy.json"
    policy.write_text(
        json.dumps(
            {
                "window_s": 0.24,
                "max_steps": args.max_steps,
                "relative_change": 0.004,
                "consecutive_windows": 3,
            }
        )
    )
    offset = np.array([0.003, -0.0005, 0.002])
    reference, reference_stl, reference_mask, reference_points, reference_areas = (
        make_case(folder, "reference", np.zeros(3), args.span_cells)
    )
    moved, moved_stl, moved_mask, moved_points, moved_areas = make_case(
        folder, "moved", offset, args.span_cells
    )
    np.testing.assert_array_equal(reference_mask, moved_mask)
    np.testing.assert_allclose(
        moved_points, reference_points + offset, atol=5e-8, rtol=0
    )
    np.testing.assert_allclose(moved_areas, reference_areas, atol=1e-11, rtol=0)
    ref, ref_wall, ref_solid, ref_faces = run(
        args.binary.resolve(), folder, "reference", reference, reference_stl, policy
    )
    shifted, shifted_wall, shifted_solid, shifted_faces = run(
        args.binary.resolve(), folder, "moved", moved, moved_stl, policy
    )
    np.testing.assert_array_equal(ref_solid, reference_mask)
    np.testing.assert_array_equal(shifted_solid, ref_solid)

    peak_face_difference = max(
        float(abs(a - b).max()) for a, b in zip(ref_faces, shifted_faces)
    )
    loads = ("drag_n", "lift_n")
    force_difference = [
        shifted["final_flow"][quantity] - ref["final_flow"][quantity]
        for quantity in loads
    ]
    departure = {
        quantity: max(max_departure(ref, quantity), max_departure(shifted, quantity))
        for quantity in ("face_velocity", "body_drag", "body_lift")
    }
    field_limit = max(0.0035, 2 * departure["face_velocity"])
    force_limit = max(
        2e-7, 2 * np.linalg.norm([departure["body_drag"], departure["body_lift"]])
    )
    checks = {
        "both_steady": ref["status"] == shifted["status"] == "settled",
        "reference_and_translated_stl_have_identical_raster": True,
        "field_difference_exceeds_steady_envelope": peak_face_difference > field_limit,
        "force_difference_exceeds_steady_envelope": bool(
            np.linalg.norm(force_difference) > force_limit
        ),
    }
    unforced = unforced_wall_rms(reference_stl)
    relative_wall_error = {}
    for label, wall in (("reference", ref_wall), ("moved", shifted_wall)):
        mass = wall["computational_mass_balance"]
        checks[f"{label}_conserves_computational_flux"] = (
            mass["all_boundary_to_all_cell_closes"]
            and mass["all_cell_divergence_within_projection_limit"]
        )
        surface = wall["regions"]["whole_stl_excluding_ground_contact"]
        relative_wall_error[label] = {
            component: surface[component]["rms_over_inlet_speed"]
            / unforced[f"{component}_rms_over_inlet_speed"]
            for component in ("normal", "tangential")
        }
        checks[f"{label}_wall_velocity_below_one_fifth_of_unforced"] = (
            max(relative_wall_error[label].values()) < 0.2
        )
    print(
        json.dumps(
            {
                "translation_m": offset.tolist(),
                "oblique_wall_normal_translation_m": float(
                    np.dot(offset, [-0.5, 1, 0]) / np.sqrt(1.25)
                ),
                "occupied_voxels": int(ref_solid.sum()),
                "peak_raw_face_velocity_difference_m_s": peak_face_difference,
                "velocity_difference_threshold_m_s": field_limit,
                "force_difference_n": dict(zip(loads, force_difference)),
                "force_difference_threshold_n": force_limit,
                "last_passing_windows_max_departure": departure,
                "reference_loads": {key: ref["final_flow"][key] for key in loads},
                "moved_loads": {key: shifted["final_flow"][key] for key in loads},
                "unforced_uniform_flow_on_virtual_stl": unforced,
                "wall_rms_velocity_fraction_of_unforced": relative_wall_error,
                "reference": ref_wall,
                "moved": shifted_wall,
                "checks": checks,
            },
            indent=2,
            allow_nan=False,
        )
    )
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

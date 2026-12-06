"""Probe native axial-case validation for the physical cold-plate and mixing-tee ports."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def coordinates(bounds, cells):
    physical_edges = [
        np.linspace(low, high, count + 1) for (low, high), count in zip(bounds, cells)
    ]
    centers = [(edges[:-1] + edges[1:]) / 2 for edges in physical_edges]
    return centers, [edges - edges[0] for edges in physical_edges]


def solid_runs(fluid):
    changes = np.diff((~fluid).ravel(), prepend=False, append=False)
    ranges = np.flatnonzero(changes).reshape((-1, 2))
    ranges[:, 1] -= ranges[:, 0]
    return ranges.tolist()


def candidate(edges, fluid, inlet_mask, inlet_speed, density, viscosity):
    # The axial API cannot express the remaining physical ports; these inputs exercise its validator.
    return {
        "version": 1,
        "grid_cells": list(reversed(fluid.shape)),
        "cell_edges_m": [axis.tolist() for axis in edges],
        "cell_size_m": float(min(np.diff(axis).min() for axis in edges) * 0.999),
        "time_step_s": 1e-6,
        "geometry": {"type": "voxel_body", "solid_runs": solid_runs(fluid)},
        "density_kg_m3": density,
        "kinematic_viscosity_m2_s": viscosity,
        "inlet_speed_m_s": inlet_speed,
        "wall": "no_slip",
        "inlet": "uniform",
        "span": "full",
        "outlet_pressure_pa": 0,
        "pressure": "learned",
        "axial_inlet_profile": inlet_mask.astype(float).ravel().tolist(),
    }


def verify_rejection(binary, path, case, expected, openings):
    path.write_text(json.dumps(case, separators=(",", ":")) + "\n")
    result = subprocess.run(
        [str(binary), "--case", str(path), "--steps", "1", "--json"],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode == 0 or result.stdout or expected not in result.stderr:
        raise RuntimeError(
            f"unexpected native validation for {path}: {result.returncode}, {result.stderr}, {result.stdout[:250]}"
        )
    return {
        "case_file": path.name,
        "returncode": result.returncode,
        "validated_steps": 0,
        "native_stderr": result.stderr.strip(),
        "raster_open_faces": openings,
    }


def cold_plate(binary, out, cells):
    geometry = json.loads((out / "geometry.json").read_text())
    (x, y, z), edges = coordinates(((0, 0.15), (0, 0.15), (0, 0.010)), cells)
    points = np.stack(np.meshgrid(z, y, x, indexing="ij"), axis=-1)[..., ::-1]
    reports = []
    for name, design in geometry.items():
        centerline = (
            np.asarray(design["figural_centerline_xyz_mm_left_to_right"])[:, [1, 0, 2]]
            / 1000
        )
        fluid = cKDTree(centerline).query(points)[0] < 0.003
        two_ports = fluid[:, :, 0]
        # In this diagnostic input, mark both open -x patches so validation reaches the missing +x outlet.
        case = candidate(edges, fluid, two_ports, 0.284, 997.5, 9.35e-7)
        reports.append(
            verify_rejection(
                binary,
                out / f"{name}-native-port-probe.json",
                case,
                "axial duct has no open outlet faces",
                {
                    "minus_x_port_left": int(two_ports[:, y < 0.075].sum()),
                    "minus_x_port_right": int(two_ports[:, y > 0.075].sum()),
                    "plus_x": int(fluid[:, :, -1].sum()),
                },
            )
        )
    return reports


def mixing_tee(binary, out, cells):
    manifest = json.loads((out / "manifest.json").read_text())
    main = manifest["geometry"]["main_cylinder"]
    branch = manifest["geometry"]["branch_cylinder"]
    radius_main = main["radius_m"]
    (x, y, z), edges = coordinates(
        (
            main["axial_bounds_m"],
            (-0.075, 0.075),
            (-0.075, branch["axial_bounds_m"][1]),
        ),
        cells,
    )
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    fluid = (zz**2 + yy**2 < radius_main**2) | (
        (zz > 0) & (xx**2 + yy**2 < branch["radius_m"] ** 2)
    )
    inlet = manifest["independent_checks"]["inlets"]["main"]
    case = candidate(
        edges,
        fluid,
        fluid[:, :, 0],
        inlet["bulk_speed_m_s"],
        inlet["density_kg_m3"],
        inlet["kinematic_viscosity_m2_s"],
    )
    return [
        verify_rejection(
            binary,
            out / "native-port-probe.json",
            case,
            "axial duct must be separated from the periodic z seam by solid cells",
            {
                "minus_x_main": int(fluid[:, :, 0].sum()),
                "plus_x_outlet": int(fluid[:, :, -1].sum()),
                "minus_z": int(fluid[0, :, :].sum()),
                "plus_z_branch": int(fluid[-1, :, :].sum()),
            },
        )
    ]


# @entry
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "out",
        type=Path,
        help="parent directory containing cold-plate and mixing-tee outputs",
    )
    parser.add_argument(
        "binary",
        type=Path,
        help="native lightweight-cfd binary with axial inlet support",
    )
    parser.add_argument(
        "--grid", type=int, nargs=3, metavar=("NX", "NY", "NZ"), default=(96, 40, 64)
    )
    args = parser.parse_args()
    binary = args.binary.resolve()
    binary_hash = hashlib.sha256(binary.read_bytes()).hexdigest()
    for name, check in (("cold-plate", cold_plate), ("mixing-tee", mixing_tee)):
        directory = args.out / name
        report = {
            "status": "rejected_at_native_case_validation",
            "native_binary_sha256": binary_hash,
            "grid_cells": args.grid,
            "results": check(binary, directory, args.grid),
            "solver_qois": None,
        }
        (directory / "native-preflight.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()

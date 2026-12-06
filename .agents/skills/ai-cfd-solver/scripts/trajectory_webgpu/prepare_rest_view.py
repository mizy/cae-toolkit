"""Bind the native uniform STL raster and a declared rest start without solving CFD."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from case_data import read_case, write_npz
from import_voxel_series import accepted_controls, faces
from prepare_obstacle_adaptive import augment

DIMENSIONS = (96, 40, 8)
VIEW_STRIDE = 2
N_INITIAL = 2048
L_REF_M = 0.14
U_REF_M_S = 1.0
A_REF_M2 = 0.0052


def raster(spec):
    """Expand native x-fast solid runs and check the stored raster fingerprint."""
    geometry = spec.get("geometry", {})
    if geometry.get("type") != "voxel_body" or not spec.get("source_mesh"):
        raise ValueError("Expected a native STL raster with recorded source mesh")
    mask = np.zeros(np.prod(DIMENSIONS), np.uint8)
    previous = 0
    for start, count in geometry["solid_runs"]:
        if (
            type(start) is not int
            or type(count) is not int
            or start < previous
            or count < 1
            or start + count > len(mask)
        ):
            raise ValueError("Invalid native solid run order or bounds")
        previous = start + count
        mask[start:previous] = 1
    if not mask.any() or np.count_nonzero(mask == 0) < N_INITIAL:
        raise ValueError("Expected a finite obstacle and enough fluid cells")
    fingerprint = 0xCBF29CE484222325
    for byte in mask.tobytes():
        fingerprint = ((fingerprint ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    if f"fnv1a64-{fingerprint:016x}" != spec["source_mesh"].get("raster_fnv1a64"):
        raise ValueError("Voxel occupancy differs from the recorded STL raster")
    return mask.astype(bool)


def prepare(case_path, mesh, output):
    """@entry Create label-free model input and an aligned browser query grid."""
    spec = json.loads(case_path.read_text())
    spacing_m = np.full(3, spec["cell_size_m"], dtype=float)
    nominal = float(np.float32(spec["inlet_speed_m_s"]))
    nu = float(np.float32(spec["kinematic_viscosity_m2_s"]))
    native_dt = float(np.float32(spec["time_step_s"]))
    if (
        spec["version"] != 1
        or tuple(spec.get("grid_cells") or DIMENSIONS) != DIMENSIONS
        or not np.allclose(spacing_m, 0.01, rtol=1e-7, atol=0)
        or not np.isclose(native_dt, 0.0025, rtol=1e-7, atol=0)
        or spec["span"] != "full"
        or spec["wall"] != "no_slip"
        or spec["inlet"] != "uniform"
        or spec["pressure"] != "baseline"
        or spec["outlet_pressure_pa"] != 0
        or any(
            spec.get(key) is not None
            for key in (
                "cell_edges_m",
                "initial_flow",
                "wake_pulse",
                "immersed_wall",
                "turbulence",
                "thermal",
            )
        )
        or not np.isfinite([nominal, nu]).all()
        or nominal < 0
        or nu <= 0
    ):
        raise ValueError(
            "Expected the baseline uniform, full-span native case from rest"
        )

    solid = raster(spec)
    origin = np.zeros(3)
    spacing = spacing_m / L_REF_M
    boundary, normals, areas, tags = faces(
        solid.reshape(DIMENSIONS, order="F"), origin, spacing, 1
    )
    fluid = np.flatnonzero(~solid)
    initial = np.random.default_rng(42).choice(fluid, N_INITIAL, replace=False)
    initial_xyz = (
        np.array(np.unravel_index(initial, DIMENSIONS, order="F")).T + 0.5
    ) * spacing
    steps = np.arange(0, 161, 8)
    times_s = steps * native_dt
    applied = nominal * np.minimum(steps / 60, 1)
    controls = np.zeros((len(steps) - 1, 5))
    controls[:, 0] = accepted_controls(steps, applied, DIMENSIONS, nominal, U_REF_M_S)

    nx, ny, nz = DIMENSIONS
    nx_view, ny_view = nx // VIEW_STRIDE, ny // VIEW_STRIDE
    tiles = (nz, ny_view, VIEW_STRIDE, nx_view, VIEW_STRIDE)
    wet = ~solid.reshape(tiles).any(axis=(2, 4)).ravel()
    if not wet.any():
        raise ValueError("No fully fluid block at the requested viewing resolution")
    spacing_view = spacing_m * [VIEW_STRIDE, VIEW_STRIDE, 1]
    z, y, x = np.indices((nz, ny_view, nx_view))
    centers = np.stack((x, y, z), axis=-1).reshape(-1, 3) + 0.5
    body = tags == 0

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder) / "fields.npz"
        write_npz(
            raw,
            validator=read_case,
            schema="ai-cfd-case-v1",
            bounds=[origin, spacing * np.array(DIMENSIONS)],
            boundary_xyz=boundary,
            normals=normals,
            areas=areas,
            tags=tags,
            load_mask=body,
            conditions=[np.log(U_REF_M_S * L_REF_M / nu), nominal / U_REF_M_S, 0, 0, 0],
            reference=[A_REF_M2 / L_REF_M**2, 1, 0, 0, 0, 1, 0],
            initial_xyz=initial_xyz,
            initial_values=np.zeros((N_INITIAL, 4), dtype=np.float32),
            volume_xyz=(centers[wet] * spacing_view / L_REF_M).astype(np.float32),
            wall_xyz=boundary[body],
            times=times_s * U_REF_M_S / L_REF_M,
            controls=controls,
        )
        augment(raw, mesh, case_path, L_REF_M, output / "field-case.npz")

    indices = np.flatnonzero(wet).astype("<u4").tobytes()
    (output / "wet-indices.u32").write_bytes(indices)
    view = {
        "dims": [nx_view, ny_view, nz],
        "origin_m": origin.tolist(),
        "spacing_m": spacing_view.tolist(),
        "times_s": times_s.tolist(),
        "velocity_scale_m_s": U_REF_M_S,
        "pressure_label": "Cp",
        "reference": "Native STL raster and declared rest with zero gauge pressure",
        "wet_indices_sha256": hashlib.sha256(indices).hexdigest(),
    }
    (output / "view.json").write_text(json.dumps(view, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    prepare(args.case, args.mesh, args.output)


if __name__ == "__main__":
    main()

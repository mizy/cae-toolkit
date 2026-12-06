"""Read solver VTI fields, check their MAC divergence and optionally compare two runs or an FP64 pressure solve."""

import argparse
import json
from pathlib import Path

import numpy as np
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLImageDataReader, vtkXMLRectilinearGridReader


def read_field(path):
    """Return metadata and arrays ordered [z, y, x] in SI, with vector components last."""
    rect = Path(path).suffix.lower() == ".vtr"
    reader = vtkXMLRectilinearGridReader() if rect else vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    image = reader.GetOutput()
    data = image.GetFieldData()
    manifest = data.GetArray("manifest_utf8")
    if not manifest:
        raise ValueError("missing CFD manifest")
    meta = json.loads(vtk_to_numpy(manifest).tobytes())
    if meta["format"] != "lightweight-cfd-field-v1":
        raise ValueError("unsupported field version")
    nx, ny, nz = meta["grid_cells"]
    assert image.GetDimensions() == (nx + 1, ny + 1, nz + 1)
    if rect:
        for coords, edge in zip(
            [image.GetXCoordinates(), image.GetYCoordinates(), image.GetZCoordinates()],
            meta["cell_edges_m"],
        ):
            np.testing.assert_array_equal(vtk_to_numpy(coords), edge)
    else:
        np.testing.assert_allclose(
            image.GetSpacing(), meta["spacing_m"], atol=0, rtol=1e-7
        )
        np.testing.assert_array_equal(image.GetOrigin(), meta["origin_m"])
    np.testing.assert_allclose(
        data.GetArray("TimeValue").GetValue(0), meta["time_s"], atol=1e-14
    )
    cells = image.GetCellData()
    arrays = {}
    for index in range(cells.GetNumberOfArrays()):
        a = cells.GetArray(index)
        n = a.GetNumberOfComponents()
        shape = (nz, ny, nx) if n == 1 else (nz, ny, nx, n)
        arrays[a.GetName()] = vtk_to_numpy(a).reshape(shape)
    for name, info in meta["mac_faces"].items():
        arrays[name] = vtk_to_numpy(data.GetArray(name)).reshape(info["shape_zyx"])
    if array := data.GetArray("inlet_open_fraction"):
        arrays["inlet_open_fraction"] = vtk_to_numpy(array).reshape(nz, ny)
    return meta, arrays


def inspect(meta, arrays):
    case = meta["run"]["case"]
    nx, ny, nz = meta["grid_cells"]
    h = np.float64(case["cell_size_m"])
    fluid = arrays["solid_mask"] == 0
    np.testing.assert_array_equal(~fluid, arrays["solid_mask"])
    assert meta["step"] == meta["run"]["steps"]
    np.testing.assert_allclose(
        meta["time_s"], meta["step"] * case["time_step_s"], rtol=1e-7
    )
    u, v, w = [
        arrays[name].astype(float)
        for name in ("u_xface_m_s", "v_yface_m_s", "w_zface_m_s")
    ]
    assert (
        u.shape == (nz, ny, nx + 1)
        and v.shape == (nz, ny + 1, nx)
        and w.shape == (nz + 1, ny, nx)
    )
    for arr in arrays.values():
        assert np.isfinite(arr).all()
    if case["inlet"] == "pressure":
        np.testing.assert_allclose(
            u[:, :, 0].mean(), meta["accepted_inlet_m_s"], rtol=3e-6, atol=1e-9
        )
    else:
        target = case["inlet_speed_m_s"]
        for change in meta["run"]["changes"]:
            target = change.get("inlet_speed_m_s", target)
        inlet = target * min(1, meta["step"] / 60)
        profile = np.ones(ny)
        if case.get("axial_inlet_profile") is not None:
            profile = np.asarray(case["axial_inlet_profile"]).reshape(nz, ny)
        elif case["inlet"] == "parabolic":
            if meta.get("cell_edges_m"):
                y = np.asarray(meta["cell_edges_m"][1], dtype=float)
                lo, hi = y[:-1] / y[-1], y[1:] / y[-1]
                profile = 3 * (lo + hi) - 2 * (lo * lo + lo * hi + hi * hi)
            else:
                eta = (np.arange(ny) + 0.5) / ny
                profile = 6 * eta * (1 - eta)
        np.testing.assert_allclose(
            u[:, :, 0],
            np.broadcast_to(inlet * profile, (nz, ny)),
            rtol=1e-7,
            atol=3 * np.finfo("f").eps * abs(inlet),
        )
    np.testing.assert_array_equal(v[:, [0, -1], :], 0)
    if case.get("wind_tunnel"):
        np.testing.assert_array_equal(w[[0, -1]], 0)
    else:
        np.testing.assert_array_equal(w[0], w[-1])
    # Direct forcing projects the fluid continued through the enclosed STL.
    projected = np.ones_like(fluid) if case.get("immersed_wall") else fluid
    for low, high in [
        (u[:, :, :-1], u[:, :, 1:]),
        (v[:, :-1], v[:, 1:]),
        (w[:-1], w[1:]),
    ]:
        np.testing.assert_array_equal(low[~projected], 0)
        np.testing.assert_array_equal(high[~projected], 0)
    center = (
        np.stack(
            [u[:, :, 1:] + u[:, :, :-1], v[:, 1:] + v[:, :-1], w[1:] + w[:-1]], axis=-1
        )
        * 0.5
    )
    np.testing.assert_allclose(center, arrays["velocity_m_s"], rtol=1e-7)
    kinematic = arrays["kinematic_pressure_m2_s2"].astype(float)
    pressure = kinematic * case["density_kg_m3"] + case["outlet_pressure_pa"]
    np.testing.assert_allclose(
        pressure[fluid],
        arrays["pressure_pa"][fluid],
        atol=3
        * np.finfo("f").eps
        * (abs(case["outlet_pressure_pa"]) + np.max(abs(pressure))),
        rtol=1e-7,
    )
    edges = meta.get("cell_edges_m")
    if edges:
        dx, dy, dz = [np.diff(e) for e in edges]
        dy, dz = dy[None, :, None], dz[:, None, None]
    else:
        dx = dy = dz = h
    fluid_volume = 1.0
    if "fluid_volume_fraction" in arrays:
        volume = arrays["fluid_volume_fraction"]
        np.testing.assert_array_equal(volume > 0, fluid)
        faces = arrays["positive_face_open_fraction"]
        area_x = np.concatenate((arrays["inlet_open_fraction"][..., None], faces[..., 0]), axis=2)
        area_y = np.pad(faces[..., 1], ((0, 0), (1, 0), (0, 0)))
        area_z = np.concatenate((faces[-1:, ..., 2], faces[..., 2]), axis=0)
        for velocity, fraction in ((u, area_x), (v, area_y), (w, area_z)):
            np.testing.assert_array_equal(velocity[fraction == 0], 0)
        u, v, w = u * area_x, v * area_y, w * area_z
        fluid_volume = np.where(fluid, volume, 1.0)
    div = np.diff(u, axis=2) / dx + np.diff(v, axis=1) / dy + np.diff(w, axis=0) / dz
    div = div / fluid_volume
    rounding = (
        8 * np.finfo("f").eps * max(np.max(abs(u)), np.max(abs(v)), np.max(abs(w))) / h
    )
    if "fluid_volume_fraction" in arrays:
        rounding /= fluid_volume.min()
    np.testing.assert_allclose(
        div, arrays["divergence_s_inv"], rtol=1e-6, atol=rounding
    )
    peak = np.max(abs(div[fluid]))
    assert peak <= meta["divergence_tolerance_s_inv"] + rounding
    np.testing.assert_allclose(
        peak, meta["max_abs_fluid_divergence_s_inv"], atol=rounding, rtol=1e-6
    )
    assert np.max(abs(div[projected])) <= meta["divergence_tolerance_s_inv"] + rounding
    area = dy * dz
    boundary = ((u[:, :, -1:] - u[:, :, :1]) * area).sum()
    closure = abs((div * fluid_volume * projected * area * dx).sum() - boundary)
    assert closure <= 1e-12 * max(1, (abs(u) * area).sum())
    pcm = bool(case.get("thermal", {}).get("melting"))
    assert ("temperature_k" in arrays) == bool(case.get("thermal"))
    assert ("liquid_fraction" in arrays) == pcm
    if pcm:
        fraction = arrays["liquid_fraction"]
        np.testing.assert_array_equal(fraction[fluid], -1)
        assert ((fraction[~fluid] >= 0) & (fraction[~fluid] <= 1)).all()
    return {
        "fluid_cells": int(fluid.sum()),
        "max_abs_div_s_inv": float(peak),
        "net_outward_flow_m3_s": float(boundary),
        "integrated_divergence_minus_boundary_abs_m3_s": float(closure),
    }


def compare_cpu(meta, arrays):
    from check_refinement import Channel
    from check_volume_reference import rollout

    case = meta["run"]["case"]
    if meta.get("cell_edges_m"):
        raise ValueError("the independent FP64 flow solver requires a uniform lattice")
    steps = meta["step"]
    if steps == 0 or (
        case["inlet"] != "pressure" and (case.get("thermal") or {}).get("buoyancy")
    ):
        raise ValueError(
            "CPU flow comparison requires positive elapsed time and no buoyancy"
        )
    changes = {
        row["step"]: row["inlet_speed_m_s"]
        for row in meta["run"]["changes"]
        if "inlet_speed_m_s" in row
    }
    if case["inlet"] == "pressure":
        from reference_pressure_ports import PressureChannel, physical_mask

        mask = physical_mask(case)
        oracle = PressureChannel(case, mask)
        for _ in range(steps):
            oracle.step()
        shape = arrays["solid_mask"].shape
        p = np.broadcast_to(oracle.q, shape)
        faces = np.broadcast_to(oracle.velocity[:, :, :, 1:], (3, *shape))
        mask = np.broadcast_to(mask, shape)
        inlet_rms = float(
            np.sqrt(
                np.mean(
                    (arrays["u_xface_m_s"][:, :, 0] - oracle.velocity[0, :, :, 0]) ** 2
                )
            )
        )
    elif case["geometry"]["type"] == "voxel_body":
        flow_case = {k: v for k, v in case.items() if k != "thermal"}
        ref = next(
            rollout(flow_case, [steps], include_fields=True, inlet_changes=changes)
        )
        mask, p, faces = ref["solid"], ref["kinematic"], ref["faces"]
    else:
        channel = Channel(1, True, case)
        speed = case["inlet_speed_m_s"]
        for step in range(1, steps + 1):
            speed = changes.get(step, speed)
            channel.step(speed * min(1, step / 60))
        shape = arrays["solid_mask"].shape
        mask = np.broadcast_to(channel.solid, shape)
        p = np.broadcast_to(channel.p, shape)
        faces = np.zeros((3, *shape))
        faces[:2] = channel.u[:, None]
    np.testing.assert_array_equal(mask, arrays["solid_mask"])
    wet = ~mask
    delta_p = (arrays["kinematic_pressure_m2_s2"][wet] - p[wet]) * case["density_kg_m3"]
    stored = [
        arrays["u_xface_m_s"][:, :, 1:],
        arrays["v_yface_m_s"][:, 1:, :],
        arrays["w_zface_m_s"][1:],
    ]
    return {
        **(
            {"left_boundary_face_rms_m_s": inlet_rms}
            if case["inlet"] == "pressure"
            else {}
        ),
        "fluid_pressure_rms_pa": float(np.sqrt(np.mean(delta_p**2))),
        "positive_face_rms_m_s": [
            float(np.sqrt(np.mean((a[wet] - b[wet]) ** 2)))
            for a, b in zip(stored, faces)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument(
        "--compare", type=Path, help="same case, controls, batches and solver revision"
    )
    parser.add_argument(
        "--cpu-flow",
        action="store_true",
        help="run the independent same-grid FP64 flow reference",
    )
    args = parser.parse_args()
    meta, arrays = read_field(args.field)
    result = dict(
        revision=meta["solver_revision"], step=meta["step"], **inspect(meta, arrays)
    )
    if args.compare:
        other, values = read_field(args.compare)
        inspect(other, values)
        assert other["run"]["case"] == meta["run"]["case"]
        for key in ("solver_revision", "step", "accepted_batches_fnv1a64"):
            assert other[key] == meta[key]
        assert arrays.keys() == values.keys()
        np.testing.assert_array_equal(arrays["solid_mask"], values["solid_mask"])
        result["max_component_delta"] = {
            name: float(np.max(abs(a.astype(float) - values[name])))
            for name, a in arrays.items()
        }
    if args.cpu_flow:
        result["independent_flow"] = compare_cpu(meta, arrays)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

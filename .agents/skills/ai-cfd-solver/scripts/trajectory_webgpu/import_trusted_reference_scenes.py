"""@entry Import trusted Flow360 and OpenFOAM fields into workbench archives."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pack_workbench_result import write_result


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_unstructured(path):
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def flow360_midsection(source, output, size):
    source = Path(source).resolve()
    flow = json.loads((source / "flow360.json").read_text())
    settings = json.loads((source / "simulation.json").read_text())["operating_condition"]
    mach = float(flow["freestream"]["Mach"])
    speed = float(settings["velocity_magnitude"]["value"])
    sound_speed = speed / mach
    if not 0 < mach < 1 or not np.isfinite(speed):
        raise ValueError("Invalid Flow360 operating condition")

    volume = read_unstructured(source / "volume_proc0.vtu")
    points = vtk_to_numpy(volume.GetPoints().GetData())
    lower, upper = points.min(axis=0), points.max(axis=0)
    plane_y = float(np.median(points[:, 1]))
    nx, nz = size
    xs = np.linspace(lower[0], upper[0], nx)
    zs = np.linspace(lower[2], upper[2], nz)
    x_grid, z_grid = np.meshgrid(xs, zs, indexing="xy")
    queries = np.column_stack((x_grid.ravel(), np.full(x_grid.size, plane_y), z_grid.ravel()))

    query_points = vtk.vtkPoints()
    query_points.SetData(numpy_to_vtk(queries, deep=True))
    query = vtk.vtkPolyData()
    query.SetPoints(query_points)
    probe = vtk.vtkProbeFilter()
    probe.SetInputData(query)
    probe.SetSourceData(volume)
    probe.Update()
    sampled = probe.GetOutput()
    valid = vtk_to_numpy(sampled.GetPointData().GetArray("vtkValidPointMask")).astype(bool)
    velocity = vtk_to_numpy(sampled.GetPointData().GetArray("velocity"))
    pressure = vtk_to_numpy(sampled.GetPointData().GetArray("p"))
    values = np.column_stack((
        velocity[:, 0],
        velocity[:, 2],
        velocity[:, 1],
        (pressure - 1.0 / 1.4) * (2.0 / mach**2),
    )).astype("<f4")
    values = values[valid]
    ids = np.flatnonzero(valid).astype("<u4")
    view = {
        "dims": [nx, nz, 1],
        "origin_m": [float(lower[0]), float(lower[2]), 0.0],
        "spacing_m": [float((upper[0] - lower[0]) / nx), float((upper[2] - lower[2]) / nz), 1.0],
        "times_s": [0.0],
        "velocity_scale_m_s": sound_speed,
        "pressure_label": "Cp",
        "planar": True,
        "inlet_axis": 0,
        "inlet_sign": 1,
        "reference": "Flow360 SST midplane sampled on a uniform display grid",
    }
    write_result(
        output,
        "Windsor 车体 · Flow360 SST 中截面",
        view,
        ids,
        [("flow360", "Flow360 SST 场", values[None])],
        detail=f"Flow360 SST · {velocity.shape[0]:,} 个原生中截面点 · 入口 {speed:g} m/s",
    )
    (Path(output) / "source.json").write_text(json.dumps({
        "format": "ai-cfd-trusted-reference-source-v1",
        "solver": "Flow360",
        "scope": "Windsor half-domain SST midplane",
        "inlet_m_s": speed,
        "mach": mach,
        "sound_speed_m_s": sound_speed,
        "source": str(source),
        "volume_sha256": digest(source / "volume_proc0.vtu"),
        "flow360_sha256": digest(source / "flow360.json"),
        "sample_points": int(velocity.shape[0]),
        "display_fluid_points": int(valid.sum()),
    }, indent=2) + "\n")
    return {"name": "flow360-windsor-midsection", "points": int(valid.sum())}


def openfoam_volume(case_file, output, size):
    import pyvista as pv

    case_file = Path(case_file).resolve()
    case = case_file.parent
    reader = pv.OpenFOAMReader(str(case_file))
    reader.cell_to_point_creation = True
    reader.set_active_time_value(reader.time_values[-1])
    reader.reader.Update()
    blocks = reader.reader.GetOutput()
    internal = pv.wrap(blocks.GetBlock(0))
    lower = np.asarray(internal.bounds[::2], dtype=float)
    upper = np.asarray(internal.bounds[1::2], dtype=float)
    dims = np.asarray(size, dtype=int)
    spacing = (upper - lower) / np.maximum(dims - 1, 1)
    image = pv.ImageData(
        dimensions=tuple(dims),
        spacing=tuple(spacing),
        origin=tuple(lower),
    )
    sampled = image.sample(internal)
    valid = np.asarray(sampled["vtkValidPointMask"], dtype=bool)
    velocity = np.asarray(sampled["U"], dtype=np.float64)
    pressure = np.asarray(sampled["p"], dtype=np.float64)
    freestream = 40.0
    values = np.column_stack((velocity, pressure / (0.5 * freestream**2))).astype("<f4")[valid]
    ids = np.flatnonzero(valid).astype("<u4")
    view = {
        "dims": dims.tolist(),
        "origin_m": lower.tolist(),
        "spacing_m": spacing.tolist(),
        "times_s": [0.0],
        "velocity_scale_m_s": 1.0,
        "pressure_label": "Cp",
        "inlet_axis": 0,
        "inlet_sign": 1,
        "reference": "OpenFOAM v1912 SIMPLE k-omega SST",
    }
    surface = case / "constant/triSurface/ahmed.stl"
    write_result(
        output,
        "Ahmed 35° · OpenFOAM v1912",
        view,
        ids,
        [("openfoam", "OpenFOAM SST 场", values[None])],
        detail=f"OpenFOAM v1912 · SIMPLE k-ω SST · 入口 {freestream:g} m/s · 第 {reader.time_values[-1]:g} 次迭代",
        surface=surface if surface.exists() else None,
    )
    final_time = int(reader.time_values[-1])
    (Path(output) / "source.json").write_text(json.dumps({
        "format": "ai-cfd-trusted-reference-source-v1",
        "solver": "OpenFOAM v1912 simpleFoam",
        "cases": "Ahmed body 35 degree separation",
        "inlet_m_s": freestream,
        "pseudo_step": final_time,
        "source": str(case_file),
        "u_sha256": digest(case / str(final_time) / "U"),
        "p_sha256": digest(case / str(final_time) / "p"),
        "mesh_sha256": digest(case / "constant/polyMesh/points"),
        "surface_sha256": digest(surface) if surface.exists() else None,
        "display_fluid_points": int(valid.sum()),
    }, indent=2) + "\n")
    return {"name": "openfoam-ahmed35", "points": int(valid.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="kind", required=True)
    flow = sub.add_parser("flow360-midsection")
    flow.add_argument("source", type=Path)
    flow.add_argument("output", type=Path)
    flow.add_argument("--size", nargs=2, type=int, default=(96, 48))
    foam = sub.add_parser("openfoam-volume")
    foam.add_argument("case_file", type=Path)
    foam.add_argument("output", type=Path)
    foam.add_argument("--size", nargs=3, type=int, default=(64, 16, 24))
    args = parser.parse_args()
    if args.kind == "flow360-midsection":
        result = flow360_midsection(args.source, args.output, args.size)
    else:
        result = openfoam_volume(args.case_file, args.output, args.size)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()

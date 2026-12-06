"""@entry Generate a graded-grid case for the 25-degree Ahmed body with an immersed STL wall by default."""

import argparse
import json
from pathlib import Path

import numpy as np

from stl_wall_quadrature import wall_markers


def graded(length, cells, density):
    x = np.linspace(0.0, length, 8193)
    spacing = np.interp(x, *np.array(density).T)
    measure = np.r_[
        0.0, np.cumsum(0.5 * (1 / spacing[1:] + 1 / spacing[:-1]) * np.diff(x))
    ]
    return np.interp(np.linspace(0, measure[-1], cells + 1), measure, x)


def registered_source(x, y, z, h):
    """Read the registered benchmark STL and classify the requested cell centres."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    path = Path(__file__).resolve().parents[1] / "web/samples/ahmed-standard-25.stl"
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.Update()
    surface = reader.GetOutput()
    if not surface.GetNumberOfCells() or not vtk.vtkSelectEnclosedPoints.IsSurfaceClosed(surface):
        raise ValueError(f"expected a closed triangle surface at {path}")
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]), deep=True))
    query = vtk.vtkPolyData()
    query.SetPoints(points)
    inside = vtk.vtkSelectEnclosedPoints()
    inside.SetInputData(query)
    inside.SetSurfaceData(surface)
    inside.SetTolerance(1e-9)
    inside.Update()
    body = vtk_to_numpy(inside.GetOutput().GetPointData().GetArray("SelectedPoints")).reshape(xx.shape)
    mass = vtk.vtkMassProperties()
    mass.SetInputData(surface)
    bounds = np.asarray(surface.GetBounds()).reshape(3, 2).T.tolist()

    def fingerprint(data):
        value = 0xcbf29ce484222325
        for byte in data:
            value = ((value ^ byte) * 0x100000001b3) & 0xffffffffffffffff
        return f"fnv1a64-{value:016x}"

    return body, {
        "source_fnv1a64": fingerprint(path.read_bytes()),
        "raster_fnv1a64": fingerprint(body.tobytes()),
        "bounds_m": bounds, "triangle_count": surface.GetNumberOfCells(),
        "mesh_volume_m3": mass.GetVolume(), "scale_to_m": 1.0, "cell_size_m": h,
    }, surface


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--align-clearance",
        action="store_true",
        help="place the nearest vertical face exactly on the 50 mm underbody floor",
    )
    wall = parser.add_mutually_exclusive_group()
    wall.add_argument(
        "--voxel-wall", action="store_true", help="use the registered STL's voxel-wall baseline"
    )
    wall.add_argument(
        "--legacy-analytic", action="store_true", help="reproduce the historical analytic shape without supports"
    )
    parser.add_argument("--smagorinsky", type=float, metavar="CS", help="enable static SGS with the specified coefficient")
    parser.add_argument(
        "--quadratic-wall", action="store_true", help="use a two-strip molecular gradient at grid-aligned walls"
    )
    parser.add_argument(
        "--nose-grid", choices=("frozen", "rerasterized"),
        help="quarter the axial spacing over the rounded nose at fixed cell count; "
             "retain the stock voxel shape or sample the reference nose on the new grid",
    )
    args = parser.parse_args()
    if args.smagorinsky is not None and not 0 < args.smagorinsky <= 1:
        parser.error("choose 0 < Cs <= 1")
    length, height, width, clearance = 1.044, 0.288, 0.389, 0.050
    nose, aft, center = 2 * length, 3 * length, 0.935
    slant = 0.222 * np.cos(np.deg2rad(25))
    axes = [
        graded(
            8 * length,
            96,
            [
                (0, 0.38),
                (nose - 0.45, 0.12),
                (nose - 0.08, 0.025),
                (nose + 0.10, 0.025),
                (nose + 0.35, 0.08),
                (aft - slant - 0.13, 0.04),
                (aft - slant, 0.016),
                (aft + 0.11, 0.016),
                (aft + 0.48, 0.032),
                (aft + 0.90, 0.060),
                (aft + 1.9, 0.18),
                (8 * length, 0.6),
            ],
        ),
        graded(
            1.4,
            40,
            [
                (0, 0.009),
                (0.055, 0.009),
                (0.12, 0.024),
                (0.24, 0.016),
                (0.338, 0.010),
                (0.38, 0.012),
                (0.49, 0.035),
                (0.72, 0.095),
                (1.4, 0.18),
            ],
        ),
        graded(
            1.87,
            64,
            [
                (0, 0.12),
                (0.48, 0.065),
                (0.65, 0.025),
                (0.74, 0.009),
                (0.79, 0.013),
                (center, 0.031),
                (1.08, 0.013),
                (1.13, 0.009),
                (1.22, 0.025),
                (1.39, 0.065),
                (1.87, 0.12),
            ],
        ),
    ]
    if args.align_clearance:
        y_edges = axes[1]
        old = y_edges[np.argmin(np.abs(y_edges - clearance))]
        anchor = y_edges[np.searchsorted(y_edges, 0.12)]
        below = y_edges <= anchor
        y_edges[below] = np.interp(
            y_edges[below], [0.0, old, anchor], [0.0, clearance, anchor]
        )
    stock_x = axes[0]
    if args.nose_grid:
        # Five stock cells cover the full nose radius. Source the extra faces
        # from the prismatic body section and the downstream tunnel.
        remove = [22, 24, 26, 28, 30, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86]
        add = stock_x[15:20, None] + np.diff(stock_x)[15:20, None] * [0.25, 0.5, 0.75]
        axes[0] = np.sort(np.r_[np.delete(stock_x, remove), add.ravel()])
    x, y, z = [0.5 * (a[1:] + a[:-1]) for a in axes]
    if args.nose_grid == "frozen":
        i = np.searchsorted(stock_x, x) - 1
        x = (stock_x[i] + stock_x[i + 1]) / 2
    h = float(min(np.diff(a.astype("f")).min() for a in axes))
    source = None
    if args.legacy_analytic:
        Z, Y, X = np.meshgrid(z - center, y - clearance, x - nose, indexing="ij")
        body = (X > 0) & (X < length) & (abs(Z) < width / 2) & (Y >= 0) & (Y < height)
        r = 0.1
        front = np.sqrt(np.maximum(0, r * r - np.maximum(0, r - X) ** 2))
        body &= (X >= r) | (
            (abs(Z) <= width / 2 - r + front) & (Y >= r - front) & (Y <= height - r + front)
        )
        body &= Y <= height - np.maximum(0, X - (length - slant)) * np.tan(np.deg2rad(25))
    else:
        body, source, surface = registered_source(x, y, z, h)
    flips = np.flatnonzero(np.diff(np.r_[False, body.ravel(), False]))
    runs = np.column_stack([flips[::2], flips[1::2] - flips[::2]])
    dt = 0.00005
    case = {
        "version": 1,
        "grid_cells": [96, 40, 64],
        "cell_edges_m": [a.tolist() for a in axes],
        "cell_size_m": h,
        "time_step_s": dt,
        "max_fractional_volume_imbalance_per_step": dt * 1.5,
        "geometry": {"type": "voxel_body", "solid_runs": runs.tolist()},
        "density_kg_m3": 1.225,
        "kinematic_viscosity_m2_s": 0.000015,
        "inlet_speed_m_s": 40.0,
        "inlet": "uniform",
        "wall": "ground",
        "span": "full",
        "outlet_pressure_pa": 0.0,
        "pressure": "learned",
    }
    if source is not None:
        case["source_mesh"] = source
        if not args.voxel_wall:
            from vtk.util.numpy_support import vtk_to_numpy

            vertices = vtk_to_numpy(surface.GetPoints().GetData())
            faces = vtk_to_numpy(surface.GetPolys().GetConnectivityArray()).reshape(-1, 3)
            case["immersed_wall"] = {
                "source_fnv1a64": source["source_fnv1a64"],
                "markers": wall_markers(vertices[faces], axes),
            }
    if args.quadratic_wall:
        case["wall_flux"] = "quadratic"
    if args.smagorinsky is not None:
        case["turbulence"] = {"model": "smagorinsky", "coefficient": args.smagorinsky}
    args.output.write_text(json.dumps(case, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

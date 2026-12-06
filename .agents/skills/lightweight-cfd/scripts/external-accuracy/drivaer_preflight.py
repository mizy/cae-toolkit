"""@entry Audit the Loughborough DrivAer Fastback reference and prepare a labelled surrogate."""

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ahmed_case import graded

ARTICLE = "https://www.mdpi.com/2311-5521/5/4/236"
DATASET = "https://repository.lboro.ac.uk/articles/dataset/DrivAer_Experimental_Aerodynamic_Dataset/12881213"
TUM = "https://www.epc.ed.tum.de/en/aer/research-groups/automotive/drivaer/download/"
ECARA = "https://www.ecara.org/drivaer"
SURROGATE = "https://lsdyna.ansys.com/drivaer/"
GEOMETRY_MEMBER = "F_D_wM_wW.key"
GEOMETRY_SHA256 = "eda7a3172be725bb79351c5101c47b82a013928de960f66e890704a6c27ea873"
MEAN_MD5 = "9b8d0f866bc2baf7de2516aae35dca66"
TUNNEL_MD5 = "b0aa518a06cb08e10092721ce48ae193"
PIV_COLUMNS = (0, 1, 2, 3, 4)
SOLVER_ORIGIN = np.array([1.5388, 0.0, 0.96])
GRID = (96, 40, 64)
FORCE_COLUMNS = {
    "freestream_m_s": "Freestream Velocity (m/s)",
    "density_kg_m3": "Air Density (kg/m^3)",
    "drag_n": "Drag Force (N)",
    "lift_n": "Lift Force (N)",
    "cd": "Drag Coefficient",
    "cl": "Lift Coefficient",
    "cmy": "Pitch Coefficient",
    "frontal_area_m2": "Frontal Area (m^2)",
    "wheelbase_m": "Wheelbase Length (m)",
}


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def digest(path, algorithm="sha256"):
    with path.open("rb") as source:
        return hashlib.file_digest(source, algorithm).hexdigest()


def checked_zip(path, md5):
    if digest(path, "md5") != md5:
        raise ValueError(f"original Figshare MD5 differs at {path}")
    return zipfile.ZipFile(path)


def reference_preflight(source, output):
    with checked_zip(source / "mean-results.zip", MEAN_MD5) as mean:
        members = {}
        for path in mean.namelist():
            name = Path(path).name
            if name.startswith("FASTBACK_") and name.endswith(".csv"):
                members[name] = path
                (output / name).write_bytes(mean.read(path))
    with checked_zip(source / "tunnel-cad.zip", TUNNEL_MD5) as tunnel:
        tunnel_members = sorted(
            name for name in tunnel.namelist() if name.endswith(".stl")
        )
    with (output / "FASTBACK_Force.csv").open(newline="") as stream:
        runs = {}
        for row in csv.DictReader(stream):
            run = {key: float(row[column]) for key, column in FORCE_COLUMNS.items()}
            run["clf"] = 0.5 * run["cl"] + run["cmy"]
            run["clr"] = 0.5 * run["cl"] - run["cmy"]
            runs[row["PIV Plane"]] = run
    if len(runs) != 8:
        raise ValueError(
            f"expected eight independent Fastback balance averages, got {len(runs)}"
        )
    scale = {}
    for key in ("cd", "cl", "clf", "clr"):
        values = np.asarray([run[key] for run in runs.values()])
        scale[key] = {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
        }
    piv = {}
    for name in sorted(members):
        if not name.endswith("_FlowField.csv"):
            continue
        points = np.loadtxt(
            output / name, delimiter=",", skiprows=1, usecols=PIV_COLUMNS
        )
        valid = np.isfinite(points).all(axis=1) & (points[:, 3:] != -9999).all(axis=1)
        plane = points[valid]
        piv[name] = {
            "archive_member": members[name],
            "sha256": digest(output / name),
            "rows": len(points),
            "valid_rows": len(plane),
            "valid_bounds_xyz_m": [
                plane[:, :3].min(axis=0).tolist(),
                plane[:, :3].max(axis=0).tolist(),
            ],
            "measured_reverse_u_fraction": float(np.mean(plane[:, 3] < 0)),
        }
    result = {
        "classification": "physical wind-tunnel measurements",
        "dataset": DATASET,
        "article": ARTICLE,
        "mean_zip_md5": MEAN_MD5,
        "tunnel_zip_md5": TUNNEL_MD5,
        "tunnel_archive_members": tunnel_members,
        "tapping_count": len(
            (output / "FASTBACK_Pressure_Tapping_Map.csv").read_text().splitlines()
        )
        - 1,
        "nominal_freestream_m_s": 40.0,
        "length_reynolds": 2_940_000,
        "model_scale": 0.25,
        "frontal_area_m2": 0.136,
        "published_mean_std": {
            "cd": [0.311, 0.002],
            "cl": [0.106, 0.004],
            "clf": [0.007, 0.002],
            "clr": [0.099, 0.002],
        },
        "force_runs": runs,
        "force_summary": scale,
        "piv_planes": piv,
        "geometry": {
            "configuration": "Fastback / open engine bay / detailed underbody / mirrors / fixed five-spoke wheels",
            "source_request_url": TUM,
            "original_archive_status": "unauthenticated request returned HTTP 401",
            "open_cooling_reference": {
                "url": ECARA,
                "archive_member": "OC_DrivAer_200106.ansa",
                "availability": "public ANSA archive, no neutral surface file in ZIP",
            },
            "test_specific_parts": [
                "front mock strut",
                "rear rigid axle",
                "porous radiator",
                "model mounting pins",
                "recessed turntable at wheels",
            ],
            "radiator_pressure_drop_curve": "unmeasured in the public test configuration sheet",
        },
        "coordinates": "x downstream, y cross-stream, z up, origin mid-wheelbase at tunnel floor",
    }
    write_json(output / "reference-preflight.json", result)
    return runs["Y=0"]


def dyna_surface(path):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    nodes = {}
    faces = []
    parts = []
    section = ""
    with zipfile.ZipFile(path) as archive, archive.open(GEOMETRY_MEMBER) as source:
        for line in io.TextIOWrapper(source, encoding="ascii"):
            if line.startswith("*"):
                section = line.strip().lower()
            elif (
                section == "*mesh_surface_node"
                and line.strip()
                and not line.startswith("$")
            ):
                i, x, y, z, *_ = line.split()
                nodes[int(i)] = (float(x), float(y), float(z))
            elif (
                section == "*mesh_surface_element"
                and line.strip()
                and not line.startswith("$")
            ):
                _, part, a, b, c, d, *_ = map(int, line.split())
                if c != d:
                    raise ValueError(
                        "expected third node repeated on triangular LS-DYNA surface"
                    )
                faces.append((a, b, c))
                parts.append(part)

    ids = {node: index for index, node in enumerate(nodes)}
    coordinates = np.array(list(nodes.values()))
    triangles = np.asarray(
        [[ids[index] for index in face] for face in faces], dtype=np.int64
    )
    parts = np.asarray(parts)
    part_bounds = {}
    for part in np.unique(parts):
        subset = coordinates[triangles[parts == part]]
        part_bounds[str(part)] = [
            subset.min(axis=(0, 1)).tolist(),
            subset.max(axis=(0, 1)).tolist(),
        ]
    # These two source parts are the front and rear tire pairs. Locate the
    # mid-wheelbase and the nominal floor directly in the LS-DYNA coordinates.
    wheel_bounds = np.array([part_bounds[str(part)] for part in (10002, 10001)])
    wheel_centers_x = wheel_bounds[:, :, 0].mean(axis=1)
    wheelbase = np.diff(wheel_centers_x)[0]
    if not np.isclose(wheelbase, 2.786, atol=0.001, rtol=0):
        raise ValueError(f"unexpected full-scale wheelbase of {wheelbase:g} m")
    mid_wheelbase = float(wheel_centers_x.mean())
    wheel_floor = float(wheel_bounds[:, 0, 2].mean())
    transformed = coordinates[:, [0, 2, 1]] * [1, 1, -1] * 0.25
    transformed += SOLVER_ORIGIN - 0.25 * np.array([mid_wheelbase, wheel_floor, 0.0])
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(transformed, deep=True))
    polys = vtk.vtkCellArray()
    polys.SetData(3, numpy_to_vtkIdTypeArray(triangles.ravel(), deep=True))
    surface = vtk.vtkPolyData()
    surface.SetPoints(points)
    surface.SetPolys(polys)
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(surface)
    clean.PointMergingOn()
    clean.Update()
    registration = {
        "wheelbase_full_scale_m": float(wheelbase),
        "mid_wheelbase_full_scale_x_m": mid_wheelbase,
        "wheel_floor_full_scale_z_m": wheel_floor,
        "source_part_bounds_full_scale_m": part_bounds,
    }
    return clean.GetOutput(), registration


def raster_surface(surface, axes):
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

    centers = [0.5 * (edge[1:] + edge[:-1]) for edge in axes]
    bounds = np.asarray(surface.GetBounds()).reshape(3, 2)
    indices = [
        np.flatnonzero((axis > lo) & (axis < hi))
        for axis, (lo, hi) in zip(centers, bounds)
    ]
    center_subset = [axis[i] for axis, i in zip(centers, indices)]
    z, y, x = np.meshgrid(*center_subset[::-1], indexing="ij")
    samples = vtk.vtkPoints()
    samples.SetData(
        numpy_to_vtk(np.column_stack((x.ravel(), y.ravel(), z.ravel())), deep=True)
    )
    query = vtk.vtkPolyData()
    query.SetPoints(samples)
    selector = vtk.vtkSelectEnclosedPoints()
    selector.SetInputData(query)
    selector.SetSurfaceData(surface)
    selector.SetTolerance(1e-9)
    selector.Update()
    local = vtk_to_numpy(
        selector.GetOutput().GetPointData().GetArray("SelectedPoints")
    ).reshape(x.shape)
    solid = np.zeros(GRID[::-1], dtype=bool)
    solid[np.ix_(*indices[::-1])] = local
    return solid


def surrogate_case(geometry, flow, output):
    import vtk
    from scipy.ndimage import binary_propagation

    if digest(geometry) != GEOMETRY_SHA256:
        raise ValueError("expected the original LS-DYNA DrivAer example archive")
    surface, registration = dyna_surface(geometry)
    if not vtk.vtkSelectEnclosedPoints.IsSurfaceClosed(surface):
        raise ValueError(
            "expected a closed Fastback surface after identical point merge"
        )
    nx, ny, nz = GRID
    axes = [
        graded(
            3.6,
            nx,
            [
                (0, 0.14),
                (0.72, 0.08),
                (0.90, 0.022),
                (1.02, 0.017),
                (1.22, 0.032),
                (1.75, 0.032),
                (1.97, 0.021),
                (2.27, 0.019),
                (2.65, 0.031),
                (3.1, 0.053),
                (3.6, 0.13),
            ],
        ),
        graded(
            1.3,
            ny,
            [
                (0, 0.012),
                (0.045, 0.011),
                (0.13, 0.018),
                (0.33, 0.021),
                (0.46, 0.032),
                (0.68, 0.080),
                (1.3, 0.19),
            ],
        ),
        graded(
            1.92,
            nz,
            [
                (0, 0.12),
                (0.48, 0.065),
                (0.66, 0.025),
                (0.74, 0.010),
                (0.83, 0.016),
                (0.96, 0.030),
                (1.09, 0.016),
                (1.18, 0.010),
                (1.26, 0.025),
                (1.44, 0.065),
                (1.92, 0.12),
            ],
        ),
    ]
    solid = raster_surface(surface, axes)
    # FlowCase requires all fluid cells to reach an axial port. The car is
    # bounded away from the periodic span seam, whose fluid is connected
    # through the side strips without the periodic link.
    port_seed = np.zeros_like(solid)
    port_seed[..., 0] = True
    filled = ~binary_propagation(port_seed, mask=~solid)
    dx, dy, dz = [np.diff(a.astype(np.float32)) for a in axes]
    widths = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    h = float(min(dx.min(), dy.min(), dz.min()))
    dt = 0.25 * h / flow["freestream_m_s"]
    flips = np.flatnonzero(np.diff(np.r_[False, filled.ravel(), False]))
    solid_runs = np.column_stack([flips[::2], flips[1::2] - flips[::2]])
    case = {
        "version": 1,
        "grid_cells": GRID,
        "cell_edges_m": [axis.tolist() for axis in axes],
        "cell_size_m": h,
        "time_step_s": dt,
        "max_fractional_volume_imbalance_per_step": dt * 1.5,
        "geometry": {"type": "voxel_body", "solid_runs": solid_runs.tolist()},
        "density_kg_m3": flow["density_kg_m3"],
        "kinematic_viscosity_m2_s": flow["freestream_m_s"] * 1.153 / 2_940_000,
        "inlet_speed_m_s": flow["freestream_m_s"],
        "inlet": "uniform",
        "wall": "ground",
        "span": "full",
        "outlet_pressure_pa": 0.0,
        "pressure": "learned",
        "turbulence": {"model": "smagorinsky", "coefficient": 0.12},
    }
    write_json(output / "surrogate-case.json", case)
    write_json(
        output / "surrogate-preflight.json",
        {
            "classification": "exploratory unmatched LS-DYNA Fastback / detailed underbody",
            "source": SURROGATE,
            "source_sha256": GEOMETRY_SHA256,
            "source_archive_member": GEOMETRY_MEMBER,
            "source_registration": registration,
            "solver_vehicle_bounds_m": np.asarray(surface.GetBounds())
            .reshape(3, 2)
            .tolist(),
            "solver_coordinates_from_experiment": "x+1.5388, z, 0.96-y",
            "solver_coordinates_from_geometry_full_scale": "0.25*(x-mid_wheelbase), 0.25*(z-wheel_floor), -0.25*y plus solver origin offset",
            "source_closed_after_identical_point_merge": True,
            "triangles_after_merge": surface.GetNumberOfPolys(),
            "grid": GRID,
            "spacing_min_m": [float(p.min()) for p in (dx, dy, dz)],
            "spacing_max_m": [float(p.max()) for p in (dx, dy, dz)],
            "volume_m3": float(widths[filled].sum()),
            "solid_cells": int(filled.sum()),
            "interior_void_cells_filled": int((filled & ~solid).sum()),
            "solid_ground_cells": int(filled[:, 0].sum()),
            "voxel_frontal_area_m2": float(
                ((dz[:, None] * dy[None, :]) * filled.any(axis=2)).sum()
            ),
            "comparison_limits": [
                "surrogate car has a different engine bay, model suspension and mounting",
                "rectangular slip-roof, periodic-span surrogate uses the working-section extents",
                "contraction, chamfers, lateral wall boundary layers and diffuser are absent",
                "fixed wheels and floor are imposed but the machined wheel clearances are absent",
                "solid mask and coarse LES do not resolve the experimentally textured wall flow",
            ],
        },
    )


def load_windows(history, run, denominator):
    with history.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    identity = json.loads((history.parent / "native-identity.json").read_text())
    if (
        identity["solver_revision"] != run["solver_revision"]
        or identity["case"] != run["case"]
    ):
        raise ValueError(
            "force history and mean-field runs must use the same solver revision and case"
        )
    steps = np.array([int(row["step"]) for row in rows])
    last = run["windows"][-1]["end_step"]
    if not np.array_equal(steps, np.arange(1, last + 1)):
        raise ValueError("force history does not cover all accepted steps")
    span = run["case"]["cell_edges_m"][2][-1]
    loads = span * np.array(
        [(float(row["drag_N_per_m"]), float(row["lift_N_per_m"])) for row in rows]
    )
    summaries = []
    first = run["start_step"]
    for window in run["windows"]:
        last = window["end_step"]
        mean = loads[first:last].mean(axis=0)
        sampled = loads[first + run["stride"] - 1 : last : run["stride"]].mean(axis=0)
        summaries.append(
            {
                "mean_drag_n": float(mean[0]),
                "mean_lift_n": float(mean[1]),
                "mean_cd_cl_using_experimental_frontal_area": (
                    mean / denominator
                ).tolist(),
                "drag_at_mean_field_sampling_steps_n": float(sampled[0]),
                "lift_at_mean_field_sampling_steps_n": float(sampled[1]),
            }
        )
        first = last
    return {
        "peak_accepted_step_divergence_per_s": max(
            float(row["max_div_per_s"]) for row in rows
        ),
        "windows": summaries,
    }


def compare_wake(output, windows, flow, history=None):
    from scipy.interpolate import RegularGridInterpolator

    run = json.loads((windows / "run.json").read_text())
    case = run["case"]
    nx, ny, nz = case["grid_cells"]
    centers = [0.5 * (np.array(a[1:]) + a[:-1]) for a in case["cell_edges_m"]]
    solid = np.zeros(nx * ny * nz, dtype=bool)
    for start, length in case["geometry"]["solid_runs"]:
        solid[start : start + length] = True
    observations = np.loadtxt(
        output / "FASTBACK_Y=0_FlowField.csv",
        delimiter=",",
        skiprows=1,
        usecols=PIV_COLUMNS,
    )
    valid = np.isfinite(observations).all(axis=1) & (observations[:, 3:] != -9999).all(
        axis=1
    )
    wake = observations[valid & (observations[:, 0] >= 0.65)]
    # The registered surrogate base is at x=0.60121 m in the experiment frame.
    # Work strictly downstream of it and average camera rows that round to the
    # same published x, y, z coordinate before comparison.
    coordinates, rows, counts = np.unique(
        wake[:, :3], axis=0, return_inverse=True, return_counts=True
    )
    measured = np.column_stack(
        [np.bincount(rows, weights=component) / counts for component in wake[:, 3:].T]
    )
    query = coordinates[:, [1, 2, 0]] * [-1, 1, 1] + SOLVER_ORIGIN[::-1]
    mask = RegularGridInterpolator(
        centers[::-1], solid.reshape(nz, ny, nx).astype(float)
    )(query)
    keep = mask <= 1e-9
    if not np.any(keep):
        raise ValueError("no centerline PIV coordinates in the surrogate fluid")
    measured = measured[keep]
    query = query[keep]
    coordinates = coordinates[keep]
    denominator = (
        0.5
        * flow["density_kg_m3"]
        * flow["freestream_m_s"] ** 2
        * flow["frontal_area_m2"]
    )
    summaries = []
    current_step = run["start_step"]
    for index, summary in enumerate(run["windows"]):
        volume = np.fromfile(windows / f"window-{index}.f32", "<f4").reshape(
            nz, ny, nx, 4
        )
        # Loughborough u and w correspond to the solver's x and y directions.
        sampled = RegularGridInterpolator(centers[::-1], volume[..., :2])(query)
        difference = sampled - measured
        rms = np.sqrt(np.mean(difference**2, axis=0))
        summaries.append(
            {
                **summary,
                "sampling_window_s": [
                    current_step * case["time_step_s"],
                    summary["end_step"] * case["time_step_s"],
                ],
                "mean_drag_coefficient_using_experimental_frontal_area": summary[
                    "mean_drag_n"
                ]
                / denominator,
                "piv_pointwise_rms_difference_u_w_m_s": rms.tolist(),
                "piv_pointwise_rms_difference_u_w_over_uinf": (
                    rms / flow["freestream_m_s"]
                ).tolist(),
                "piv_mean_difference_u_w_m_s": difference.mean(axis=0).tolist(),
                "surrogate_reverse_u_fraction": float(np.mean(sampled[:, 0] < 0)),
            }
        )
        current_step = summary["end_step"]
        np.savetxt(
            output / f"centerline-comparison-window-{index}.csv",
            np.column_stack([coordinates, measured, sampled]),
            delimiter=",",
            header="x_m,y_m,z_m,measured_u_m_s,measured_w_m_s,surrogate_u_m_s,surrogate_w_m_s",
            comments="",
            fmt="%.6g",
        )
    forces = load_windows(history, run, denominator) if history else None
    write_json(
        output / "exploratory-native-comparison.json",
        {
            "classification": "descriptive comparison of unmatched geometries and different boundaries",
            "solver_revision": run["solver_revision"],
            "start_step": run["start_step"],
            "samples_per_window": run["samples_per_window"],
            "stride_steps": run["stride"],
            "piv_valid_rows_downstream_of_x_0_65_m": len(wake),
            "piv_unique_valid_coordinates_compared": len(measured),
            "piv_compared_bounds_m": [
                coordinates.min(axis=0).tolist(),
                coordinates.max(axis=0).tolist(),
            ],
            "piv_measured_reverse_u_fraction": float(np.mean(measured[:, 0] < 0)),
            "piv_reference_run": flow,
            "surrogate_force_denominator_n": denominator,
            "windows": summaries,
            "companion_native_force_history": forces,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="directory with the original archives"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--geometry", type=Path, help="optional LS-DYNA surrogate example ZIP"
    )
    parser.add_argument(
        "--windows", type=Path, help="optional averaged fields from validation_windows"
    )
    parser.add_argument(
        "--native-history",
        type=Path,
        help="optional CLI force CSV with sibling native-identity.json",
    )
    args = parser.parse_args()
    if args.native_history and not args.windows:
        parser.error("--native-history requires --windows")
    args.output.mkdir(parents=True, exist_ok=True)
    centerline = reference_preflight(args.source, args.output)
    if args.geometry:
        surrogate_case(args.geometry, centerline, args.output)
    if args.windows:
        compare_wake(args.output, args.windows, centerline, args.native_history)


if __name__ == "__main__":
    main()

"""@entry Independently measure STL wall velocity and MAC conservation from accepted VTR faces."""

import argparse
import gzip
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from scipy.interpolate import RegularGridInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_field_export import read_field

FACE_NAMES = ("u_xface_m_s", "v_yface_m_s", "w_zface_m_s")
AHMED_STL = Path(__file__).resolve().parents[2] / "web/samples/ahmed-standard-25.stl"


def fnv1a64(data):
    fingerprint = 0xCBF29CE484222325
    for byte in data:
        fingerprint = ((fingerprint ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"fnv1a64-{fingerprint:016x}"


def read_snapshot(path):
    if path.name.lower().endswith(".vtr.gz"):
        with TemporaryDirectory() as folder:
            decompressed = Path(folder) / "snapshot.vtr"
            with gzip.open(path, "rb") as source, decompressed.open("wb") as target:
                shutil.copyfileobj(source, target)
            return read_field(decompressed)
    if path.suffix.lower() != ".vtr":
        raise ValueError("expected an accepted .vtr or .vtr.gz field")
    return read_field(path)


def face_values(fields):
    faces = tuple(np.asarray(fields[name], dtype=np.float64) for name in FACE_NAMES)
    if any(not np.isfinite(face).all() for face in faces):
        raise ValueError("raw MAC face values must be finite")
    return faces


def raw_interpolation(edges, faces, points):
    """Evaluate components on their native staggered lattices, including stored zeros."""
    centres = [(e[1:] + e[:-1]) / 2 for e in edges]
    values = []
    for axis, face in enumerate(faces):
        locations = tuple(
            (edges if coordinate == axis else centres)[coordinate]
            for coordinate in (2, 1, 0)
        )
        interpolate = RegularGridInterpolator(
            locations, face, bounds_error=False, fill_value=None
        )
        values.append(interpolate(points[:, ::-1]))
    # Along a transverse axis the first/last component centres lie half a cell inside
    # the domain. Count the samples using linear continuation there (e.g. support feet).
    continued = np.logical_or(
        points < [c[0] for c in centres], points > [c[-1] for c in centres]
    ).any(axis=1)
    return np.column_stack(values), continued


def surface_quadrature(triangles, max_edge_by_axis):
    """Subdivide large STL facets in the grid metric and apply symmetric 3-point quadrature."""
    groups = []
    while len(triangles):
        segments = np.roll(triangles, -1, axis=1) - triangles
        split = (np.linalg.norm(segments / max_edge_by_axis, axis=2) > 1).any(axis=1)
        groups.append(triangles[~split])
        a, b, c = triangles[split].transpose(1, 0, 2)
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        triangles = np.concatenate(
            [
                np.stack(vertices, axis=1)
                for vertices in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))
            ]
        )
    facets = np.concatenate(groups)
    cross = np.cross(facets[:, 1] - facets[:, 0], facets[:, 2] - facets[:, 0])
    doubled_area = np.linalg.norm(cross, axis=1)
    valid = doubled_area > 0
    facets, cross, doubled_area = facets[valid], cross[valid], doubled_area[valid]
    points = (facets + facets.mean(axis=1, keepdims=True)) / 2
    return (
        points.reshape(-1, 3),
        np.repeat(cross / doubled_area[:, None], 3, axis=0),
        np.repeat(doubled_area / 6, 3),
    )


def body_regions(points, normals, ahmed):
    regions = {"whole_stl_excluding_ground_contact": np.ones(len(points), dtype=bool)}
    if ahmed:
        x, y, _z = points.T
        nx, ny, nz = normals.T
        # Flat top, angled rear panel, and rounded approach of the registered stock STL.
        regions.update(
            roof=(abs(y - 0.338) < 0.0001) & (ny > 0.999),
            slant=(x > 2.92)
            & (y > 0.23)
            & (abs(nx - np.sin(np.deg2rad(25))) < 0.005)
            & (abs(ny - np.cos(np.deg2rad(25))) < 0.005)
            & (abs(nz) < 0.005),
            nose=(x < 2.188) & (nx < -0.05),
        )
    return regions


def area_metrics(
    velocity, normals, area, reference_speed, inlet_flow, in_voxel, continued
):
    normal = np.einsum("ij,ij->i", velocity, normals)
    tangent = np.linalg.norm(velocity - normal[:, None] * normals, axis=1)
    exposed_area = float(area.sum())

    def mean(value):
        return float(np.dot(value, area) / exposed_area)

    def summarize(data):
        rms = np.sqrt(mean(data**2))
        return {
            "mean_abs_over_inlet_speed": mean(abs(data)) / reference_speed,
            "rms_over_inlet_speed": float(rms / reference_speed),
            "max_abs_over_inlet_speed": float(abs(data).max() / reference_speed),
        }

    signed_flux = float(np.dot(normal, area))
    absolute_flux = float(np.dot(abs(normal), area))
    return {
        "area_m2": exposed_area,
        "quadrature_points": len(area),
        "area_fraction_in_voxel_solid": mean(in_voxel),
        "area_fraction_using_boundary_continuation": mean(continued),
        "normal": summarize(normal),
        "tangential": summarize(tangent),
        "signed_body_outward_flux_m3_s": signed_flux,
        "absolute_leakage_m3_s": absolute_flux,
        "signed_body_outward_flux_over_abs_inlet_flow": signed_flux / inlet_flow,
        "absolute_leakage_over_abs_inlet_flow": absolute_flux / inlet_flow,
    }


def mass_balance(edges, faces, voxel_solid, density):
    dx, dy, dz = (np.diff(edge) for edge in edges)
    u, v, w = faces
    ax = dz[:, None, None] * dy[None, :, None]
    ay = dz[:, None, None] * dx[None, None, :]
    az = dy[None, :, None] * dx[None, None, :]
    volume = ax * dx[None, None, :]
    cell_flux = (
        np.diff(u, axis=2) * ax + np.diff(v, axis=1) * ay + np.diff(w, axis=0) * az
    )
    planes = {
        "inlet": float(-(u[:, :, :1] * ax).sum()),
        "outlet": float((u[:, :, -1:] * ax).sum()),
        "ground": float(-(v[:, :1, :] * ay).sum()),
        "ceiling": float((v[:, -1:, :] * ay).sum()),
        "span_min": float(-(w[:1, :, :] * az).sum()),
        "span_max": float((w[-1:, :, :] * az).sum()),
    }
    net_boundary = sum(planes.values())
    inlet_area = float(ax.sum())
    inlet_flow = abs(planes["inlet"])
    if inlet_flow <= 0:
        raise ValueError("a nonzero inlet volume flow is required for normalization")
    divergence = cell_flux / volume
    all_face_flux_sum = sum(
        float(np.sum(abs(face) * area)) for face, area in zip(faces, (ax, ay, az))
    )
    closure_limit = 64 * np.finfo(float).eps * all_face_flux_sum
    port_mismatch = planes["inlet"] + planes["outlet"]
    net_cell = float(cell_flux.sum())
    report = {
        "outward_flow_each_boundary_m3_s": planes,
        "inlet_flow_m3_s": -planes["inlet"],
        "outlet_flow_m3_s": planes["outlet"],
        "inlet_mass_flow_kg_s": -density * planes["inlet"],
        "outlet_mass_flow_kg_s": density * planes["outlet"],
        "port_mismatch_m3_s": port_mismatch,
        "abs_port_mismatch_over_abs_inlet_flow": abs(port_mismatch) / inlet_flow,
        "all_boundary_net_outward_flow_m3_s": net_boundary,
        "all_boundary_net_outward_flow_over_abs_inlet_flow": net_boundary / inlet_flow,
        "integrated_all_cell_divergence_m3_s": net_cell,
        "integrated_abs_all_cell_divergence_m3_s": float(abs(cell_flux).sum()),
        "all_boundary_to_all_cell_closure_error_m3_s": abs(net_cell - net_boundary),
        "all_boundary_to_all_cell_closure_limit_m3_s": float(closure_limit),
        "all_boundary_to_all_cell_closes": bool(
            abs(net_cell - net_boundary) <= closure_limit
        ),
        "rms_all_cell_divergence_s_inv": float(
            np.sqrt((divergence**2 * volume).sum() / volume.sum())
        ),
        "max_abs_all_cell_divergence_s_inv": float(abs(divergence).max()),
        "max_abs_voxel_fluid_divergence_s_inv": (
            float(abs(divergence[~voxel_solid]).max()) if (~voxel_solid).any() else None
        ),
        "max_abs_voxel_solid_divergence_s_inv": (
            float(abs(divergence[voxel_solid]).max()) if voxel_solid.any() else None
        ),
        "max_abs_periodic_span_mismatch_m_s": float(abs(w[0] - w[-1]).max()),
        "max_abs_impermeable_y_face_m_s": float(abs(v[:, [0, -1], :]).max()),
    }
    return report, inlet_flow / inlet_area, inlet_flow


def audit(path, stl, ahmed=False):
    meta, fields = read_snapshot(path)
    run = meta["run"]
    case = run["case"]
    if meta["step"] <= 0 or meta["step"] != run["steps"]:
        raise ValueError("expected noninitial accepted snapshot of the complete replay")
    edges = tuple(np.asarray(e, dtype=np.float64) for e in meta["cell_edges_m"])
    solid = fields["solid_mask"] != 0
    faces = face_values(fields)
    audit_mass, speed, inlet_flow = mass_balance(
        edges, faces, solid, case["density_kg_m3"]
    )
    immersed = case.get("immersed_wall")
    extra_roundoff = (
        8
        * np.finfo(np.float32).eps
        * max(abs(f).max() for f in faces)
        / min(np.diff(e).min() for e in edges)
    )
    accepted_peak = audit_mass["max_abs_all_cell_divergence_s_inv"]
    audit_mass["projection_limit_s_inv"] = meta["divergence_tolerance_s_inv"]
    audit_mass["projection_limit_fp32_roundoff_s_inv"] = float(extra_roundoff)
    audit_mass["all_cell_divergence_within_projection_limit"] = bool(
        accepted_peak <= meta["divergence_tolerance_s_inv"] + extra_roundoff
    )

    source_hash = fnv1a64(stl.read_bytes())
    for source in (case.get("source_mesh"), immersed):
        if source is not None and source["source_fnv1a64"] != source_hash:
            raise ValueError("STL fingerprint differs from the registered case")
    mesh = trimesh.load_mesh(stl, file_type="stl", process=True)
    if not mesh.is_volume:
        raise ValueError(
            "expected a consistently oriented closed STL in case coordinates"
        )
    low = np.array([e[0] for e in edges])
    high = np.array([e[-1] for e in edges])
    minimum_width = np.array([np.diff(e).min() for e in edges])
    coordinate_tolerance = 1e-5 * minimum_width
    if (mesh.bounds[0] < low - coordinate_tolerance).any() or (
        mesh.bounds[1] > high + coordinate_tolerance
    ).any():
        raise ValueError("registered STL lies outside the output grid")
    triangles = mesh.triangles
    ground_contact = (abs(triangles[:, :, 1] - low[1]) <= coordinate_tolerance[1]).all(
        axis=1
    )
    points, normals, area = surface_quadrature(
        triangles[~ground_contact], minimum_width / 2
    )
    velocity, continued = raw_interpolation(edges, faces, points)
    ix, iy, iz = [
        (np.searchsorted(e, points[:, axis], side="right") - 1).clip(0, len(e) - 2)
        for axis, e in enumerate(edges)
    ]
    in_voxel = solid[iz, iy, ix]
    regions = {}
    for name, include in body_regions(points, normals, ahmed).items():
        if not include.any():
            raise ValueError(f"no registered STL quadrature in region {name}")
        regions[name] = area_metrics(
            velocity[include],
            normals[include],
            area[include],
            speed,
            inlet_flow,
            in_voxel[include],
            continued[include],
        )
    return (
        {
            "snapshot": str(path),
            "solver_revision": meta["solver_revision"],
            "device": meta["device"],
            "step": meta["step"],
            "time_s": meta["time_s"],
            "grid_cells": meta["grid_cells"],
            "immersed_wall_enabled": immersed is not None,
            "stl_source_fnv1a64": source_hash,
            "stl_ground_contact_excluded_area_m2": float(
                mesh.area_faces[ground_contact].sum()
            ),
            "wall_velocity_sampling": "native MAC component trilinear at independent STL quadrature",
            "wall_velocity_normal_direction": "outward from the STL solid",
            "reference_inlet_speed_m_s": speed,
            "regions": regions,
            "computational_mass_balance": audit_mass,
        },
        meta,
        solid,
    )


def compare(measured, voxel):
    (current, current_meta, current_solid), (control, control_meta, control_solid) = (
        measured,
        voxel,
    )
    if not current["immersed_wall_enabled"] or control["immersed_wall_enabled"]:
        raise ValueError("expected an immersed-wall field and a voxel-wall control")
    for key in ("step", "time_s", "grid_cells", "stl_source_fnv1a64"):
        if current[key] != control[key]:
            raise ValueError(f"comparison fields differ in {key}")
    if current_meta["cell_edges_m"] != control_meta["cell_edges_m"]:
        raise ValueError("comparison fields differ in cell edges")
    for key in ("case", "changes", "batches", "initial_flow"):
        current_input = current_meta["run"].get(key)
        control_input = control_meta["run"].get(key)
        if key == "case":
            current_input = {
                k: v for k, v in current_input.items() if k != "immersed_wall"
            }
            control_input = {
                k: v for k, v in control_input.items() if k != "immersed_wall"
            }
        if current_input != control_input:
            raise ValueError(f"comparison inputs differ in {key}")
    if not np.array_equal(current_solid, control_solid):
        raise ValueError("comparison fields do not have the same reported voxel mask")
    differences = {}
    for region, values in current["regions"].items():
        baseline = control["regions"][region]
        differences[region] = {
            f"{component}_rms_over_inlet_speed_difference": (
                values[component]["rms_over_inlet_speed"]
                - baseline[component]["rms_over_inlet_speed"]
            )
            for component in ("normal", "tangential")
        }
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path, help="accepted graded-grid VTR snapshot")
    parser.add_argument(
        "--voxel", type=Path, help="compare with an otherwise identical voxel run"
    )
    parser.add_argument(
        "--stl", type=Path, default=AHMED_STL, help="registered STL in metres"
    )
    args = parser.parse_args()
    ahmed = args.stl.resolve() == AHMED_STL.resolve()
    measured = audit(args.field, args.stl, ahmed)
    report = {"field": measured[0]}
    if args.voxel:
        baseline = audit(args.voxel, args.stl, ahmed)
        report["voxel"] = baseline[0]
        report["field_minus_voxel"] = compare(measured, baseline)
    print(json.dumps(report, indent=2, allow_nan=False))
    for key in ("field", "voxel"):
        if key in report:
            mass = report[key]["computational_mass_balance"]
            if not (
                mass["all_boundary_to_all_cell_closes"]
                and mass["all_cell_divergence_within_projection_limit"]
            ):
                raise SystemExit(1)


if __name__ == "__main__":
    main()

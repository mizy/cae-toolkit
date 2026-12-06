"""Audit a cut-cell VTR and reduce aperture-aware industrial measurements."""

import argparse
import base64
import hashlib
import json
import xml.etree.ElementTree as xml
from pathlib import Path

import fda_nozzle as fda
import hvac_rp1682 as hvac
import numpy as np


def binary_array(node):
    if node is None or node.attrib["format"] != "binary":
        raise ValueError("a required native binary VTR array is missing")
    raw = base64.b64decode(node.text)
    dtype = {"Float32": "<f4", "UInt8": "u1"}[node.attrib["type"]]
    if int.from_bytes(raw[:4], "little") != len(raw) - 4:
        raise ValueError(f"invalid VTR block length for {node.attrib['Name']}")
    return np.frombuffer(raw, dtype=dtype, offset=4)


def read_cut_field(path):
    """Read the native solver's exported cut geometry and accepted staggered field."""
    document = xml.parse(path).getroot()
    if (
        document.attrib.get("type") != "RectilinearGrid"
        or document.attrib.get("byte_order") != "LittleEndian"
    ):
        raise ValueError("expected a native rectilinear cut-cell export")
    grid = document.find("RectilinearGrid")
    fields = grid.find("FieldData")
    cells = grid.find("Piece/CellData")
    meta = json.loads(
        binary_array(fields.find("DataArray[@Name='manifest_utf8']")).tobytes()
    )
    if (
        meta["format"] != "lightweight-cfd-field-v1"
        or meta["body_wall_method"] != "cut_cells"
    ):
        raise ValueError("expected a cut-cell CFD manifest")
    nx, ny, nz = meta["grid_cells"]
    shape = (nz, ny, nx)
    arrays = {}
    for name, tail in [
        ("positive_face_open_fraction", (3,)),
        ("fluid_volume_fraction", ()),
        ("solid_mask", ()),
        ("pressure_pa", ()),
        ("velocity_m_s", (3,)),
        ("divergence_s_inv", ()),
    ]:
        arrays[name] = binary_array(cells.find(f"DataArray[@Name='{name}']")).reshape(
            (*shape, *tail)
        )
    for name, info in meta["mac_faces"].items():
        arrays[name] = binary_array(fields.find(f"DataArray[@Name='{name}']")).reshape(
            info["shape_zyx"]
        )
    arrays["inlet_open_fraction"] = binary_array(
        fields.find("DataArray[@Name='inlet_open_fraction']")
    ).reshape(nz, ny)
    for name, edges in zip("XYZ", meta["cell_edges_m"], strict=True):
        np.testing.assert_array_equal(
            binary_array(grid.find(f"Piece/Coordinates/DataArray[@Name='{name}']")),
            np.asarray(edges, dtype=np.float32),
        )
    return meta, arrays


def face_fractions(arrays):
    positive = arrays["positive_face_open_fraction"].astype(float)
    x, y, z = np.moveaxis(positive, -1, 0)
    return (
        np.concatenate((arrays["inlet_open_fraction"][..., None], x), axis=2),
        np.pad(y, [(0, 0), (1, 0), (0, 0)]),
        np.concatenate((z[-1:, :, :], z), axis=0),
    )


def fractions_hash(arrays):
    digest = hashlib.sha256()
    for name in (
        "positive_face_open_fraction",
        "fluid_volume_fraction",
        "inlet_open_fraction",
    ):
        digest.update(arrays[name].astype("<f4").tobytes())
    return digest.hexdigest()


def inspect(meta, arrays):
    """Independently integrate FV continuity on the shared apertures in FP64."""
    if any(not np.isfinite(arr).all() for arr in arrays.values()):
        raise ValueError("nonfinite cut-cell export")
    volume = arrays["fluid_volume_fraction"].astype(float)
    fluid = volume > 0
    case = meta["run"]["case"]
    threshold = np.float32(case["cut_geometry"].get("minimum_fluid_fraction", 0.05))
    assert np.all((volume[fluid] >= threshold) & (volume[fluid] <= 1))
    np.testing.assert_array_equal(~fluid, arrays["solid_mask"])
    x_f, y_f, z_f = face_fractions(arrays)
    u, v, w = [
        arrays[key].astype(float)
        for key in ("u_xface_m_s", "v_yface_m_s", "w_zface_m_s")
    ]
    for fractions, velocities, axis in zip(
        (x_f, y_f, z_f), (u, v, w), (2, 1, 0), strict=True
    ):
        assert np.all((fractions >= 0) & (fractions <= 1))
        np.testing.assert_array_equal(velocities[fractions == 0], 0)
        left, right = (
            np.take(fractions, range(fluid.shape[axis]), axis=axis),
            np.take(fractions, range(1, fluid.shape[axis] + 1), axis=axis),
        )
        np.testing.assert_array_equal(left[~fluid], 0)
        np.testing.assert_array_equal(right[~fluid], 0)
    dx, dy, dz = map(np.diff, meta["cell_edges_m"])
    dx, dy, dz = dx[None, None, :], dy[None, :, None], dz[:, None, None]
    area_x = dy * dz
    transported = (u * x_f, v * y_f, w * z_f)
    rates = [
        np.diff(face, axis=axis) / width
        for face, axis, width in zip(transported, (2, 1, 0), (dx, dy, dz), strict=True)
    ]
    divergence = np.divide(sum(rates), volume, out=np.zeros_like(volume), where=fluid)
    local_scale = np.max(abs(u)) / dx + np.max(abs(v)) / dy + np.max(abs(w)) / dz
    rounding = (
        12 * np.finfo(np.float32).eps * np.max(local_scale[fluid] / volume[fluid])
    )
    np.testing.assert_allclose(
        divergence, arrays["divergence_s_inv"], rtol=1e-6, atol=rounding
    )
    peak = float(abs(divergence).max())
    if peak > meta["divergence_tolerance_s_inv"] + rounding:
        raise ValueError(
            f"exported cut-cell divergence {peak:g}/s exceeds the pressure projection limit"
        )
    q = (transported[0] * area_x).sum(axis=(0, 1))
    boundary = (q[-1] - q[0]) + (
        (transported[1][:, -1, :] - transported[1][:, 0, :]) * (dx * dz)[:, 0]
    ).sum()
    boundary += ((transported[2][-1] - transported[2][0]) * (dx * dy)[0]).sum()
    working_volume = volume * dx * dy * dz
    closure = abs((divergence * working_volume).sum() - boundary)
    if closure > 2e-13 * max(np.sum(abs(transported[0]) * area_x), 1):
        raise ValueError(
            "shared-face fluxes do not cancel in the global cut-cell volume budget"
        )
    return {
        "fluid_cells": int(fluid.sum()),
        "input_geometry": meta["cut_geometry_diagnostics"],
        "working_fluid_volume_m3": float(working_volume.sum()),
        "inlet_open_area_m2": float((area_x[:, :, 0] * x_f[:, :, 0]).sum()),
        "outlet_open_area_m2": float((area_x[:, :, 0] * x_f[:, :, -1]).sum()),
        "working_fractions_sha256": fractions_hash(arrays),
        "inlet_flow_m3_s": float(q[0]),
        "outlet_flow_m3_s": float(q[-1]),
        "maximum_x_section_flow_imbalance_fraction": float(
            np.max(abs(q - q[0])) / abs(q[0])
        )
        if q[0] != 0
        else None,
        "net_outward_flow_m3_s": float(boundary),
        "integrated_divergence_minus_boundary_abs_m3_s": float(closure),
        "max_abs_divergence_s_inv": peak,
        "projection_limit_s_inv": meta["divergence_tolerance_s_inv"],
    }, q


def centers(edges):
    return (edges[:-1] + edges[1:]) / 2


def bracket(edges, position):
    hi = np.clip(np.searchsorted(edges, position), 1, len(edges) - 1)
    lo = hi - 1
    weight = (position - edges[lo]) / (edges[hi] - edges[lo])
    return lo, hi, weight


def fda_measure(meta, arrays, root):
    x, y, z = (centers(np.asarray(e)) for e in meta["cell_edges_m"])
    x += fda.X_INLET
    y -= fda.CROSS_CENTER
    z -= fda.CROSS_CENTER
    lo, hi, weight = bracket(z, 0.0)
    u = arrays["velocity_m_s"][..., 0]
    center_plane = (1 - weight) * u[lo] + weight * u[hi]

    def axial_velocity(position, radius_coordinate):
        x0, x1, fx = bracket(x, position)
        y0, y1, fy = bracket(y, radius_coordinate)
        low = (1 - fx) * center_plane[y0, x0] + fx * center_plane[y0, x1]
        high = (1 - fx) * center_plane[y1, x0] + fx * center_plane[y1, x1]
        return (1 - fy) * low + fy * high

    _, ye, ze = (np.asarray(e) for e in meta["cell_edges_m"])
    r = np.hypot(y[None, :], z[:, None])
    shell = r[:, :, None] >= (fda.radius(x) - 0.00045)
    area = np.diff(ze)[:, None] * np.diff(ye)[None, :]
    weight = area[:, :, None] * arrays["fluid_volume_fraction"] * shell
    if np.any(weight.sum(axis=(0, 1)) == 0):
        raise ValueError(
            "no active fluid cell intersects the FDA pressure-proxy wall shell"
        )
    pressure = np.average(
        arrays["pressure_pa"].reshape(-1, len(x)),
        axis=0,
        weights=weight.reshape(-1, len(x)),
    )
    datum = np.interp(fda.PRESSURE_DATUM, x, pressure)
    results = {}
    for path in sorted(root.glob("PIV_Sudden_Expansion_500_*.txt")):
        experiment = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "axial_profiles": [],
        }
        for name, args, rows in fda.experiment_sections(path):
            coordinate, measured = rows.T
            if name == "plot-z-distribution-axial-velocity":
                predicted = axial_velocity(coordinate, 0.0)
                experiment["centerline"] = {
                    **fda.errors(measured, predicted, fda.THROAT_SPEED),
                    "rows_m_measured_predicted": np.c_[
                        coordinate, measured, predicted
                    ].tolist(),
                }
            elif name == "plot-profile-axial-velocity-at-z":
                station = float(args[0])
                keep = abs(coordinate) < fda.radius(station) - 0.00045
                predicted = axial_velocity(station, coordinate[keep])
                experiment["axial_profiles"].append(
                    {
                        "station_m": station,
                        **fda.errors(measured[keep], predicted, fda.THROAT_SPEED),
                        "rows_m_measured_predicted": np.c_[
                            coordinate[keep], measured[keep], predicted
                        ].tolist(),
                    }
                )
            elif name == "plot-wall-distribution-pressure" and len(rows) > 1:
                keep = abs(coordinate) >= 0.002
                observed = measured - np.interp(
                    fda.PRESSURE_DATUM, coordinate, measured
                )
                predicted = np.interp(coordinate, x, pressure) - datum
                endpoints = [-0.07696, -0.008]
                experiment["wall_pressure_proxy"] = {
                    **fda.errors(
                        observed[keep], predicted[keep], fda.THROAT_DYNAMIC_PRESSURE
                    ),
                    "rows_m_measured_predicted": np.c_[
                        coordinate[keep], observed[keep], predicted[keep]
                    ].tolist(),
                    "pressure_drop_stations_m": endpoints,
                    "pressure_drop_measured_pa": float(
                        -np.diff(np.interp(endpoints, coordinate, measured))[0]
                    ),
                    "pressure_drop_predicted_pa": float(
                        -np.diff(np.interp(endpoints, x, pressure))[0]
                    ),
                }
        results[path.stem.rsplit("_", 1)[-1]] = experiment
    if not results:
        raise ValueError("no official FDA Re=500 profile files were found")
    return results


def hvac_measure(meta, arrays, setup, q):
    axes = [np.asarray(e) for e in meta["cell_edges_m"]]
    x, y, z = axes
    xc, yc, zc = map(centers, axes)
    case = meta["run"]["case"]
    density = case["density_kg_m3"]
    expected_geometry = setup["cut_geometry"]
    exported_geometry = meta["cut_geometry_diagnostics"]
    if fractions_hash(arrays) != expected_geometry["working_fractions_sha256"]:
        raise ValueError(
            "VTR working apertures and volumes do not match the RP-1682 setup"
        )
    for name in ("active_fluid_volume_m3", "discarded_fluid_volume_m3"):
        np.testing.assert_allclose(
            exported_geometry[name], expected_geometry[name], rtol=1e-6
        )
    xx = setup["tap_planes_x_m"]
    face_area = np.diff(z)[:, None] * np.diff(y)[None, :]
    ux_f = face_fractions(arrays)[0]
    centered_aperture = (ux_f[:, :, :-1] + ux_f[:, :, 1:]) / 2
    taps = []
    for station, aperture_y in zip(xx, setup["target_y_centres_m"], strict=True):
        lo, hi, weight = bracket(xc, station)
        pressure = (1 - weight) * arrays["pressure_pa"][:, :, lo] + weight * arrays[
            "pressure_pa"
        ][:, :, hi]
        velocity = (1 - weight) * arrays["velocity_m_s"][:, :, lo] + weight * arrays[
            "velocity_m_s"
        ][:, :, hi]
        active = (arrays["fluid_volume_fraction"][:, :, lo] > 0) & (
            arrays["fluid_volume_fraction"][:, :, hi] > 0
        )
        area = (
            face_area
            * (
                (1 - weight) * centered_aperture[:, :, lo]
                + weight * centered_aperture[:, :, hi]
            )
            * active
        )
        yy, zz = np.meshgrid(yc, zc)
        available = np.column_stack((yy[area > 0], zz[area > 0]))
        points = np.array(
            [aperture_y, setup["target_z_centre_m"]]
        ) + 1.05 * hvac.RADIUS * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        nearest = np.argmin(
            ((available[:, None, :] - points) ** 2).sum(axis=-1), axis=0
        )
        wall = pressure[area > 0][nearest]
        flow = area * velocity[..., 0]
        pv = density / 2 * (velocity**2).sum(axis=-1)
        taps.append(
            {
                "area_weighted_static_pa": float(np.average(pressure, weights=area)),
                "near_wall_cardinal_cell_average_pa": float(wall.mean()),
                "near_wall_cardinal_samples": [
                    [position.tolist(), float(p)]
                    for position, p in zip(available[nearest], wall, strict=True)
                ],
                "section_signed_mass_weighted_total_pa": float(
                    np.average(pressure + pv, weights=flow)
                )
                if flow.sum() > 0
                else None,
            }
        )
    bulk = np.interp(xx, x, q) / setup["station_area_m2"]
    if np.any(bulk <= 0):
        raise ValueError("nonpositive throughflow at RP-1682 pressure taps")
    pv7, pv8 = density / 2 * bulk**2
    reynolds = bulk[0] * setup["diameter_m"] / case["kinematic_viscosity_m2_s"]
    friction = (
        hvac.colebrook(reynolds, setup["experimental_relative_roughness"])
        * pv7
        / setup["diameter_m"]
    )
    correction = setup["published_tare_length_7_to_8_m"] * friction
    drop = (
        taps[0]["near_wall_cardinal_cell_average_pa"]
        - taps[1]["near_wall_cardinal_cell_average_pa"]
    )
    report = {
        "taps": taps,
        "tap_pv7_pa": pv7,
        "tap_pv8_pa": pv8,
        "tap_re7": reynolds,
        "near_wall_pressure_drop_pa": drop,
        "colebrook_tare_pa": correction,
    }
    if setup["kind"] == "straight_tare":
        report["numerical_tare_gradient_pa_per_m"] = drop / (xx[1] - xx[0])
    else:
        report["near_wall_tap_eq_5_2c"] = (drop - correction) / pv8
        point = setup["table_7_measurement_at_target"]
        if point is not None:
            report["table_7_observed_2c"] = point["2c"]
            report["near_wall_tap_eq_5_with_table_7_tare_2c"] = (
                drop
                - point["tare_gradient_pa_m"] * setup["published_tare_length_7_to_8_m"]
            ) / pv8
    return report


def main():  # @entry
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    fixture = parser.add_mutually_exclusive_group()
    fixture.add_argument("--fda-experiments", type=Path)
    fixture.add_argument("--hvac-setup", type=Path)
    args = parser.parse_args()
    meta, arrays = read_cut_field(args.snapshot)
    audit, flux = inspect(meta, arrays)
    report = {
        "step": meta["step"],
        "time_s": meta["time_s"],
        "grid_cells": meta["grid_cells"],
        "solver_revision": meta["solver_revision"],
        "device": meta["device"],
        "continuity": audit,
    }
    if args.fda_experiments:
        report["fda_re500"] = fda_measure(meta, arrays, args.fda_experiments)
    if args.hvac_setup:
        report["hvac_rp1682"] = hvac_measure(
            meta, arrays, json.loads(args.hvac_setup.read_text()), flux
        )
    if args.output:
        hvac.dump(args.output, report)
    else:
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Reconstruct and evaluate the ASHRAE RP-1682 round Z-elbow pilot.

Run with the published pressure-loss data (DOI 10.1080/23744731.2016.1268904)
and fitting-plane dimensions from its companion (DOI 10.1080/23744731.2017.1285176).
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

DIAMETER = 0.3048
RADIUS = DIAMETER / 2
BEND_RADIUS = 1.5 * DIAMETER
OUTLET_DYNAMIC_PRESSURE_PA = 36.6
REYNOLDS = 160217
DENSITY = 1.2
BULK_SPEED = math.sqrt(2 * OUTLET_DYNAMIC_PRESSURE_PA / DENSITY)
VISCOSITY = BULK_SPEED * DIAMETER / REYNOLDS
EXACT_AREA = math.pi * RADIUS**2
ROUGHNESS_RATIO = 0.0005
TAP_7_M = 5.80
TAP_7_TO_ELBOW_CENTRE_M = 0.69
ELBOW_CENTRE_TO_TAP_8_M = 4.11
TAP_8_TO_OUTLET_M = 2.37
PUBLISHED = {
    "2.36": (0.0, 0.72, 0.257, 0.061),
    "4.36": (0.6096, 1.33, 0.237, 0.062),
    "6.40": (1.2192, 1.95, 0.243, 0.062),
    "8.36": (1.8288, 2.55, 0.221, 0.063),
    "10.42": (2.4384, 3.18, 0.210, 0.065),
    "12.40": (3.0480, 3.78, 0.222, 0.063),
}


def dump(path, payload):
    path.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")


def solid_runs(solid):
    switches = np.flatnonzero(np.diff(np.r_[False, solid.ravel(), False]))
    return [[int(lo), int(hi - lo)] for lo, hi in zip(switches[::2], switches[1::2])]


def centres(edges):
    return (edges[1:] + edges[:-1]) / 2


def piecewise_edges(bounds, counts):
    return np.r_[
        np.concatenate(
            [
                np.linspace(lo, hi, n, endpoint=False)
                for lo, hi, n in zip(bounds, bounds[1:], counts)
            ]
        ),
        bounds[-1],
    ]


def z_duct(axes, turn_x, inlet_y, outlet_y, z_mid):
    """Voxelize five equal-turn cylinder pieces per elbow with shared miter planes."""
    angles = np.linspace(0, math.pi / 2, 5)
    half_angles = centres(angles)
    bend_centre = np.array([turn_x, inlet_y + BEND_RADIUS])
    radial = np.column_stack((np.sin(angles), -np.cos(angles)))
    tangent = np.column_stack((np.cos(half_angles), np.sin(half_angles)))
    miter = bend_centre + BEND_RADIUS * np.column_stack(
        (np.sin(half_angles), -np.cos(half_angles))
    ) / math.cos(math.pi / 16)
    first_anchors = bend_centre + BEND_RADIUS * radial
    reflect = np.array([2 * (turn_x + BEND_RADIUS), inlet_y + outlet_y])
    anchors = np.concatenate((first_anchors, reflect - first_anchors[-2::-1]))
    normals = np.concatenate((radial, radial[-2::-1]))
    seams = np.concatenate((miter, reflect - miter[::-1]))
    seam_normals = np.concatenate((tangent, tangent[::-1]))
    x, y, z = (centres(a) for a in axes)
    x, y, z = x[None, None, :], y[None, :, None], z[:, None, None]
    fluid = np.zeros((z.size, y.size, x.size), dtype=bool)
    for index, ((px, py), (rx, ry)) in enumerate(zip(anchors, normals)):
        lateral = rx * (x - px) + ry * (y - py)
        inside = lateral**2 + (z - z_mid) ** 2 < RADIUS**2
        if index > 0:
            (sx, sy), (tx, ty) = seams[index - 1], seam_normals[index - 1]
            inside &= tx * (x - sx) + ty * (y - sy) >= 0
        if index < len(seams):
            (sx, sy), (tx, ty) = seams[index], seam_normals[index]
            inside &= tx * (x - sx) + ty * (y - sy) < 0
        fluid |= inside
    return fluid, seams


def generate(spacing, span, timestep, smagorinsky, wall_flux, imbalance):
    straight = spacing == "straight"
    connector, lint, coefficient, uncertainty = PUBLISHED.get(
        spacing, (0, None, None, None)
    )
    # Measured centre-to-centre tare lengths include the fittings. Each nominal
    # 90-degree centreline arc is split in half to locate the two plane taps.
    half_bend = math.pi * BEND_RADIUS / 4
    turn_x = TAP_7_M + TAP_7_TO_ELBOW_CENTRE_M - half_bend
    end_x = turn_x + 2 * BEND_RADIUS
    tap_8_x = end_x + ELBOW_CENTRE_TO_TAP_8_M - half_bend
    domain_x = tap_8_x + TAP_8_TO_OUTLET_M
    inlet_y = 0.21
    outlet_y = inlet_y + 2 * BEND_RADIUS + connector
    x = piecewise_edges(
        [0, TAP_7_M - 0.27, end_x + 0.28, tap_8_x - 0.28, tap_8_x + 0.28, domain_x],
        [21, 42, 16, 8, 9],
    )
    domain_y = inlet_y + outlet_y
    split = inlet_y + BEND_RADIUS - 0.10
    y = piecewise_edges(
        [0, 0.42, split, domain_y - split, domain_y - 0.42, domain_y], [12, 4, 8, 4, 12]
    )
    domain_z = 0.76 if span == 64 else 0.38
    z = np.linspace(0, domain_z, span + 1)
    if straight:
        # Table 2 provides the laboratory tare section independently of the
        # fitting runs. Preserve their common transverse aperture mesh.
        tap_8_x = TAP_7_M + 9.00
        domain_x = tap_8_x + TAP_8_TO_OUTLET_M
        x = piecewise_edges(
            [
                0,
                TAP_7_M - 0.28,
                TAP_7_M + 0.28,
                tap_8_x - 0.28,
                tap_8_x + 0.28,
                domain_x,
            ],
            [21, 8, 50, 8, 9],
        )
        outlet_y = inlet_y
    axes = (x, y, z)
    h = min(float(np.diff(a).min()) for a in axes) * (1 - 2e-6)
    if timestep is None:
        timestep = 0.29 * h / BULK_SPEED
    if straight:
        yz = (centres(y)[None, :] - inlet_y) ** 2 + (
            centres(z)[:, None] - domain_z / 2
        ) ** 2
        fluid = np.broadcast_to((yz < RADIUS**2)[:, :, None], (span, 40, 96))
        miter = np.empty((0, 2))
    else:
        fluid, miter = z_duct(axes, turn_x, inlet_y, outlet_y, domain_z / 2)
    area = np.diff(z)[:, None] * np.diff(y)[None, :]
    inlet, outlet = fluid[:, :, 0], fluid[:, :, -1]
    inlet_area = float(area[inlet].sum())
    outlet_area = float(area[outlet].sum())
    assert fluid[:, [0, -1], :].sum() == 0 and fluid[[0, -1], :, :].sum() == 0
    assert inlet_area > 0 and math.isclose(inlet_area, outlet_area, rel_tol=1e-10)
    case = {
        "version": 1,
        "geometry": {"type": "voxel_body", "solid_runs": solid_runs(~fluid)},
        "grid_cells": [96, 40, span],
        "cell_edges_m": [a.tolist() for a in axes],
        "cell_size_m": h,
        "time_step_s": timestep,
        "density_kg_m3": DENSITY,
        "kinematic_viscosity_m2_s": VISCOSITY,
        "inlet_speed_m_s": BULK_SPEED * EXACT_AREA / inlet_area,
        "outlet_pressure_pa": 0,
        "inlet": "uniform",
        "axial_inlet_profile": inlet.astype(int).ravel().tolist(),
        "wall": "no_slip",
        "wall_flux": wall_flux,
        "span": "full",
        "pressure": "learned",
        "max_fractional_volume_imbalance_per_step": imbalance,
    }
    if smagorinsky is not None:
        case["turbulence"] = {"model": "smagorinsky", "coefficient": smagorinsky}
    setup = {
        "source_doi": "10.1080/23744731.2016.1268904",
        "setup_companion_doi": "10.1080/23744731.2017.1285176",
        "diameter_m": DIAMETER,
        "turn_radius_m": BEND_RADIUS,
        "centerline_arc_assumption": "nominal circular centreline for tap placement; discretized as five cylindrical gores",
        "kind": "straight_tare" if straight else "z_pair",
        "nominal_intermediate_length_diameters": None if straight else float(spacing),
        "straight_connector_m": connector,
        "published_intermediate_tare_length_m": lint,
        "published_tare_length_7_to_8_m": (
            9.0
            if straight
            else TAP_7_TO_ELBOW_CENTRE_M + lint + ELBOW_CENTRE_TO_TAP_8_M
        ),
        "table_4_regression_2c": coefficient,
        "table_4_95_percent_half_width": uncertainty,
        "table_7_measurement_at_target": (
            {
                "pv8_pa": 36.6,
                "re8": 160217,
                "tare_gradient_pa_m": 2.1,
                "zero_length_pressure_loss_pa": 10.8,
                "2c": 0.294,
            }
            if spacing == "12.40"
            else None
        ),
        "target_y_centres_m": [inlet_y, outlet_y],
        "target_z_centre_m": domain_z / 2,
        "bend_miter_centres_xy_m": miter.tolist(),
        "tap_planes_x_m": [TAP_7_M, tap_8_x],
        "station_area_m2": EXACT_AREA,
        "raster_inlet_area_m2": inlet_area,
        "raster_outlet_area_m2": outlet_area,
        "raster_inlet_faces": int(inlet.sum()),
        "raster_outlet_faces": int(outlet.sum()),
        "fluid_cells": int(fluid.sum()),
        "solid_mask_sha256": hashlib.sha256(
            (~fluid).astype(np.uint8).tobytes()
        ).hexdigest(),
        "target_flow_m3_s": EXACT_AREA * BULK_SPEED,
        "target_bulk_velocity_m_s": BULK_SPEED,
        "target_pv8_pa": OUTLET_DYNAMIC_PRESSURE_PA,
        "target_re8": REYNOLDS,
        "raster_wall_roughness_input": None,
        "experimental_relative_roughness": ROUGHNESS_RATIO,
        "estimated_residence_time_s": (
            domain_x
            if straight
            else domain_x - 2 * BEND_RADIUS + math.pi * BEND_RADIUS + connector
        )
        / BULK_SPEED,
    }
    return case, setup


def colebrook(reynolds, roughness):
    inverse_sqrt = 7.0
    for _ in range(16):
        inverse_sqrt = -2 * math.log10(roughness / 3.7 + 2.51 * inverse_sqrt / reynolds)
    return 1 / inverse_sqrt**2


def tap_measurement(position, aperture_y, z_center, axes, arrays, density):
    _, y, z = axes
    xc, yc, zc = (centres(a) for a in axes)
    right = int(np.searchsorted(xc, position))
    pair = slice(right - 1, right + 1)
    weight = (position - xc[right - 1]) / (xc[right] - xc[right - 1])
    interpolation = np.array([1 - weight, weight])
    fluid = arrays["solid_mask"][:, :, pair] == 0
    if not np.array_equal(fluid[:, :, 0], fluid[:, :, 1]):
        raise ValueError("tap interpolation leaves the straight duct")
    opening = fluid[:, :, 0]
    area = (np.diff(z)[:, None] * np.diff(y)[None, :])[opening]
    p = arrays["pressure_pa"][:, :, pair] @ interpolation
    velocity = np.einsum(
        "zyxc,x->zyc", arrays["velocity_m_s"][:, :, pair, :], interpolation
    )
    pv = density / 2 * (velocity[opening] ** 2).sum(axis=-1)
    weights = area * velocity[opening, 0]
    yy, zz = np.meshgrid(yc, zc)
    available_yz = np.column_stack((yy[opening], zz[opening]))
    ring = available_yz[
        np.argmin(
            (
                (
                    available_yz[:, None, :]
                    - np.array([aperture_y, z_center])
                    - 1.05 * RADIUS * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
                )
                ** 2
            ).sum(axis=-1),
            axis=0,
        )
    ]
    nearest = [
        p[np.argmin(abs(zc - z_tap)), np.argmin(abs(yc - y_tap))]
        for y_tap, z_tap in ring
    ]
    return {
        "section_static_pa": float(np.average(p[opening], weights=area)),
        "near_wall_cardinal_cell_average_pa": float(np.mean(nearest)),
        "near_wall_cardinal_samples": [
            {"yz_m": loc.tolist(), "static_pa": raw} for loc, raw in zip(ring, nearest)
        ],
        "section_signed_mass_weighted_total_pa": float(
            np.average(p[opening] + pv, weights=weights)
        )
        if weights.sum() > 0
        else None,
    }


def measure(snapshot, setup_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from check_field_export import read_field

    meta, arrays = read_field(snapshot)
    setup = json.loads(setup_path.read_text())
    if (
        hashlib.sha256(arrays["solid_mask"].tobytes()).hexdigest()
        != setup["solid_mask_sha256"]
    ):
        raise ValueError(
            "field solid mask does not match the geometry in the RP-1682 setup"
        )
    case = meta["run"]["case"]
    density = float(case["density_kg_m3"])
    axes = [np.asarray(a, dtype=float) for a in meta["cell_edges_m"]]
    x, y, z = axes
    u = arrays["u_xface_m_s"]
    flux = np.einsum("zyx,z,y->x", u, np.diff(z), np.diff(y))
    tap_x = setup["tap_planes_x_m"]
    taps = [
        tap_measurement(pos, centre, setup["target_z_centre_m"], axes, arrays, density)
        for pos, centre in zip(tap_x, setup["target_y_centres_m"])
    ]
    bulk = np.interp(tap_x, x, flux) / setup["station_area_m2"]
    pv7, pv8 = density / 2 * bulk**2
    re7 = bulk[0] * setup["diameter_m"] / case["kinematic_viscosity_m2_s"]
    friction = (
        colebrook(re7, setup["experimental_relative_roughness"])
        * pv7
        / setup["diameter_m"]
    )
    correction = setup["published_tare_length_7_to_8_m"] * friction
    field_fluid = arrays["solid_mask"] == 0
    delta = {
        name: taps[0][name] - taps[1][name]
        for name in taps[0]
        if isinstance(taps[0][name], float) and isinstance(taps[1][name], float)
    }
    if pv8 <= 0 or flux[0] <= 0:
        raise ValueError("nonpositive measurement throughflow")
    measured = {
        "step": meta["step"],
        "time_s": meta["time_s"],
        "device": meta["device"],
        "solver_revision": meta["solver_revision"],
        "inlet_flow_m3_s": float(flux[0]),
        "outlet_flow_m3_s": float(flux[-1]),
        "maximum_x_section_flow_imbalance_fraction": float(
            np.max(abs(flux / flux[0] - 1))
        ),
        "tap_pv7_pa": pv7,
        "tap_pv8_pa": pv8,
        "tap_re7": re7,
        "max_abs_divergence_s_inv": float(
            np.max(abs(arrays["divergence_s_inv"][field_fluid]))
        ),
        "projection_limit_s_inv": meta["divergence_tolerance_s_inv"],
        "taps": taps,
        "raw_pressure_drops_pa": delta,
        "colebrook_tare_gradient_pa_per_m": friction,
        "tare_correction_pa": correction,
    }
    if setup.get("kind") == "straight_tare":
        measured["numerical_tare_gradient_pa_per_m"] = delta[
            "near_wall_cardinal_cell_average_pa"
        ] / (tap_x[1] - tap_x[0])
    else:
        measured["near_wall_tap_eq_5_zero_length_loss_pa"] = (
            delta["near_wall_cardinal_cell_average_pa"] - correction
        )
        measured["near_wall_tap_eq_5_2c"] = (
            measured["near_wall_tap_eq_5_zero_length_loss_pa"] / pv8
        )
        measured["section_mean_static_eq_5_proxy_2c"] = (
            delta["section_static_pa"] - correction
        ) / pv8
        point = setup["table_7_measurement_at_target"]
        if point is not None:
            observed_tare = (
                point["tare_gradient_pa_m"] * setup["published_tare_length_7_to_8_m"]
            )
            measured["near_wall_tap_eq_5_with_table_7_tare_2c"] = (
                delta["near_wall_cardinal_cell_average_pa"] - observed_tare
            ) / pv8
    return measured


def main():
    """@entry Generate RP-1682 inputs or reduce a native VTR snapshot."""
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("case", type=Path)
    prepare.add_argument("--spacing", choices=(*PUBLISHED, "straight"), required=True)
    prepare.add_argument("--span", type=int, choices=(8, 64), default=64)
    prepare.add_argument("--timestep", type=float)
    prepare.add_argument("--smagorinsky", type=float)
    prepare.add_argument(
        "--wall-flux", choices=("linear", "quadratic"), default="linear"
    )
    prepare.add_argument("--imbalance", type=float, default=0.001)
    reduce = commands.add_parser("measure")
    reduce.add_argument("snapshot", type=Path)
    reduce.add_argument("setup", type=Path)
    reduce.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.command == "prepare":
        case, setup = generate(
            args.spacing,
            args.span,
            args.timestep,
            args.smagorinsky,
            args.wall_flux,
            args.imbalance,
        )
        dump(args.case, case)
        dump(args.case.with_suffix(".setup.json"), setup)
    else:
        measured = measure(args.snapshot, args.setup)
        if args.output:
            dump(args.output, measured)
        else:
            print(json.dumps(measured, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

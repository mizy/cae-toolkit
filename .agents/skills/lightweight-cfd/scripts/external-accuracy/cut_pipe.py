"""Build native/WebGPU cut-cell cases for the industrial round-duct benchmarks."""

import argparse
import hashlib
import itertools
import json
import math
import tempfile
from pathlib import Path

import fda_nozzle as fda
import hvac_rp1682 as hvac
import numpy as np


def quadrant_disk_area(y, z, radius):
    """Disk area between the origin and (|y|, |z|), with oriented signs."""
    z_limit = np.minimum(np.abs(z), radius)
    y_limit = np.minimum(np.abs(y), radius)
    flat_limit = np.minimum(y_limit, np.sqrt(np.maximum(0, radius**2 - z_limit**2)))

    def primitive(a):
        return (
            a * np.sqrt(np.maximum(0, radius**2 - a**2))
            + radius**2 * np.arcsin(a / radius)
        ) / 2

    return (
        np.sign(y)
        * np.sign(z)
        * (flat_limit * z_limit + primitive(y_limit) - primitive(flat_limit))
    )


def circular_section(y, z, radius):
    """Exact circle/rectangle intersections for every cell in a YZ plane."""
    primitive = quadrant_disk_area(y[None, :], z[:, None], radius)
    complete = np.diff(z)[:, None] * np.diff(y)[None, :]
    area = np.clip(np.diff(np.diff(primitive, axis=0), axis=1), 0, complete)
    inside = (
        np.hypot(centre_distances(y)[0][None, :], centre_distances(z)[0][:, None])
        < radius
    )
    area[~inside] = 0
    # Differencing the primitive can lose the thin cap of a cell whose edge
    # lands within one input-coordinate ULP of a cylindrical tangency.
    for j, i in np.argwhere(inside & (area < 1e-6 * complete)):
        area[j, i] = integrate_cap(y[i : i + 2], z[j : j + 2], radius)
    return area


def integrate_cap(y, z, radius):
    points, weights = np.polynomial.legendre.leggauss(16)
    ends = np.sqrt(np.maximum(0, (radius - abs(z)) * (radius + abs(z))))
    breaks = np.unique(np.clip(np.r_[y, -ends, ends, -radius, radius], y[0], y[1]))
    integral = 0.0
    for lower, upper in itertools.pairwise(breaks):
        width = (upper - lower) / 2
        nodes = (lower + upper) / 2 + width * points
        extent = np.sqrt(np.maximum(0, (radius - abs(nodes)) * (radius + abs(nodes))))
        integral += width * (overlap(z[0], z[1], extent) @ weights)
    return integral


def overlap(lower, upper, half_interval):
    return np.maximum(
        0, np.minimum(upper, half_interval) - np.maximum(lower, -half_interval)
    )


def round_chords(y, z, radius):
    """Open lengths on positive Y and Z faces of one transverse slice."""
    extent_y = np.sqrt(np.maximum(0, radius**2 - y[None, 1:] ** 2))
    extent_z = np.sqrt(np.maximum(0, radius**2 - z[1:, None] ** 2))
    return (
        overlap(z[:-1, None], z[1:, None], extent_y),
        overlap(y[None, :-1], y[None, 1:], extent_z),
    )


def circle_rectangle_area(y, z, radius):
    y0, y1, z0, z1 = y[None, :-1], y[None, 1:], z[:-1, None], z[1:, None]
    return np.clip(
        quadrant_disk_area(y1, z1, radius)
        - quadrant_disk_area(y1, z0, radius)
        - quadrant_disk_area(y0, z1, radius)
        + quadrant_disk_area(y0, z0, radius),
        0,
        (y1 - y0) * (z1 - z0),
    )


def centre_distances(edges):
    nearest = np.maximum(0, np.maximum(edges[:-1], -edges[1:]))
    farthest = np.maximum(np.abs(edges[:-1]), np.abs(edges[1:]))
    return nearest, farthest


def integrate_radial_fraction(
    r_min, r_max, valid_interval, points, weights, evaluate, complete
):
    """Split where the aperture first opens and becomes completely open."""
    start, end = (np.clip(value, r_min, r_max) for value in valid_interval)
    width = end - start
    partial = sum(
        weight * evaluate(start + node * width)
        for node, weight in zip(points, weights, strict=True)
    )
    return (partial * width / complete + (r_max - end)) / (r_max - r_min)


def round_axial_fractions(x, y, z, radius_in_cell, radius_at_face, order):
    """Integrate an axis-aligned varying radius along each open axial interval."""
    shape = (len(z) - 1, len(y) - 1, len(x) - 1)
    volume = np.zeros(shape)
    faces = np.zeros((*shape, 3))
    x_open = np.diff(z)[:, None] * np.diff(y)[None, :]
    y_bounds = centre_distances(y)
    z_bounds = centre_distances(z)
    volume_breaks = tuple(
        np.hypot(yp[None, :], zp[:, None])
        for yp, zp in zip(y_bounds, z_bounds, strict=True)
    )
    y_breaks = tuple(np.hypot(y[None, 1:], zp[:, None]) for zp in z_bounds)
    z_breaks = tuple(np.hypot(yp[None, :], z[1:, None]) for yp in y_bounds)
    points, weights = np.polynomial.legendre.leggauss(order)
    points = (points + 1) / 2
    weights = weights / 2
    for i, right_face_radius in enumerate(radius_at_face[1:]):
        faces[:, :, i, 0] = circular_section(y, z, right_face_radius) / x_open
        r_min, r_max = sorted(radius_in_cell(i, x[i : i + 2]))
        if r_min == r_max:
            volume[:, :, i] = circular_section(y, z, r_min) / x_open
            y_chord, z_chord = round_chords(y, z, r_min)
            faces[:, :, i, 1] = y_chord / np.diff(z)[:, None]
            faces[:, :, i, 2] = z_chord / np.diff(y)[None, :]
            continue
        volume[:, :, i] = integrate_radial_fraction(
            r_min,
            r_max,
            volume_breaks,
            points,
            weights,
            lambda r: circle_rectangle_area(y, z, r),
            x_open,
        )
        faces[:, :, i, 1] = integrate_radial_fraction(
            r_min,
            r_max,
            y_breaks,
            points,
            weights,
            lambda r: round_chords(y, z, r)[0],
            np.diff(z)[:, None],
        )
        faces[:, :, i, 2] = integrate_radial_fraction(
            r_min,
            r_max,
            z_breaks,
            points,
            weights,
            lambda r: round_chords(y, z, r)[1],
            np.diff(y)[None, :],
        )
    inlet = circular_section(y, z, radius_at_face[0]) / x_open
    return volume, faces, inlet


def circle_parabolic_integral(y, z, radius):
    """Integrate 1-r²/R² on each open inlet rectangle."""
    points, weights = np.polynomial.legendre.leggauss(20)
    pieces = np.sqrt(np.maximum(0, radius**2 - z**2))
    breaks = np.unique(np.r_[-radius, radius, pieces, -pieces, y])
    result = np.zeros((len(z) - 1, len(y) - 1))
    for lower, upper in itertools.pairwise(breaks):
        mid = (lower + upper) / 2
        column = np.searchsorted(y, mid) - 1
        if not (-radius < mid < radius and 0 <= column < result.shape[1]):
            continue
        half = (upper - lower) / 2
        y_nodes = mid + half * points
        z_cut = np.sqrt(np.maximum(0, radius**2 - y_nodes**2))
        lo = np.maximum(z[:-1, None], -z_cut)
        hi = np.minimum(z[1:, None], z_cut)
        integral = np.maximum(0, hi - lo) * (
            1 - (y_nodes**2 + (hi**2 + hi * lo + lo**2) / 3) / radius**2
        )
        result[:, column] += half * (integral @ weights)
    return np.maximum(0, result)


def clean_fractions(values):
    # Quantize before testing the user threshold, matching Rust's f32 data.
    cleaned = np.clip(values, 0, 1)
    cleaned[cleaned > 1 - 1e-10] = 1
    return cleaned.astype(np.float32)


def open_neighbors(fluid):
    return np.stack(
        (
            np.concatenate((fluid[:, :, 1:], np.ones_like(fluid[:, :, :1])), axis=2),
            np.concatenate((fluid[:, 1:, :], np.zeros_like(fluid[:, :1, :])), axis=1),
            np.roll(fluid, -1, axis=0),
        ),
        axis=-1,
    )


def augment_case(
    case, volume, faces, inlet, threshold, target_flow, profile_integral=None
):
    """Encode only deviations from fully open/closed geometry and preserve inlet Q."""
    if not 0 < threshold <= 1:
        raise ValueError("minimum fluid fraction must be in (0, 1]")
    threshold = np.float32(threshold)
    volume, faces, inlet = map(clean_fractions, (volume, faces, inlet))
    raw_fluid = volume > 0
    retained = volume >= threshold
    defaults = raw_fluid[..., None] & open_neighbors(raw_fluid)
    bad_face = np.max(faces[~defaults], initial=0.0)
    bad_inlet = np.max(inlet[~raw_fluid[:, :, 0]], initial=0.0)
    if max(bad_face, bad_inlet) > 2e-7:
        location = np.argwhere((faces == bad_face) & ~defaults)[:1].tolist()
        raise ValueError(
            f"quadrature left positive apertures adjacent to empty cells "
            f"(face {float(bad_face):.3g} at [z,y,x,axis]={location}, inlet {float(bad_inlet):.3g})"
        )
    faces[~defaults] = 0
    inlet[~raw_fluid[:, :, 0]] = 0

    edges = [np.asarray(a, dtype=float) for a in case["cell_edges_m"]]
    dx, dy, dz = map(np.diff, edges)
    face_area = dz[:, None] * dy[None, :]
    active_inlet = inlet * retained[:, :, 0]
    active_outlet = faces[:, :, -1, 0] * retained[:, :, -1]
    open_area = float((active_inlet * face_area).sum())
    outlet_area = float((active_outlet * face_area).sum())
    if min(open_area, outlet_area) <= 0:
        raise ValueError("cut geometry must retain an open inlet and outlet")
    if profile_integral is None:
        profile = (active_inlet > 0).astype(float)
    else:
        profile = np.divide(
            profile_integral,
            active_inlet * face_area,
            out=np.zeros_like(face_area),
            where=active_inlet > 0,
        )
        profile *= open_area / (profile * active_inlet * face_area).sum()

    volume_cells = np.flatnonzero((volume > 0) & (volume < 1))
    face_cells, axes = np.nonzero((faces != defaults).reshape(-1, 3))
    inlet_rows = np.flatnonzero(inlet != raw_fluid[:, :, 0])
    case["geometry"]["solid_runs"] = hvac.solid_runs(~raw_fluid)
    case["inlet_speed_m_s"] = target_flow / open_area
    case["axial_inlet_profile"] = profile.ravel().tolist()
    case["cut_geometry"] = {
        "minimum_fluid_fraction": float(threshold),
        "fluid_volume_fractions": [
            [int(i), float(volume.ravel()[i])] for i in volume_cells
        ],
        "positive_face_open_fractions": [
            [int(i), int(a), float(faces.reshape(-1, 3)[i, a])]
            for i, a in zip(face_cells, axes, strict=True)
        ],
        "inlet_face_open_fractions": [
            [int(row), float(inlet.ravel()[row])] for row in inlet_rows
        ],
    }
    complete_volume = face_area[:, :, None] * dx[None, None, :]
    working_faces = faces * (retained[..., None] & open_neighbors(retained))
    digest = hashlib.sha256()
    for array in (working_faces, volume * retained, active_inlet):
        digest.update(array.astype("<f4").tobytes())
    diag = {
        "input_fluid_volume_m3": float((volume * complete_volume).sum()),
        "active_fluid_volume_m3": float((volume * retained * complete_volume).sum()),
        "discarded_fluid_volume_m3": float(
            (volume * ~retained * complete_volume).sum()
        ),
        "discarded_cells": int((raw_fluid & ~retained).sum()),
        "input_inlet_area_m2": float((inlet * face_area).sum()),
        "input_outlet_area_m2": float((faces[:, :, -1, 0] * face_area).sum()),
        "active_inlet_area_m2": open_area,
        "active_outlet_area_m2": outlet_area,
        "target_flow_m3_s": target_flow,
        "working_fractions_sha256": digest.hexdigest(),
    }
    return case, diag


def fda_case(mesh, dt, threshold, order):
    """Retain the reference fixture and resolve the expansion ledge at its plane."""
    with tempfile.TemporaryDirectory() as temp:
        baseline = Path(temp) / "center-voxel.json"
        fda.make_case(baseline, dt, mesh, "linear")
        case = json.loads(baseline.read_text())
    x, y, z = [np.asarray(axis, dtype=float) for axis in case["cell_edges_m"]]
    y -= fda.CROSS_CENTER
    z -= fda.CROSS_CENTER
    # The archived axis uses float32 coordinates. Place the breakplanes at
    # their corresponding stored edges so the expansion is exactly face-aligned.
    indices = [
        int(np.argmin(abs(x - (v - fda.X_INLET))))
        for v in (fda.TAPER_START, fda.THROAT_START, 0)
    ]
    taper, throat, step = x[indices]

    def radius_in_cell(i, points):
        if i >= indices[2]:
            return np.full_like(points, fda.PIPE_RADIUS)
        return np.interp(points, [taper, throat], [fda.PIPE_RADIUS, fda.THROAT_RADIUS])

    radius_at_face = np.where(
        x > step,
        fda.PIPE_RADIUS,
        np.interp(x, [taper, throat], [fda.PIPE_RADIUS, fda.THROAT_RADIUS]),
    )
    volume, faces, inlet = round_axial_fractions(
        x, y, z, radius_in_cell, radius_at_face, order
    )
    profile = circle_parabolic_integral(y, z, fda.PIPE_RADIUS)
    case, diag = augment_case(
        case, volume, faces, inlet, threshold, fda.FLOW_RATE, profile
    )
    rp, rt = fda.PIPE_RADIUS, fda.THROAT_RADIUS
    throat_area = float(
        (
            faces[:, :, indices[2] - 1, 0] * np.diff(z)[:, None] * np.diff(y)[None, :]
        ).sum()
    )
    diag.update(
        {
            "geometry": "FDA sudden-expansion nozzle Re=500",
            "axial_quadrature_order": order,
            "analytic_fluid_volume_m3": math.pi
            * (
                (taper + x[-1] - step) * rp**2
                + (throat - taper) * (rp**2 + rp * rt + rt**2) / 3
                + (step - throat) * rt**2
            ),
            "analytic_end_area_m2": math.pi * rp**2,
            "expansion_plane_m_from_inlet": step,
            "expansion_face_area_m2": throat_area,
            "analytic_throat_area_m2": math.pi * rt**2,
        }
    )
    return case, diag


def clipped_polygon(polygon, normal, limit):
    """Clip a convex polygon against n·p <= limit."""
    if len(polygon) == 0:
        return polygon
    ends = polygon @ normal - limit
    start = np.roll(polygon, 1, axis=0)
    starts = np.roll(ends, 1)
    output = []
    for p, q, before, after in zip(start, polygon, starts, ends, strict=True):
        if (before <= 0) != (after <= 0):
            output.append(p + (q - p) * (before / (before - after)))
        if after <= 0:
            output.append(q)
    return np.asarray(output)


def polygon_intervals(polygon, positions):
    """Lower and upper polygon ordinates at the supplied abscissae."""
    start = polygon
    end = np.roll(polygon, -1, axis=0)
    run = end[:, 0] - start[:, 0]
    line = np.divide(
        end[:, 1] - start[:, 1], run, out=np.zeros_like(run), where=run != 0
    )
    x = positions[:, None]
    crosses = (
        (run != 0)
        & (x >= np.minimum(start[:, 0], end[:, 0]))
        & (x <= np.maximum(start[:, 0], end[:, 0]))
    )
    ordinates = start[:, 1] + line * (x - start[:, 0])
    lo = np.min(np.where(crosses, ordinates, np.inf), axis=1)
    hi = np.max(np.where(crosses, ordinates, -np.inf), axis=1)
    return lo, hi


def mean_positive_linear(start, end):
    peak = np.maximum(start, end)
    crossing = np.divide(
        peak**2,
        2 * abs(end - start),
        out=np.zeros_like(peak),
        where=(peak > 0) & (start * end < 0),
    )
    return np.where(np.minimum(start, end) >= 0, (start + end) / 2, crossing)


def polygon_grid_areas(polygon, x, y):
    """Exact intersections of a convex polygon with Cartesian rectangles."""
    xmin, xmax = polygon[:, 0].min(), polygon[:, 0].max()
    stations = np.unique(np.r_[x[(x > xmin) & (x < xmax)], polygon[:, 0]])
    lo, hi = polygon_intervals(polygon, stations)
    extent = np.diff(stations)
    center = (stations[:-1] + stations[1:]) / 2
    destination = np.searchsorted(x, center) - 1
    lower_edges, upper_edges = y[None, :-1], y[None, 1:]
    lo, hi = lo[:, None], hi[:, None]
    a, b = hi - lower_edges, lo - lower_edges
    c, d = hi - upper_edges, lo - upper_edges
    overlap_area = (
        mean_positive_linear(a[:-1], a[1:])
        - mean_positive_linear(b[:-1], b[1:])
        - mean_positive_linear(c[:-1], c[1:])
        + mean_positive_linear(d[:-1], d[1:])
    ) * extent[:, None]
    outside = (np.maximum(hi[:-1], hi[1:]) <= lower_edges) | (
        np.minimum(lo[:-1], lo[1:]) >= upper_edges
    )
    overlap_area[outside] = 0
    area = np.zeros((len(x) - 1, len(y) - 1))
    np.add.at(area, destination, np.maximum(0, overlap_area))
    area = area.T
    area[area < 5e-13 * np.diff(y)[:, None] * np.diff(x)[None, :]] = 0
    return area


def polygon_open_lengths(polygon, x, y):
    lo, hi = polygon_intervals(polygon, x)
    return np.maximum(
        0, np.minimum(hi[None, :], y[1:, None]) - np.maximum(lo[None, :], y[:-1, None])
    )


def mitered_duct_segments(setup):
    """Gore axes and dividing planes of the companion RP-1682 reconstruction."""
    inlet_y, outlet_y = setup["target_y_centres_m"]
    if setup["kind"] == "straight_tare":
        return [(np.array([0.0, inlet_y]), np.array([0.0, -1.0]), [])]
    turn_x = (
        hvac.TAP_7_M + hvac.TAP_7_TO_ELBOW_CENTRE_M - math.pi * hvac.BEND_RADIUS / 4
    )
    angles = np.linspace(0, math.pi / 2, 5)
    radial = np.column_stack((np.sin(angles), -np.cos(angles)))
    first_anchors = (
        np.array([turn_x, inlet_y + hvac.BEND_RADIUS]) + hvac.BEND_RADIUS * radial
    )
    reflect = np.array([2 * (turn_x + hvac.BEND_RADIUS), inlet_y + outlet_y])
    anchors = np.concatenate((first_anchors, reflect - first_anchors[-2::-1]))
    normals = np.concatenate((radial, radial[-2::-1]))
    mid = hvac.centres(angles)
    tangent = np.column_stack((np.cos(mid), np.sin(mid)))
    tangents = np.concatenate((tangent, tangent[::-1]))
    seams = [
        (n, n @ p)
        for n, p in zip(tangents, setup["bend_miter_centres_xy_m"], strict=True)
    ]
    return [
        (
            anchor,
            normal,
            ([(-seams[i - 1][0], -seams[i - 1][1])] if i > 0 else [])
            + seams[i : i + 1],
        )
        for i, (anchor, normal) in enumerate(zip(anchors, normals, strict=True))
    ]


def mitered_duct_fractions(x, y, z, segments, radius, order):
    """Integrate exact polygonal cross-cuts through circular cylindrical surfaces."""
    rectangle = np.array([[x[0], y[0]], [x[-1], y[0]], [x[-1], y[-1]], [x[0], y[-1]]])
    nz, ny, nx = len(z) - 1, len(y) - 1, len(x) - 1
    shape = (nz, ny, nx)
    areas_xy = np.diff(y)[:, None] * np.diff(x)[None, :]
    domains = []
    for anchor, normal, seams in segments:
        domain = rectangle
        for n, limit in seams:
            domain = clipped_polygon(domain, n, limit)
        domains.append((domain, normal, normal @ anchor))

    def slice_at(height, include_lines):
        area = np.zeros((ny, nx))
        x_lengths = np.zeros((ny, nx + 1))
        y_lengths = np.zeros((ny + 1, nx))
        if abs(height) >= radius:
            return area, x_lengths, y_lengths
        half_width = math.sqrt((radius - abs(height)) * (radius + abs(height)))
        for domain, normal, centre in domains:
            polygon = clipped_polygon(domain, normal, centre + half_width)
            polygon = clipped_polygon(polygon, -normal, half_width - centre)
            if len(polygon) < 3:
                continue
            area += polygon_grid_areas(polygon, x, y)
            if include_lines:
                x_lengths += polygon_open_lengths(polygon, x, y)
                y_lengths += polygon_open_lengths(polygon[:, ::-1], y, x).T
        return area, x_lengths, y_lengths

    volume = np.zeros(shape)
    faces = np.zeros((*shape, 3))
    points, weights = np.polynomial.legendre.leggauss(order)

    def integrate_slab(lower, upper, boundaries):
        total_area, total_x, total_y = np.zeros((3, ny, nx))
        for left, right in itertools.pairwise(boundaries):
            half = abs(right - left) / 2
            normalized = weights * half / (upper - lower)
            for height, weight in zip(
                (right + left) / 2 + half * points, normalized, strict=True
            ):
                area, x_lengths, y_lengths = slice_at(height, True)
                total_area += weight * area / areas_xy
                total_x += weight * x_lengths[:, 1:] / np.diff(y)[:, None]
                total_y += weight * y_lengths[1:] / np.diff(x)[None, :]
        return total_area, total_x, total_y

    for k, (lower, upper) in enumerate(itertools.pairwise(z)):
        faces[k, :, :, 2] = slice_at(upper, False)[0] / areas_xy
        lo, hi = max(lower, -radius), min(upper, radius)
        if lo >= hi:
            continue
        peak = np.clip(0, lo, hi)
        support = slice_at(peak, False)[0] > 0
        for depth in (0, 3, 7, 12):
            # At the closest plane to the duct midline a very thin sliver can
            # open between the first quadrature node and the plane itself.
            # Refine toward that plane rather than erasing its shared aperture.
            splits = 2.0 ** -np.arange(depth + 1)[::-1]
            boundaries = np.sort(
                np.unique(
                    np.r_[
                        peak + splits * (lo - peak), peak, peak + splits * (hi - peak)
                    ]
                )
            )
            candidate = integrate_slab(lower, upper, boundaries)
            if not np.any(support & (candidate[0] == 0)):
                break
        volume[k], faces[k, :, :, 0], faces[k, :, :, 1] = candidate
    return volume, faces


def hvac_case(spacing, dt, span, threshold, order, roughness):
    case, setup = hvac.generate(spacing, span, dt, None, "linear", 0.001)
    if roughness is not None:
        case["turbulent_wall"] = {"roughness_m": roughness}
    case["cell_edges_m"] = [
        np.asarray(edge, dtype=np.float32).astype(float).tolist()
        for edge in case["cell_edges_m"]
    ]
    x, y, z = [np.asarray(axis, dtype=float) for axis in case["cell_edges_m"]]
    z -= setup["target_z_centre_m"]
    if spacing == "straight":
        local_y = y - setup["target_y_centres_m"][0]
        radii = np.full_like(x, hvac.RADIUS)

        def radius_in_cell(_, points):
            return np.full_like(points, hvac.RADIUS)

        volume, faces, inlet = round_axial_fractions(
            x, local_y, z, radius_in_cell, radii, order
        )
    else:
        volume, faces = mitered_duct_fractions(
            x, y, z, mitered_duct_segments(setup), hvac.RADIUS, order
        )
        face_area = np.diff(z)[:, None] * np.diff(y)[None, :]
        inlet_y, outlet_y = setup["target_y_centres_m"]
        inlet = circular_section(y - inlet_y, z, hvac.RADIUS) / face_area
        faces[:, :, -1, 0] = circular_section(y - outlet_y, z, hvac.RADIUS) / face_area
    case, diag = augment_case(
        case, volume, faces, inlet, threshold, setup["target_flow_m3_s"]
    )
    setup["cut_geometry"] = diag | {
        "span_quadrature_order": order,
        "input_wall_roughness_m": roughness,
        "analytic_end_area_m2": hvac.EXACT_AREA,
    }
    return case, setup


def main():  # @entry
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="geometry", required=True)
    nozzle = sub.add_parser("fda")
    nozzle.add_argument("--mesh", choices=("uniform", "throat"), default="uniform")
    nozzle.add_argument("--dt", type=float, default=0.00025)
    duct = sub.add_parser("hvac")
    duct.add_argument(
        "--spacing", choices=(*hvac.PUBLISHED, "straight"), default="12.40"
    )
    duct.add_argument("--dt", type=float)
    duct.add_argument("--span", type=int, choices=(8, 64), default=64)
    duct.add_argument(
        "--roughness-m",
        type=float,
        help="enable the equilibrium wall model at this equivalent sand-grain roughness",
    )
    for command in (nozzle, duct):
        command.add_argument("output", type=Path)
        command.add_argument("--setup", type=Path)
        command.add_argument("--minimum-fluid-fraction", type=float, default=0.05)
        command.add_argument("--quadrature-order", type=int, default=12)
    args = parser.parse_args()
    if not 2 <= args.quadrature_order <= 48:
        parser.error("quadrature order must be between 2 and 48")
    if args.geometry == "fda":
        case, diag = fda_case(
            args.mesh, args.dt, args.minimum_fluid_fraction, args.quadrature_order
        )
        setup = diag
    else:
        case, setup = hvac_case(
            args.spacing,
            args.dt,
            args.span,
            args.minimum_fluid_fraction,
            args.quadrature_order,
            args.roughness_m,
        )
        diag = setup["cut_geometry"]
    hvac.dump(args.output, case)
    if args.setup:
        hvac.dump(args.setup, setup)
    print(json.dumps(diag, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

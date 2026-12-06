"""Build and audit the DFG periodic cylinder's optional immersed side wall."""

import math
import struct

import numpy as np

STL_SIDES = 512
MARKERS_AROUND = 64


def fingerprint(data):
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ int(byte)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"fnv1a64-{value:016x}"


def register_cylinder(case, path, centre, diameter):
    """Bind exact side markers to a closed STL and the matching display raster."""
    cx, cy = centre
    radius = diameter / 2
    nx, ny, nz = case["grid_cells"]
    span = case["cell_edges_m"][2][-1]
    angles = 2 * np.pi * np.arange(STL_SIDES) / STL_SIDES
    x, y = cx + radius * np.cos(angles), cy + radius * np.sin(angles)
    lower, upper = (np.column_stack((x, y, np.full(STL_SIDES, z))) for z in (0, span))
    triangles = []
    for i in range(STL_SIDES):
        j = (i + 1) % STL_SIDES
        triangles.extend(
            [
                (lower[i], lower[j], upper[j]),
                (lower[i], upper[j], upper[i]),
                ((cx, cy, 0), lower[j], lower[i]),
                ((cx, cy, span), upper[i], upper[j]),
            ]
        )
    triangles = np.asarray(triangles, dtype="<f4")
    stl = bytearray(
        b"DFG 2D-1 closed cylinder for periodic side wall provenance".ljust(80, b" ")
    )
    stl.extend(struct.pack("<I", len(triangles)))
    for a, b, c in triangles:
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        stl.extend(struct.pack("<12fH", *normal, *a, *b, *c, 0))
    path.write_bytes(stl)

    raster = np.zeros(nx * ny * nz, dtype=np.uint8)
    for start, count in case["geometry"]["solid_runs"]:
        raster[start : start + count] = 1
    source = fingerprint(stl)
    volume = float(
        np.einsum(
            "ij,ij->",
            triangles[:, 0],
            np.cross(triangles[:, 1], triangles[:, 2]),
            dtype=np.float64,
        )
        / 6
    )
    case["source_mesh"] = {
        "source_fnv1a64": source,
        "raster_fnv1a64": fingerprint(raster),
        "translation_m": [0, 0, 0],
        "bounds_m": [
            triangles.min(axis=(0, 1)).tolist(),
            triangles.max(axis=(0, 1)).tolist(),
        ],
        "triangle_count": len(triangles),
        "mesh_volume_m3": volume,
        "cell_size_m": case["cell_size_m"],
        "scale_to_m": 1.0,
    }
    area = math.pi * diameter * span / (MARKERS_AROUND * nz)
    # The closed STL caps register the geometry. Only the lateral surface is a
    # physical wall in the span-periodic flow.
    case["immersed_wall"] = {
        "source_fnv1a64": source,
        "markers": [
            [
                cx + radius * math.cos(2 * math.pi * j / MARKERS_AROUND),
                cy + radius * math.sin(2 * math.pi * j / MARKERS_AROUND),
                (k + 0.5) * span / nz,
                area,
            ]
            for k in range(nz)
            for j in range(MARKERS_AROUND)
        ],
    }


def interpolate_xy(field, x, y, x_nodes, y_nodes):
    return np.interp(y, y_nodes, [np.interp(x, x_nodes, row) for row in field])


def audit_cylinder_wall(case, edges, faces, centre, diameter, mean):
    """Check the registered geometry and measure velocity on the exact MAC markers."""
    x, y, z = edges
    xc, yc, zc = (0.5 * (e[1:] + e[:-1]) for e in edges)
    u, v, w = faces
    markers = np.asarray(case["immersed_wall"]["markers"], dtype=float)
    radius = diameter / 2
    radial = (markers[:, :2] - centre) / radius
    np.testing.assert_allclose(np.linalg.norm(radial, axis=1), 1, rtol=0, atol=4e-7)
    area = float(markers[:, 3].sum())
    np.testing.assert_allclose(area, np.pi * diameter * z[-1], rtol=1e-7)
    distance = np.hypot(xc[None, :] - centre[0], yc[:, None] - centre[1])
    raster_margin = float(np.min(abs(distance - radius)))
    sagitta = radius * (1 - math.cos(math.pi / STL_SIDES))
    if raster_margin <= sagitta:
        raise ValueError(
            "STL and analytic circle may classify a cell centre differently"
        )

    velocity = []
    for mx, my, mz, _ in markers:
        k = int(np.argmin(abs(mz - zc)))
        if abs(mz - zc[k]) > 5e-8:
            raise ValueError(
                "expected an immersed marker in the middle of a periodic strip"
            )
        velocity.append(
            [
                interpolate_xy(u[k], mx, my, x, yc),
                interpolate_xy(v[k], mx, my, xc, y),
                interpolate_xy(0.5 * (w[k] + w[k + 1]), mx, my, xc, yc),
            ]
        )
    velocity = np.asarray(velocity)
    normals = np.c_[radial, np.zeros(len(markers))]
    normal = np.sum(velocity * normals, axis=1)
    tangent = np.linalg.norm(velocity - normal[:, None] * normals, axis=1)
    return {
        "source_fnv1a64": case["source_mesh"]["source_fnv1a64"],
        "quadrature_count": len(markers),
        "area_m2": area,
        "minimum_radial_cell_center_margin_m": raster_margin,
        "maximum_polygon_sagitta_m": sagitta,
        "normal_rms_over_inlet_mean": float(np.sqrt(np.mean(normal**2)) / mean),
        "tangent_rms_over_inlet_mean": float(np.sqrt(np.mean(tangent**2)) / mean),
        "absolute_leakage_over_inlet_flow": float(
            np.dot(abs(normal), markers[:, 3]) / (mean * y[-1] * z[-1])
        ),
    }

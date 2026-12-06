"""Area-weighted wall markers on a registered STL for a graded Cartesian grid."""

from collections import defaultdict

import numpy as np


def _clip(polygon, axis, edge, keep_lower):
    signed = polygon[:, axis] - edge
    inside = signed <= 0 if keep_lower else signed >= 0
    if np.all(inside):
        return polygon
    clipped = []
    for i, end in enumerate(polygon):
        previous = i - 1
        if inside[i] != inside[previous]:
            start = polygon[previous]
            fraction = signed[previous] / (signed[previous] - signed[i])
            intersection = start + fraction * (end - start)
            intersection[axis] = edge
            clipped.append(intersection)
        if inside[i]:
            clipped.append(end)
    return np.asarray(clipped)


def _grid_patches(polygon, axes, first, last, cell=()):
    axis = len(cell)
    if axis == 3:
        yield cell, polygon
        return
    edges = axes[axis]
    for index in range(first[axis], last[axis] + 1):
        piece = polygon
        if index > first[axis]:
            piece = _clip(piece, axis, edges[index], keep_lower=False)
        if len(piece) >= 3 and index < last[axis]:
            piece = _clip(piece, axis, edges[index + 1], keep_lower=True)
        if len(piece) >= 3:
            yield from _grid_patches(piece, axes, first, last, (*cell, index))


def _closest_on_patch(point, polygon, normal):
    offsets = point - polygon
    projected = point - (offsets[0] @ normal) * normal
    edges = np.roll(polygon, -1, axis=0) - polygon
    if np.all(np.cross(edges, projected - polygon) @ normal >= 0):
        return projected

    edge_lengths2 = np.einsum("ij,ij->i", edges, edges)
    fractions = np.divide(
        np.einsum("ij,ij->i", offsets, edges),
        edge_lengths2,
        out=np.zeros(len(edges)),
        where=edge_lengths2 > 0,
    )
    candidates = polygon + np.clip(fractions, 0, 1)[:, None] * edges
    distances2 = np.sum((point - candidates) ** 2, axis=1)
    return candidates[np.argmin(distances2)]


def wall_markers(triangles, axes):
    """Return [x, y, z, area] rows with one point per intersected cell and orientation."""
    triangles = np.asarray(triangles, dtype=np.float64)
    if any(
        np.any(triangles[:, :, axis] < edges[0]) or np.any(triangles[:, :, axis] > edges[-1])
        for axis, edges in enumerate(axes)
    ):
        raise ValueError("registered STL must lie within the quadrature grid")
    edges_a, edges_b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    doubled_normals = np.cross(edges_a, edges_b)
    doubled_areas = np.linalg.norm(doubled_normals, axis=1)
    # The tunnel already imposes the floor wall where the downward caps coincide.
    floor_contact = np.all(triangles[:, :, 1] == axes[1][0], axis=1) & (doubled_normals[:, 1] < 0)
    retained = (doubled_areas > 0) & ~floor_contact
    if not np.any(retained):
        raise ValueError("registered STL has no exposed wall area")
    triangles = triangles[retained]
    doubled_areas = doubled_areas[retained]
    normals = doubled_normals[retained] / doubled_areas[:, None]
    directions = np.argmax(abs(normals), axis=1)
    # Separate differently oriented patches inside any one cell, including opposite
    # sides of a narrow support. Tiny facets that share a patch contribute only area.
    orientations = 2 * directions + (normals[np.arange(len(normals)), directions] > 0)
    lows, highs = triangles.min(axis=1), triangles.max(axis=1)
    first = np.column_stack([
        np.searchsorted(edges, lows[:, axis], side="right") - 1 for axis, edges in enumerate(axes)
    ])
    last = np.column_stack([
        np.searchsorted(edges, highs[:, axis], side="left") - 1 for axis, edges in enumerate(axes)
    ])
    # A face exactly on a grid plane belongs to one cell, so it is integrated once.
    first = np.clip(first, 0, np.asarray([len(edges) - 2 for edges in axes]))
    last = np.maximum(first, last)

    patches = defaultdict(list)
    for triangle, normal, doubled_area, orientation, low, high in zip(
        triangles, normals, doubled_areas, orientations, first, last
    ):
        for cell, polygon in _grid_patches(triangle, axes, low, high):
            if polygon is triangle:
                area = 0.5 * doubled_area
                centroid = triangle.mean(axis=0)
            else:
                # Integrate the polygon with a fan that stays on the original triangle.
                a, b = polygon[1:-1] - polygon[0], polygon[2:] - polygon[0]
                areas = 0.5 * (np.cross(a, b) @ normal)
                area = areas.sum()
                if area <= 0:
                    continue
                centroid = polygon[0] + (areas @ (a + b)) / (3 * area)
            patches[(*cell, orientation)].append((area, centroid, polygon, normal))

    markers = []
    for key in sorted(patches):
        areas, centroids, polygons, patch_normals = zip(*patches[key])
        area = sum(areas)
        center = (np.asarray(areas) @ np.asarray(centroids)) / area
        # An average over curved faces can sit inside the STL. Use the nearest point
        # on one of the contributing polygons, within this cell and orientation.
        candidates = (
            _closest_on_patch(center, polygon, normal)
            for polygon, normal in zip(polygons, patch_normals)
        )
        point = min(
            candidates,
            key=lambda point: np.sum((point - center) ** 2),
        )
        markers.append([*map(float, point), float(area)])
    exposed_area = 0.5 * doubled_areas.sum()
    if not np.isclose(sum(row[3] for row in markers), exposed_area, rtol=1e-10, atol=0):
        raise ValueError("quadrature area differs from the exposed registered STL area")
    return markers

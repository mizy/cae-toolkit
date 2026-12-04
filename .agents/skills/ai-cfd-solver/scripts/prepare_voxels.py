"""Adaptive unsigned triangle-distance grids in a declared Cartesian reference frame."""

from itertools import product

import numpy as np


def intersects_box(triangles, center, half):
    """Separating axes are the box axes, face normal and nine edge cross products."""
    verts = triangles - center
    overlaps = ((verts.min(1) <= half) & (verts.max(1) >= -half)).all(1)
    verts = verts[overlaps]
    if not len(verts):
        return False
    edges = np.roll(verts, -1, axis=1) - verts
    normal = np.cross(edges[:, 0], edges[:, 1])
    cross = np.cross(edges[:, :, None], np.eye(3)).reshape(-1, 9, 3)
    axes = np.concatenate((normal[:, None], cross), axis=1)
    projected = np.einsum("nvc,nac->nva", verts, axes)
    radius = half * abs(axes).sum(2)
    return ((projected.min(1) <= radius) & (projected.max(1) >= -radius)).all(1).any()


class TriangleSurface:
    def __init__(self, triangles, closed_solid):
        import pyvista as pv
        from vtkmodules.all import vtkSelectEnclosedPoints, vtkStaticCellLocator

        triangles = np.asarray(triangles)
        if (
            triangles.ndim != 3
            or triangles.shape[1:] != (3, 3)
            or not np.isfinite(triangles).all()
        ):
            raise ValueError("Expected finite source triangles [N,3,3]")
        cross = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        lengths = np.linalg.norm(cross, axis=1)
        valid = lengths > 0
        if not valid.any():
            raise ValueError("Mesh contains no non-degenerate triangles")
        points = triangles if valid.all() else triangles[valid]
        self.triangles = points
        self.normals = cross[valid] / lengths[valid, None]
        self.mesh = pv.PolyData.from_regular_faces(
            points.reshape(-1, 3), np.arange(points.size // 3).reshape(-1, 3)
        )
        self.locator = vtkStaticCellLocator()
        self.locator.SetDataSet(self.mesh)
        self.locator.BuildLocator()
        self.enclosed = None
        if closed_solid:
            welded = self.mesh.clean(tolerance=0)
            if not welded.is_manifold:
                raise ValueError("closed_solid requires a closed manifold surface")
            self.enclosed = vtkSelectEnclosedPoints()
            self.enclosed.Initialize(welded)
            self.welded = welded

    def nearest(self, points):
        from vtkmodules.vtkCommonCore import reference

        cell, sub, d2 = reference(0), reference(0), reference(0.0)
        near = np.empty_like(points)
        distance = np.empty(len(points))
        faces = np.empty(len(points), np.int64)
        for i, p in enumerate(points):
            self.locator.FindClosestPoint(p, near[i], cell, sub, d2)
            distance[i] = max(0, float(d2)) ** 0.5
            faces[i] = int(cell)
        return distance, near, self.normals[faces]

    def features(self, xyz, pitch):
        from vtkmodules.all import vtkIdList

        d, near, normals = self.nearest(xyz)
        half = pitch / 2
        eps = pitch * 1e-7
        hit = abs(xyz - near).max(axis=1) <= half + eps
        # Nearest point inside the box proves overlap. For the remaining possible
        # intersections use an exact cell/box test, including open triangle soups.
        candidates = vtkIdList()
        for i in np.flatnonzero(~hit & (d <= np.sqrt(3) * half + eps)):
            bounds = np.stack(
                (xyz[i] - half - eps, xyz[i] + half + eps), axis=1
            ).ravel()
            self.locator.FindCellsWithinBounds(bounds, candidates)
            count = candidates.GetNumberOfIds()
            for start in range(0, count, 256):
                ids = [
                    candidates.GetId(j) for j in range(start, min(start + 256, count))
                ]
                if intersects_box(self.triangles[ids], xyz[i], half + eps):
                    hit[i] = True
                    break
        sign = np.zeros(len(xyz))
        known = np.zeros(len(xyz))
        if self.enclosed is not None:
            known = d > eps
            sign = (
                np.array([1 - 2 * self.enclosed.IsInsideSurface(p) for p in xyz])
                * known
            )
        # n n^T retains plane orientation under arbitrary reversal of triangle winding.
        a, b = np.triu_indices(3)
        data = np.column_stack(
            (
                np.minimum(d / pitch, 4),
                hit,
                sign,
                known,
                np.clip((near - xyz) / pitch, -4, 4),
                normals[:, a] * normals[:, b],
            )
        )
        return data.astype("f4"), near, normals

    def needs_detail(self, center, anchor, normal, pitch, tolerance, steps):
        # Compare the original UDF against the plane of the nearest source triangle.
        # Volume witnesses reveal folds/second sheets. Projected witnesses reveal
        # coplanar holes and free edges even when all source normals agree.
        stencil = np.asarray(list(product((-0.5, 0, 0.5), repeat=3)))
        points = center + pitch * stencil
        axis = abs(normal).argmax()
        other = [i for i in range(3) if i != axis]
        axis_pos = np.linspace(-0.5, 0.5, steps + 1) * pitch
        uv = np.stack(np.meshgrid(axis_pos, axis_pos, indexing="ij"), axis=-1).reshape(
            -1, 2
        )
        plane = np.broadcast_to(center, (len(uv), 3)).copy()
        plane[:, other] += uv
        plane[:, axis] += ((anchor - plane) @ normal) / normal[axis]
        inside = abs(plane[:, axis] - center[axis]) <= pitch * (0.5 + 1e-7)
        points = np.concatenate((points, plane[inside]))
        distance = self.nearest(points)[0]
        expected = abs((points - anchor) @ normal)
        return np.max(abs(distance - expected)) > tolerance


def prepare_voxels(
    triangles, bounds, *, coarse_size=None, ratio=4, tolerance=None, closed_solid=False
):
    """@entry Cache geometry only. All settings and vertices use the same length units."""
    bounds = np.asarray(bounds, dtype=float)
    if (
        bounds.shape != (2, 3)
        or not np.isfinite(bounds).all()
        or (bounds[1] <= bounds[0]).any()
    ):
        raise ValueError("Expected finite positive voxel bounds")
    span = bounds[1] - bounds[0]
    pitch = float(span.max() / 8 if coarse_size is None else coarse_size)
    tol = float(pitch / (2 * ratio) if tolerance is None and ratio else tolerance or 0)
    if (
        not np.isfinite([pitch, tol]).all()
        or min(pitch, tol) <= 0
        or not isinstance(ratio, int)
        or ratio < 2
        or ratio % 2
    ):
        raise ValueError(
            "Expected positive coarse_size/tolerance and an even ratio >= 2"
        )
    if not isinstance(closed_solid, bool):
        raise TypeError("closed_solid must be boolean")
    tri = np.asarray(triangles)
    if (
        not tri.size
        or (tri.min(axis=(0, 1)) < bounds[0] - pitch * 1e-6).any()
        or (tri.max(axis=(0, 1)) > bounds[1] + pitch * 1e-6).any()
    ):
        raise ValueError("Source triangles outside declared geometry bounds")
    surface = TriangleSurface(tri, closed_solid)
    shape = np.maximum(1, np.ceil(span / pitch - 1e-9).astype(np.int64))
    ijk = np.indices(shape).reshape(3, -1).T
    xyz = bounds[0] + (ijk + 0.5) * pitch
    coarse, anchors, normals = surface.features(xyz, pitch)
    steps = max(ratio, int(np.ceil(pitch / tol)))
    parents = np.array(
        [
            i
            for i in np.flatnonzero(coarse[:, 1])
            if surface.needs_detail(xyz[i], anchors[i], normals[i], pitch, tol, steps)
        ],
        dtype=np.int64,
    )
    sub = np.indices((ratio,) * 3).reshape(3, -1).T
    fine = np.empty((len(parents), ratio**3, coarse.shape[-1]), dtype=np.float32)
    for start in range(0, len(parents), 64):
        ids = parents[start : start + 64]
        coords = bounds[0] + (ijk[ids, None] + (sub + 0.5) / ratio) * pitch
        fine[start : start + len(ids)] = surface.features(
            coords.reshape(-1, 3), pitch / ratio
        )[0].reshape(len(ids), ratio**3, -1)
    return {
        "voxel_origin": bounds[0],
        "voxel_shape": shape,
        "voxel_pitch": pitch,
        "voxel_ratio": ratio,
        "voxel_tolerance": tol,
        "voxel_coarse": coarse,
        "voxel_parents": parents,
        "voxel_fine": fine,
    }

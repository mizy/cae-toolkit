"""@entry Prepare paired fields from local public COMSOL and steady CFD archives."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from latent_loop.network import GRID, GEOMETRY_GRID, PROFILES
from prepare_voxels import TriangleSurface, prepare_voxels

CORNERS = np.indices((2, 2, 2)).reshape(3, -1).T


def axes(shape):
    return (np.indices(shape).reshape(3, -1).T + .5) / shape


def geometry_features(xyz, distance, nearest, normal, pitch):
    relative = nearest - xyz
    a, b = np.triu_indices(3)
    return np.column_stack((
        np.minimum(abs(distance) / pitch, 4),
        abs(relative).max(1) <= pitch / 2,
        np.sign(distance), np.ones(len(xyz)), np.clip(relative / pitch, -4, 4),
        normal[:, a] * normal[:, b],
    )).astype("f4")


def cylinder_geometry(xy, cells, low, span):
    edges, counts = np.unique(np.sort(np.concatenate((
        cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]],
    )), axis=1), axis=0, return_counts=True)
    edge = xy[edges[counts == 1]]
    middle = edge.mean(1)
    outside = (np.isclose(middle, low[:2]) | np.isclose(middle, low[:2] + span[:2])).any(1)
    ring = edge[~outside]
    center = (ring.min((0, 1)) + ring.max((0, 1))) / 2
    diameter = float(np.ptp(ring[..., 0]))
    segment = ring[:, 1] - ring[:, 0]
    length2 = (segment ** 2).sum(-1)

    def evaluate(q):
        p = q[:, :2] * span[:2] + low[:2]
        offset = p[:, None] - ring[None, :, 0]
        fraction = ((offset * segment).sum(-1) / length2).clip(0, 1)
        candidates = ring[None, :, 0] + fraction[..., None] * segment
        d2 = ((candidates - p[:, None]) ** 2).sum(-1)
        selected = d2.argmin(1)
        nearest_xy = candidates[np.arange(len(p)), selected]
        unit_xy = (nearest_xy - low[:2]) / span[:2]
        delta = unit_xy - q[:, :2]
        orientation = np.where(np.linalg.norm(p - center, axis=1) < diameter / 2, -1, 1)
        normal = (unit_xy - (center - low[:2]) / span[:2])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(1e-10)
        return (
            np.linalg.norm(delta, axis=1) * orientation,
            np.column_stack((unit_xy, q[:, 2])),
            np.column_stack((normal, np.zeros(len(q)))),
        )

    return evaluate, center, diameter


def local_geometry(evaluate):
    xyz = axes(GEOMETRY_GRID)
    d, near, norms = evaluate(xyz)
    coarse = geometry_features(xyz, d, near, norms, 1 / 6)
    # Bound planar circular obstacles exactly along z; near-surface parents
    # capture even a cylinder entirely between coarse centers.
    offsets = CORNERS - .5
    probes = (xyz[:, None] + offsets / 6).reshape(-1, 3)
    signed = evaluate(probes)[0].reshape(len(xyz), 8)
    parent = np.flatnonzero((abs(d) < .15) | ((signed.min(1) <= 0) & (signed.max(1) >= 0)))
    child = (xyz[parent, None] + (axes((4, 4, 4)) - .5) / 6).reshape(-1, 3)
    fine = geometry_features(child, *evaluate(child), 1 / 24)
    return coarse, parent, fine.reshape(len(parent), 64, 13)


def geom_lookup(q, parents):
    scaled = q.clip(0, 1 - 1e-8) * 6
    ijk = np.minimum(np.floor(scaled).astype(int), 5)
    coarse = np.ravel_multi_index(ijk.T, GEOMETRY_GRID)
    row_at = np.full(216, -1)
    row_at[parents] = np.arange(len(parents))
    row = row_at[coarse]
    fine = (scaled - ijk) * 4 - .5
    base = np.floor(fine)
    child = (base[:, None] + CORNERS).astype(int).clip(0, 3)
    child_ids = np.ravel_multi_index(child.reshape(-1, 3).T, (4, 4, 4)).reshape(-1, 8)
    weights = np.prod(np.where(CORNERS, (fine - base)[:, None], (1 - fine + base)[:, None]), -1)
    ids = np.where(row[:, None] >= 0, 216 + row[:, None] * 64 + child_ids, 216 + len(parents) * 64)
    return np.column_stack((coarse, ids)), np.column_stack((np.ones(len(q)), weights * (row[:, None] >= 0))).astype("f4")


def field_stencil(q, wet, wall, wall_normal, grid=GRID):
    size = np.array(grid)
    scaled = q * size - .5
    base = np.floor(scaled)
    ijk = (base[:, None] + CORNERS).astype(int).clip(0, size - 1)
    ids = np.ravel_multi_index(ijk.reshape(-1, 3).T, grid).reshape(-1, 8)
    weights = np.prod(np.where(CORNERS, (scaled - base)[:, None], (1 - scaled + base)[:, None]), -1)
    same_side = (((ijk + .5) / size - wall[:, None]) * wall_normal[:, None]).sum(-1) >= -1e-6
    near = (abs(q - wall) <= 1.5 / size).all(1)
    weights *= wet[ids] & (same_side | ~near[:, None])
    missing = weights.sum(-1) <= 1e-8
    if missing.any():
        sites = np.flatnonzero(wet)
        _, nearest = cKDTree(axes(grid)[sites]).query(q[missing])
        ids[missing] = sites[nearest, None]
        weights[missing] = [1, 0, 0, 0, 0, 0, 0, 0]
    return ids, (weights / weights.sum(-1, keepdims=True)).astype("f4"), ~missing


def condition(speed, span, steady, boundary, reynolds=None):
    raw = np.zeros(50, "f4")
    raw[0] = math.log1p(speed)
    raw[3] = 0 if reynolds is None else math.log(reynolds) / 10
    raw[9:12] = np.log(span / span.max())
    raw[13] = steady
    raw[14:] = np.eye(6, dtype="f4")[boundary].reshape(-1)
    return raw


def query_data(evaluate, parents, wet, points, grid=GRID):
    d, near, normals = evaluate(points)
    qgids, qgweights = geom_lookup(points, parents)
    ids, weights, valid = field_stencil(points, wet, near, normals, grid)
    wall = np.column_stack((abs(d), near - points, normals, np.ones(len(points)))).astype("f4")
    return dict(xyz=points.astype("f4"), qids=ids, qweights=weights, qgids=qgids,
                qgweights=qgweights, wall=wall, qvalid=valid)


def geometry_data(evaluate, geometry, points, grid=GRID):
    coarse, parents, fine = geometry
    xyz = axes(grid)
    wet = evaluate(xyz)[0] >= 0
    gids, gweights = geom_lookup(xyz, parents)
    return dict(coarse=coarse, parents=parents, fine=fine, wet=wet, gids=gids, gweights=gweights,
                **query_data(evaluate, parents, wet, points, grid))


def mesh_field_sources(xy, cells, low, span, grid=GRID):
    import matplotlib.tri as tri

    lattice = axes(grid)[:, :2] * span[:2] + low[:2]
    triangulation = tri.Triangulation(xy[:, 0], xy[:, 1], cells)
    t = triangulation.get_trifinder()(*lattice.T)
    outside = t < 0
    ids = cells[t.clip(0)]
    triangle = xy[ids]
    basis = np.transpose(triangle[:, 1:] - triangle[:, :1], (0, 2, 1))
    uv = np.linalg.solve(basis, (lattice - triangle[:, 0])[..., None])[..., 0]
    weights = np.column_stack((1 - uv.sum(-1), uv)).clip(0, 1)
    weights /= weights.sum(-1, keepdims=True)
    if outside.any():
        _, nearest = cKDTree(xy).query(lattice[outside])
        ids[outside] = nearest[:, None]
        weights[outside] = [1, 0, 0]
    return ids, weights.astype("f4")


def prepare_comsol(path, stride, grid=GRID):
    with np.load(path, allow_pickle=False) as src:
        raw = {key: src[key] for key in src.files}
    xy, cells = raw["mesh_pos"].astype("f8"), raw["cells"]
    types = raw["node_type"].ravel()
    low = np.r_[xy.min(0), 0.]
    span = np.r_[np.ptp(xy, axis=0), .06]
    speed = float(raw["velocity"][0, types == 4, 0].max())
    datum = float(raw["pressure"][0, types == 5, 0].mean())
    evaluate, center, diameter = cylinder_geometry(xy, cells, low, span)
    points = np.flatnonzero(types == 0)
    query = (np.column_stack((xy[points], np.full(len(points), .03))) - low) / span
    values = np.zeros((len(raw["velocity"][::stride]), len(xy), 5), "f4")
    values[..., :2] = raw["velocity"][::stride] / speed
    values[..., 3] = (raw["pressure"][::stride, :, 0] - datum) / (.5 * speed ** 2)
    sample_ids, sample_w = mesh_field_sources(xy, cells, low, span, grid)
    e1, e2 = xy[cells[:, 1]] - xy[cells[:, 0]], xy[cells[:, 2]] - xy[cells[:, 0]]
    area = abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / 6
    weights = np.bincount(cells.ravel(), np.repeat(area, 3), minlength=len(xy))[points]
    delta = xy[points] - center
    near = np.linalg.norm(delta, axis=1) < .8 * diameter
    wake = (delta[:, 0] > .35 * diameter) & (delta[:, 0] < 3 * diameter) & (abs(delta[:, 1]) < diameter)
    probe = np.linalg.norm(delta - [2.5 * diameter, 0], axis=1).argmin()
    cond = condition(speed, span, False, [1, 2, 3, 3, 4, 4])
    static = geometry_data(evaluate, local_geometry(evaluate), query, grid)
    return dict(**static, source=values, qsource=points, sample_ids=sample_ids, sample_weights=sample_w,
                measure=weights.astype("f4"), near=near, wake=wake, probe=probe,
                condition=cond, channels=np.array([1, 1, 1, 1, 0], "f4"),
                dt=stride * .01 * speed / .1, seconds=stride * .01,
                speed=speed, null_pressure=datum, steady=False, origin=low, span=span)


def freestream_frame(direction):
    """Use declared, axis-aligned inlet data to map the case flow direction to +X."""
    direction = np.asarray(direction)
    axis = abs(direction).argmax()
    if abs(direction[axis]) < .999 or np.linalg.norm(np.delete(direction, axis)) > 1e-5:
        raise ValueError("The structured archive requires a cardinal freestream direction")
    streamwise = np.eye(3)[axis] * np.sign(direction[axis])
    upward = np.eye(3)[2 if axis != 2 else 1]
    return np.stack((streamwise, np.cross(upward, streamwise), upward))


def prepare_steady(path, count, seed, direction, grid=GRID):
    archive = json.loads((path / "result.json").read_text())
    view = archive["view"]
    shape = np.array(view["dims"])
    span = shape * view["spacing_m"]
    low = np.array(view["origin_m"])
    speed = float(view["velocity_scale_m_s"])
    frame = freestream_frame(direction)

    def align(positions):
        return .5 + (positions - .5) @ frame.T

    wet = np.fromfile(path / "wet-indices.u32", "<u4")
    q = align((np.stack(np.unravel_index(wet, shape[::-1])[::-1], axis=1) + .5) / shape)
    case_mask = np.zeros(shape.prod(), bool)
    case_mask[wet] = True
    solid = align((np.stack(np.unravel_index(np.flatnonzero(~case_mask), shape[::-1])[::-1], axis=1) + .5) / shape)
    mesh = path / "surface.stl"
    if mesh.is_file():
        import pyvista as pv

        shape_mesh = pv.read(mesh).extract_surface().triangulate()
        triangles = align((shape_mesh.points[shape_mesh.faces.reshape(-1, 4)[:, 1:]] - low) / span)
        # Display crops may leave part of their input mesh outside the field box.
        surface = TriangleSurface(triangles, bool(shape_mesh.clean(tolerance=0).is_manifold))
        if surface.enclosed is None and not len(solid):
            raise ValueError("The cropped body has neither a closed surface nor solid cell labels")
        solid_tree = cKDTree(solid) if len(solid) else None
        fluid_tree = cKDTree(q)

        def evaluate(pos):
            dist, nearest, norms = surface.nearest(pos)
            if surface.enclosed is None:
                inside = solid_tree.query(pos)[0] < fluid_tree.query(pos)[0]
            else:
                inside = np.asarray([surface.enclosed.IsInsideSurface(p) for p in pos], bool)
            orient = np.where(inside, -1., 1.)
            consistent = np.sum((pos - nearest) * norms, axis=1) * orient >= 0
            return dist * orient, nearest, norms * np.where(consistent, 1., -1.)[:, None]

        if ((triangles.min((0, 1)) >= 0) & (triangles.max((0, 1)) <= 1)).all():
            v = prepare_voxels(triangles, np.array([[0., 0, 0], [1, 1, 1]]), coarse_size=1 / 6,
                               closed_solid=surface.enclosed is not None)
            geometry = v["voxel_coarse"], v["voxel_parents"], v["voxel_fine"]
        else:
            geometry = local_geometry(evaluate)
        box = np.stack((triangles.min((0, 1)), triangles.max((0, 1))))
    else:
        if not len(solid):
            raise ValueError("Steady field without an STL needs at least one solid cell")
        half_cell = abs(frame) @ (.5 / shape)
        lo, hi = solid.min(0) - half_cell, solid.max(0) + half_cell
        box = np.stack((lo, hi))

        def evaluate(pos):
            delta = abs(pos - (lo + hi) / 2) - (hi - lo) / 2
            outside = (delta > 0).any(1)
            surface = pos.clip(lo, hi)
            face = delta.argmax(1)
            row = np.arange(len(pos))
            edge = np.where(pos[row, face] >= (lo + hi)[face] / 2, hi[face], lo[face])
            surface[row[~outside], face[~outside]] = edge[~outside]
            direction = pos - surface
            distance = np.linalg.norm(direction, axis=1) * np.where(outside, 1, -1)
            normal = direction / np.where(abs(distance) > 1e-8, distance, 1)[:, None]
            return distance, surface, normal

        geometry = local_geometry(evaluate)
    whole = np.fromfile(path / (archive["reference"] + ".f32"), "<f4").reshape(-1, 4)
    d = evaluate(q)[0]
    near = (d >= 0) & (d * min(span) < max(view["spacing_m"]) * 2)
    body = box[1] - box[0]
    wake = (q[:, 0] > box[1, 0]) & (q[:, 0] < box[1, 0] + 2 * body[0])
    wake &= ((q[:, 1:] > box[0, 1:] - .2 * body[1:]) & (q[:, 1:] < box[1, 1:] + .2 * body[1:])).all(1)
    chosen = (np.arange(len(q)) if count is None else
              np.random.default_rng(seed).choice(len(q), min(count, len(q)), replace=False))
    _, indices = cKDTree(q).query(axes(grid), k=4)
    delta = axes(grid)[:, None] - q[indices]
    weights = 1 / np.linalg.norm(delta, axis=2).clip(1e-6)
    weights /= weights.sum(1, keepdims=True)
    stock, inverse = np.unique(np.r_[chosen, indices.ravel()], return_inverse=True)
    values = np.pad(whole[stock], ((0, 0), (0, 1)))[None]
    values[..., :3] = values[..., :3] @ frame.T
    cond = condition(speed, abs(frame) @ span, True, [0, 0, 0, 0, 0, 0] if mesh.is_file() else [1, 2, 3, 3, 4, 4])
    return dict(**geometry_data(evaluate, geometry, q[chosen], grid), source=values,
                qsource=inverse[:len(chosen)], sample_ids=inverse[len(chosen):].reshape(-1, 4),
                sample_weights=weights.astype("f4"), measure=np.ones(len(chosen), "f4"),
                near=near[chosen], wake=wake[chosen], probe=-1, condition=cond,
                channels=np.array([1, 1, 1, 1, 0], "f4"), dt=0., seconds=0., speed=speed,
                null_pressure=0., steady=True, origin=low, span=span, archive_rows=chosen, frame=frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--comsol", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--aero-metadata", type=Path, required=True, help="AeroZoo validation metadata with declared upstream directions")
    parser.add_argument("--points", type=int, default=16384)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="c")
    args = parser.parse_args()
    grid = PROFILES[args.profile]["grid"]
    args.destination.mkdir(parents=True, exist_ok=True)
    manifest = []
    for split in ("train", "valid", "test"):
        for path in sorted((args.comsol / split).glob("*.npz")):
            item = prepare_comsol(path, 2, grid)
            np.savez_compressed(args.destination / f"{split}-comsol-{path.stem}.npz", **item)
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            manifest.append(dict(name=f"{split}-comsol-{path.stem}", reference="COMSOL", input=str(path), sha256=digest))
            print(split, "COMSOL", path.stem, len(item["xyz"]), flush=True)
    aero = json.loads(args.aero_metadata.read_text())["cases"]
    directions = {str(int(item["case"].split("-")[1])).zfill(4): item["declared_inlet_direction"] for item in aero}
    for split, name in (("train", "aerozoo-lattice22-0509"), ("train", "aerozoo-lattice22-1382"),
                        ("valid", "aerozoo-lattice22-2201"), ("test", "block-flow360-trained")):
        path = args.archives / name
        direction = directions[name.rsplit("-", 1)[1]] if name.startswith("aerozoo") else [1, 0, 0]
        item = prepare_steady(path, args.points, 42, direction, grid)
        np.savez_compressed(args.destination / f"{split}-{name}.npz", **item)
        manifest.append(dict(name=f"{split}-{name}", reference="OpenFOAM" if name.startswith("aerozoo") else "Flow360",
                             input=str(path), declared_inlet_direction=direction))
        print(split, name, len(item["xyz"]), flush=True)
    (args.destination / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

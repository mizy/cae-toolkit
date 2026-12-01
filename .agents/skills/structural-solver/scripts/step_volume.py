"""Import one STEP solid and retain its CAD faces in the tetrahedral mesh."""
from contextlib import contextmanager
from pathlib import Path

import gmsh
import numpy as np

from mesh_tet import TetMesh, TET4_TYPE, TET10_TYPE, TET10_NODE_PERMUTATION


@contextmanager
def _open_step(path: Path):
    if path.suffix.lower() not in {".step", ".stp"} or not path.is_file():
        raise ValueError(f"expected an existing .step or .stp file: {path}")
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "M")
        gmsh.model.add("structural_step")
        try:
            gmsh.model.occ.importShapes(str(path), highestDimOnly=False)
        except Exception as error:
            raise ValueError(f"could not import STEP {path}: {error}") from error
        gmsh.model.occ.synchronize()
        solids = gmsh.model.getEntities(3)
        if len(solids) != 1:
            raise ValueError(f"STEP must contain one solid, found {len(solids)}")
        volume = gmsh.model.occ.getMass(*solids[0])
        if not np.isfinite(volume) or volume <= 0:
            raise ValueError("STEP solid must have positive volume")
        boundary = sorted(set(gmsh.model.getBoundary(solids, oriented=False)))
        if not boundary or set(boundary) != set(gmsh.model.getEntities(2)):
            raise ValueError("STEP must contain only the boundary faces of the single solid")
        yield solids[0][1], volume, [tag for _, tag in boundary]
    finally:
        gmsh.finalize()


def _face_catalog(tags, units):
    scale = {"m": 1, "mm": 1000}[units]
    return [{
        "id": f"cad-{tag}",
        "type": gmsh.model.getType(2, tag),
        "area": gmsh.model.occ.getMass(2, tag) * scale**2,
        "center": (np.asarray(gmsh.model.occ.getCenterOfMass(2, tag)) * scale).tolist(),
        "bounds_min_max": (np.asarray(gmsh.model.getBoundingBox(2, tag)) * scale).tolist(),
    } for tag in tags]


def inspect_step(path: Path, units: str) -> dict:
    """@entry List the identifiers accepted by the structural boundary selectors."""
    with _open_step(path) as (_, volume, tags):
        return {"units": units, "solid_volume_m3": volume, "faces": _face_catalog(tags, units)}


def _bearing_bore(solid, tag, boundary_points):
    """Read an OCC cylinder and accept a full bore of constant depth."""
    low, high = gmsh.model.getParametrizationBounds(2, tag)
    samples = np.array([(u, v) for u in (0.18, 0.42, 0.75) for v in (0.22, 0.51, 0.73)])
    params = (low + samples * (high - low)).ravel()
    points = np.asarray(gmsh.model.getValue(2, tag, params)).reshape(-1, 3)
    normals = np.asarray(gmsh.model.getNormal(tag, params)).reshape(-1, 3)
    _, singular, vectors = np.linalg.svd(normals, full_matrices=False)
    if singular[1] < 1e-6 or singular[2] > 1e-8:
        raise ValueError("could not determine an axis from the STEP cylinder normals")
    axis = vectors[-1]
    point_mean = points.mean(axis=0)
    relative = points - point_mean
    radial_plane = relative - np.outer(relative @ axis, axis)
    normal_delta = normals - normals.mean(axis=0)
    signed_radius = np.sum(normal_delta * radial_plane) / np.sum(normal_delta**2)
    radius = abs(signed_radius)
    center = point_mean - signed_radius * normals.mean(axis=0)
    heights = (boundary_points - center) @ axis
    depth = float(np.ptp(heights))
    center += axis * (float(heights.min()) + float(heights.max())) / 2
    area = gmsh.model.occ.getMass(2, tag)
    if radius <= 0 or depth <= 0 or not np.isclose(area, 2 * np.pi * radius * depth, rtol=1e-5, atol=0):
        raise ValueError("bearing requires a full circular STEP cylinder of constant depth")
    offset = points - center
    radial = (offset - np.outer(offset @ axis, axis)) / radius
    epsilon = min(radius, depth) * 0.001
    if (gmsh.model.isInside(3, solid, (points + epsilon * radial).ravel()) != len(points)
            or gmsh.model.isInside(3, solid, (points - epsilon * radial).ravel()) != 0):
        raise ValueError("bearing requires an interior STEP bore with material outside the cylinder")
    return {"axis": axis.tolist(), "center_m": center.tolist(), "radius_m": float(radius), "depth_m": depth}


def mesh_step(path: Path, units: str, mesh_size: float, order: int, *, bearing_faces=()):
    """@entry Mesh the original CAD volume and return its boundary triangle map."""
    if not np.isfinite(mesh_size) or mesh_size <= 0:
        raise ValueError("STEP mesh size must be finite and positive")
    with _open_step(path) as (solid, volume, tags):
        catalog = _face_catalog(tags, units)
        cylinders = {info["id"] for info in catalog if info["type"] == "Cylinder"}
        if unsupported := set(bearing_faces) - cylinders:
            raise ValueError(f"bearing requires a cylindrical STEP face: {', '.join(sorted(unsupported))}")
        gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size / {"m": 1, "mm": 1000}[units])
        try:
            gmsh.model.mesh.generate(3)
            gmsh.model.mesh.setOrder(order)
        except Exception as error:
            raise ValueError(f"could not generate the STEP volume mesh: {error}") from error
        tet_type = TET10_TYPE if order == 2 else TET4_TYPE
        types, element_tags, connectivity = gmsh.model.mesh.getElements(3, solid)
        if list(types) != [tet_type] or not len(element_tags[0]):
            raise ValueError("STEP solid did not produce the requested tetrahedral elements")
        quality = gmsh.model.mesh.getElementQualities(element_tags[0], "minSJ")
        if not np.isfinite(quality).all() or quality.min() <= 0:
            raise ValueError("STEP mesh contains non-positive scaled Jacobians; refine the mesh")

        node_tags, points, _ = gmsh.model.mesh.getNodes()
        used_tags, indices = np.unique(connectivity[0], return_inverse=True)
        sorted_nodes = np.argsort(node_tags)
        nodes = points.reshape(-1, 3)[sorted_nodes[np.searchsorted(node_tags[sorted_nodes], used_tags)]]
        if order == 2:
            elements = indices.reshape(-1, 10)[:, TET10_NODE_PERMUTATION]
        else:
            elements = np.zeros((len(element_tags[0]), 10), dtype=np.int64)
            elements[:, :4] = indices.reshape(-1, 4)
        mesh = TetMesh(nodes, elements, order, units, geometry=str(path))

        cad_faces = {}
        bores = {}
        triangle_type, width = (9, 6) if order == 2 else (2, 3)
        for tag, info in zip(tags, catalog):
            types, _, triangles = gmsh.model.mesh.getElements(2, tag)
            if list(types) != [triangle_type] or not triangles[0].size:
                raise ValueError(f"{info['id']} did not produce boundary triangles")
            tags_on_face = triangles[0].reshape(-1, width)
            face_nodes = np.searchsorted(used_tags, tags_on_face)
            if np.any(face_nodes >= len(used_tags)) or not np.array_equal(used_tags[face_nodes], tags_on_face):
                raise ValueError(f"{info['id']} contains nodes outside the tetrahedral mesh")
            cad_faces[info["id"]] = face_nodes
            info["mesh_triangles"] = len(face_nodes)
            info["mesh_nodes"] = len(np.unique(face_nodes))
            if info["id"] in bearing_faces:
                try:
                    bores[info["id"]] = _bearing_bore(solid, tag, nodes[np.unique(face_nodes)])
                except ValueError as error:
                    raise ValueError(f"{info['id']}: {error}") from error
        return mesh, cad_faces, {
            "solid_volume_m3": volume, "min_scaled_jacobian": float(quality.min()), "faces": catalog,
            **({"bearing_bores": bores} if bores else {}),
        }

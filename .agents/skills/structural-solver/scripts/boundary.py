#!/usr/bin/env python3
"""Boundary conditions for CAD faces and coordinate-extreme regions."""
from __future__ import annotations

import numpy as np

from loads import add_cad_bearing_force, add_surface_force

FACE_AXIS = {"x": 0, "y": 1, "z": 2}


def _finite_number(value):
    try:
        return type(value) in (int, float) and np.isfinite(float(value))
    except OverflowError:
        return False


def face_nodes(nodes: np.ndarray, face: str, cad_faces=None) -> np.ndarray:
    """Resolve a STEP face ID or an axis-aligned selector for other meshes."""
    if cad_faces is not None:
        if face not in cad_faces:
            raise ValueError(f"unknown STEP face {face!r}; use inspect-step to list cad-<id> selectors")
        return np.unique(cad_faces[face])
    if len(face) < 2 or face[0] not in FACE_AXIS or face[1:] not in ("_min", "_max"):
        raise ValueError(f"bad face spec {face!r}, use x_min|x_max|y_min|y_max|z_min|z_max")
    axis = FACE_AXIS[face[0]]
    coords = nodes[:, axis]
    tol = 1e-7 * float(np.ptp(coords)) + 1e-14
    if face.endswith("_min"):
        mask = coords <= coords.min() + tol
    else:
        mask = coords >= coords.max() - tol
    return np.flatnonzero(mask)


def parse_load(spec: str) -> tuple[str, np.ndarray]:
    """Parse 'FACE: fx=..,fy=..,fz=..' e.g. 'x_max: fz=-100' (total force)."""
    face, _, body = spec.partition(":")
    face = face.strip()
    if not face or not body:
        raise ValueError(f"bad load spec {spec!r}, use 'FACE: fx=0,fy=0,fz=-100'")
    force = np.zeros(3)
    for tok in body.split(","):
        tok = tok.strip()
        key, _, val = tok.partition("=")
        if key not in ("fx", "fy", "fz"):
            raise ValueError(f"unknown load component {key!r} in {spec!r}")
        force[{"fx": 0, "fy": 1, "fz": 2}[key]] = float(val)
    if not np.isfinite(force).all() or not np.any(force):
        raise ValueError(f"force must be finite and nonzero in load spec {spec!r}")
    return face, force


def prescribed_displacement_cases(nodes, specs, fixed_nodes, *, cad_faces, length_factor):
    """Resolve a common face/component layout and case-specific values in meters."""
    layouts = []
    for spec in specs:
        if not isinstance(spec, dict):
            raise ValueError("displacements requires an object mapping faces to XYZ components")
        for face, components in spec.items():
            if (not isinstance(face, str) or not isinstance(components, dict) or not components
                    or components.keys() - FACE_AXIS.keys()):
                raise ValueError("each displacement face requires at least one of x, y or z")
            if not all(map(_finite_number, components.values())):
                raise ValueError("prescribed displacements must be finite numbers")
        layouts.append({face: set(components) for face, components in spec.items()})
    layout = layouts[0]
    if any(candidate != layout for candidate in layouts[1:]):
        raise ValueError("load cases must prescribe the same displacement faces and components")
    if not layout:
        return None, {}

    values = np.zeros((len(specs), 3 * len(nodes)))
    claimed = np.zeros((len(nodes), 3), dtype=bool)
    claimed[fixed_nodes] = True
    driven = {}
    for face, axes in layout.items():
        indices = face_nodes(nodes, face, cad_faces)
        driven[face] = {}
        for axis in sorted(axes):
            component = FACE_AXIS[axis]
            if np.any(claimed[indices, component]):
                raise ValueError(f"displacement on {face} {axis} overlaps another constraint")
            claimed[indices, component] = True
            dofs = 3 * indices + component
            driven[face][axis] = dofs
            values[:, dofs] = np.asarray([spec[face][axis] for spec in specs])[:, None] / length_factor
    return values, driven


def resolve_series_compliance(spec, driven, length_factor):
    """Validate the shared compliant drives and convert lengths per newton to SI."""
    if not isinstance(spec, dict):
        raise ValueError("series_compliance requires an object mapping driven faces to XYZ components")
    result = {}
    for face, components in spec.items():
        if (face not in driven or not isinstance(components, dict) or not components
                or components.keys() - driven[face].keys()):
            raise ValueError("series_compliance must name face components prescribed in each load case")
        if any(not _finite_number(value) or value < 0 for value in components.values()):
            raise ValueError("series_compliance values must be finite non-negative lengths per newton")
        for axis, value in sorted(components.items()):
            converted = float(value) / length_factor
            if converted > 0:
                result.setdefault(face, {})[axis] = converted
    return result


def build_load_vector(nodes: np.ndarray, ndof: int, loads: list[str], *,
                      cad_faces=None, bearing_loads=(), cad_bores=None) -> tuple[np.ndarray, list[dict]]:
    """Integrate CAD face forces and preserve the legacy equal-nodal force convention."""
    if bearing_loads and (cad_faces is None or cad_bores is None):
        raise ValueError("bearing loads require verified STEP bore geometry")
    b = np.zeros(ndof)
    records = []
    for spec in loads:
        face, force = parse_load(spec)
        idx = face_nodes(nodes, face, cad_faces)
        record = {"face": face, "force_total": force.tolist(), "nodes": len(idx)}
        if cad_faces is not None:
            record["area_m2"] = add_surface_force(b, nodes, cad_faces[face], force)
        else:
            b.reshape(-1, 3)[idx] += force / len(idx)
        records.append(record)
    for face, force in bearing_loads:
        idx = face_nodes(nodes, face, cad_faces)
        if face not in cad_bores:
            raise ValueError(f"{face} has no verified STEP bore geometry")
        details = add_cad_bearing_force(b, nodes, cad_faces[face], force, cad_bores[face])
        records.append({"face": face, "force_total": force.tolist(), "nodes": len(idx), **details})
    return b, records

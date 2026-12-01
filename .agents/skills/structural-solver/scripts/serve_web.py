#!/usr/bin/env python3
"""Local model/condition preparation service; equation solving stays on the device."""
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
import argparse
import base64
import json
from dataclasses import dataclass
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from boundary import parse_load
from export_web_case import assemble_case, assemble_load_cases, resolve_material
from mesh_tet import TetMesh, build_tet_mesh, load_volume_mesh
from stress_probe import parse_stress_probe

WEB = Path(__file__).resolve().parents[1] / "web"


@dataclass(frozen=True)
class PreparedMesh:
    geometry: str
    units: str
    size: float | None
    mesh: TetMesh | None
    cad_faces: dict | None = None
    step: dict | None = None


def _bearing_specs(settings):
    specs = settings.get("bearing", [])
    if not isinstance(specs, list) or not all(isinstance(spec, str) for spec in specs):
        raise ValueError("bearing requires a list of CAD face force strings")
    return specs


def _prepare_mesh(model, *, step_path=None, mesh_path=None, bearing_faces=()):
    geometry, units = model["geometry"], model["units"]
    mesh = None
    if units not in ("m", "mm"):
        raise ValueError("模型单位必须为 m 或 mm")
    if geometry == "step" and step_path is not None:
        size = model.get("mesh_size")
        if type(size) not in (int, float) or not np.isfinite(size) or size <= 0:
            raise ValueError("STEP requires a positive mesh size in the selected units")
        from step_volume import mesh_step

        mesh, cad_faces, step = mesh_step(step_path, units, size, 2, bearing_faces=bearing_faces)
        return PreparedMesh(geometry, units, size, mesh, cad_faces, step)
    if bearing_faces:
        raise ValueError("bearing face loads require a local STEP model")
    if geometry == "msh" and mesh_path is not None:
        return PreparedMesh(geometry, units, None, load_volume_mesh(mesh_path, units))
    if geometry == "stl":
        import trimesh
        from stl_volume import mesh_stl

        content = base64.b64decode(model["stl_base64"], validate=True)
        with tempfile.TemporaryDirectory(prefix="structural-upload-") as folder:
            source = Path(folder) / "input.stl"
            source.write_bytes(content)
            surface = trimesh.load_mesh(source, force='mesh', process=True)
            dims = np.ptp(surface.vertices,axis=0)
            if np.any(dims <= 0) or not np.isfinite(dims).all():
                raise ValueError("STL has invalid dimensions")
            mesh_size = float(dims.min()/2)
            mesh = mesh_stl(source, units, mesh_size)
    elif geometry.startswith("box:"):
        dims = np.asarray([float(v) for v in geometry[4:].split(",")])
        if dims.shape != (3,) or not np.isfinite(dims).all() or np.any(dims <= 0):
            raise ValueError("长宽高必须为三个正数")
        mesh_size = float(dims.min() / 2)
        if np.prod(dims / mesh_size) > 20000:
            raise ValueError("模型长宽厚比例超出当前自动实体网格范围；请分区或使用经过验证的体网格")
    elif geometry == "hinge" and units == "mm":
        mesh_size = 3.0
    else:
        raise ValueError("当前支持 box:L,W,H 或 mm 单位下的简化 hinge 实体")
    return PreparedMesh(geometry, units, mesh_size, mesh)


def prepare_case(model: dict, conditions: dict, *, cpu_only=False, step_path=None, mesh_path=None) -> dict:
    """@entry Prepare the model and its equations for local browser or CLI analysis."""
    if conditions.get("stress_probes"):
        raise ValueError("stress_probes uses load_cases in the standalone CLI")
    if "displacement_path" in conditions:
        raise ValueError("displacement_path uses the standalone CLI")
    if "displacements" in conditions or "series_compliance" in conditions:
        raise ValueError("displacement control and series_compliance require load_cases in the standalone CLI")
    material = resolve_material(conditions["material"])
    bearing = _bearing_specs(conditions)
    prepared = _prepare_mesh(model, step_path=step_path, mesh_path=mesh_path,
                             bearing_faces={parse_load(spec)[0] for spec in bearing})
    order = prepared.mesh.order if prepared.mesh is not None else 2
    case = assemble_case(prepared.geometry, prepared.units, prepared.size, order, material,
                         conditions["fixes"], conditions.get("loads", []), mesh=prepared.mesh,
                         gravity=conditions.get("gravity"), density=conditions.get("density"),
                         cylinder=conditions.get("cylinder"), native_reference=True, cpu_only=cpu_only,
                         cad_faces=prepared.cad_faces, cad_bores=(prepared.step or {}).get("bearing_bores"),
                         bearing=bearing)
    case["model"] = {k:v for k,v in model.items() if k != "stl_base64"}
    case["conditions"] = conditions
    if "cpu_result" not in case:
        case["reuseReference"] = True
    case["metadata"]["representation"] = "solid T10" if order == 2 else "solid T4"
    if prepared.step is not None:
        case["metadata"]["step"] = prepared.step
        case["metadata"]["mesh_selection"] = "specified STEP target size"
    elif prepared.geometry == "msh":
        case["metadata"]["mesh_selection"] = "imported volume mesh"
    else:
        case["metadata"]["mesh_selection"] = "automatic, initial mesh; no mesh-convergence claim"
    return case


def prepare_load_cases(model: dict, conditions: dict, *, step_path=None, mesh_path=None) -> dict:
    """@entry Prepare one model and solve its named load cases together."""
    if "displacement_path" in conditions:
        raise ValueError("displacement_path and load_cases are separate solver inputs")
    cases = conditions["load_cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("load_cases requires a nonempty list of named load cases")
    if "displacements" in conditions:
        raise ValueError("put displacements in each load case")
    compliance = conditions.get("series_compliance", {})
    if not isinstance(compliance, dict):
        raise ValueError("series_compliance requires an object mapping faces to XYZ components")
    probes = conditions.get("stress_probes", [])
    if not isinstance(probes, list) or not all(isinstance(spec, str) for spec in probes):
        raise ValueError("stress_probes requires a list of box specifications")
    probe_bounds = [parse_stress_probe(spec) for spec in probes]
    names = set()
    bearing = _bearing_specs(conditions)
    bearing_faces = {parse_load(spec)[0] for spec in bearing}
    for case in cases:
        if (not isinstance(case, dict) or case.keys() - {"name", "loads", "bearing", "displacements"}
                or not isinstance(case.get("name"), str) or not case["name"].strip()
                or not isinstance(case.get("loads", []), list)
                or not all(isinstance(load, str) for load in case.get("loads", []))):
            raise ValueError("each load case requires a name and may specify loads, bearing forces or displacements")
        if case["name"] in names:
            raise ValueError(f"duplicate load case name {case['name']!r}")
        names.add(case["name"])
        bearing_faces.update(parse_load(spec)[0] for spec in _bearing_specs(case))

    material = resolve_material(conditions["material"])
    prepared = _prepare_mesh(model, step_path=step_path, mesh_path=mesh_path, bearing_faces=bearing_faces)
    order = prepared.mesh.order if prepared.mesh is not None else 2
    result = assemble_load_cases(prepared.geometry, prepared.units, prepared.size, order, material, conditions["fixes"],
                                 conditions.get("loads", []), cases, mesh=prepared.mesh,
                                 gravity=conditions.get("gravity"), density=conditions.get("density"),
                                 cylinder=conditions.get("cylinder"), cad_faces=prepared.cad_faces,
                                 cad_bores=(prepared.step or {}).get("bearing_bores"), bearing=bearing,
                                 probe_bounds=probe_bounds, series_compliance=compliance)
    result["model"] = {key: value for key, value in model.items() if key != "stl_base64"}
    result["conditions"] = conditions
    result["metadata"]["representation"] = "solid T10" if order == 2 else "solid T4"
    if prepared.step is not None:
        result["metadata"]["step"] = prepared.step
        result["metadata"]["mesh_selection"] = "specified STEP target size"
    return result


def prepare_displacement_path(model, conditions, *, step_path=None, mesh_path=None, accelerate_library=None):
    """@entry Use the shared model preparation for the standalone nonlinear path."""
    if "load_cases" in conditions or "displacements" in conditions:
        raise ValueError("displacement_path defines its own displacement drives and cannot be combined with load_cases")
    unsupported = [key for key in ("loads", "bearing", "gravity", "cylinder", "stress_probes", "series_compliance")
                   if conditions.get(key)]
    if unsupported:
        raise ValueError(f"displacement_path cannot be combined with {', '.join(unsupported)}")
    from displacement_path import solve_face_displacement_path

    material = resolve_material(conditions["material"])
    start = perf_counter()
    prepared = _prepare_mesh(model, step_path=step_path, mesh_path=mesh_path)
    mesh = prepared.mesh if prepared.mesh is not None else build_tet_mesh(
        prepared.geometry, prepared.size, 2, prepared.units,
    )
    mesh_seconds = perf_counter() - start
    result = solve_face_displacement_path(mesh, material, conditions["fixes"], conditions["displacement_path"],
                                          cad_faces=prepared.cad_faces, accelerate_library=accelerate_library)
    result["model"] = {key: value for key, value in model.items() if key != "stl_base64"}
    result["conditions"] = conditions
    properties = material.report()
    result["metadata"].update(mesh_seconds=mesh_seconds, mesh_size=prepared.size, material=properties.pop("name"),
                              material_properties=properties)
    if prepared.step is not None:
        result["metadata"]["step"] = prepared.step
    return result


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/prepare":
            self.send_error(404)
            return
        # Only the same local page may invoke expensive meshing; no remote files or commands.
        origin = self.headers.get("Origin")
        if origin and origin != f"http://{self.headers.get('Host')}":
            self.send_error(403)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16*1024*1024:
                raise ValueError("模型和条件请求过大或为空")
            request = json.loads(self.rfile.read(length))
            response = prepare_case(request["model"], request["conditions"])
            body = json.dumps(response, allow_nan=False).encode()
            self.send_response(200)
        except (ValueError, KeyError, TypeError, RuntimeError) as error:
            body = json.dumps({"error": str(error)}).encode()
            self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18768)
    args = parser.parse_args()
    HTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(WEB))).serve_forever()

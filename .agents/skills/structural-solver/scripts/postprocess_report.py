"""Create an offline, interactive HTML report from solved VTP or VTU fields."""
from __future__ import annotations

from html import escape
import json
import re
from pathlib import Path

import numpy as np
import pyvista as pv

from postprocess import to_vtk_grid
from report import _encode_float32, _encode_uint32


_LENGTH_IN_METERS = {"m": 1., "mm": .001}
_STRESS_COMPONENTS = ("XX", "YY", "ZZ", "XY", "YZ", "ZX")
_NONLINEAR_FIELDS = (
    ("cauchy_vm", "平均 Cauchy 应力 · von Mises", "stress", False),
    *((f"cauchy_{axis}", f"平均 Cauchy 应力 · {axis}", "stress", True) for axis in _STRESS_COMPONENTS),
    ("cauchy_principal_max", "平均 Cauchy 应力 · 最大主应力", "stress", True),
    ("cauchy_principal_min", "平均 Cauchy 应力 · 最小主应力", "stress", True),
    ("green_principal_max", "平均 Green–Lagrange 应变 · 最大主应变", "%", True),
    ("green_principal_min", "平均 Green–Lagrange 应变 · 最小主应变", "%", True),
)


def _surface_fields(surface, units):
    point_data = surface.point_data
    movement = "displacement" if "displacement" in point_data else f"u_{units}"
    has_deformation = movement in point_data
    u = np.asarray(point_data[movement], dtype=float) if has_deformation else np.zeros((surface.n_points, 3))
    if u.shape != (surface.n_points, 3) or not np.isfinite(u).all():
        raise ValueError("displacement must contain three finite components per point")

    stress_unit = "MPa" if units == "mm" else "Pa"
    values = [("位移幅值 |u|", units, np.linalg.norm(u, axis=1), "point", False)] if has_deformation else []
    for name, label in (("vertical_mm", "竖向位移"), ("axial_mm", "轴向位移")):
        if units == "mm" and name in point_data:
            values.append((label, units, point_data[name], "point", True))
    if has_deformation:
        for i, axis in enumerate("XYZ"):
            values.append((f"{axis} 向位移", units, u[:, i], "point", True))
    for name, label in (("roller_reaction_N", "节点支撑反力"), ("filament_load_N", "节点施加载荷")):
        if name in point_data:
            force = np.asarray(point_data[name])
            if force.ndim == 2:
                force = np.linalg.norm(force, axis=1)
            values.append((label, "N", force, "point", False))
    for names, label, signed in (
        (("von_mises_stress", f"von_mises_{stress_unit}"), "von Mises 等效应力", False),
        (("von_mises_top",), "壳上表面等效应力", False),
        (("von_mises_bottom",), "壳下表面等效应力", False),
        ((f"sigma_zz_{stress_unit}",), "Z 向正应力", True),
    ):
        for name in names:
            if name in point_data:
                values.append((label, stress_unit, point_data[name], "point", signed))
                break
            if name in surface.cell_data:
                values.append((label, stress_unit, surface.cell_data[name], "cell", signed))
                break
    if "stress_tensor" in point_data:
        tensor = np.asarray(point_data["stress_tensor"], dtype=float)
        if tensor.shape != (surface.n_points, 6) or not np.isfinite(tensor).all():
            raise ValueError("stress_tensor must have six finite Voigt components per point")
        for i, label in enumerate(("XX", "YY", "ZZ", "XY", "YZ", "ZX")):
            values.append((f"{label} 应力", stress_unit, tensor[:, i], "point", True))
        symmetric = tensor[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2]]]
        principal = np.linalg.eigvalsh(symmetric)
        for i, label in ((2, "最大"), (1, "中间"), (0, "最小")):
            values.append((f"{label}主应力", stress_unit, principal[:, i], "point", True))
    for name, label, unit, signed in _NONLINEAR_FIELDS:
        if name in surface.cell_data:
            values.append((label, stress_unit if unit == "stress" else unit, surface.cell_data[name], "cell", signed))
    # Keep native arrays discoverable without duplicating solver aliases and VTK IDs.
    known = {movement, "displacement_magnitude", "vertical_mm", "axial_mm",
             "stress_tensor", "roller_reaction_N", "filament_load_N",
             "von_mises_stress", "von_mises_top", "von_mises_bottom",
             f"von_mises_{stress_unit}", f"sigma_zz_{stress_unit}", *(name for name, *_ in _NONLINEAR_FIELDS)}
    for association, arrays, label in (("point", point_data, "点"), ("cell", surface.cell_data, "单元")):
        for name in arrays.keys():
            if name in known or name.startswith("vtk"):
                continue
            data = np.asarray(arrays[name])
            if data.dtype.kind not in "biuf" or not np.isfinite(data).all():
                continue
            if data.ndim == 2 and data.shape[1] == 3:
                for i, axis in enumerate("XYZ"):
                    values.append((f"{name} · {axis} ({label})", "", data[:, i], association, True))
                data, name = np.linalg.norm(data, axis=1), f"{name} · 幅值"
            if data.ndim == 1:
                values.append((f"{name} ({label})", "", data, association, bool((data < 0).any())))
    if not values:
        values.append(("几何", "", np.zeros(surface.n_points), "point", False))
    fields = []
    for label, unit, data, association, signed in values:
        data = np.asarray(data)
        expected = surface.n_cells if association == "cell" else surface.n_points
        if data.shape != (expected,) or not np.isfinite(data).all():
            raise ValueError(f"{label} must contain one finite value per {association}")
        fields.append({
            "label": label, "unit": unit, "association": association,
            "min": float(data.min()), "max": float(data.max()),
            "p99": float(np.quantile(data, .99)), "signed": signed,
            "values": _encode_float32(data),
        })
    return u, fields, has_deformation


def _surface_payload(surface, units, coordinate_scale):
    surface = surface.triangulate(pass_verts=False, pass_lines=False)
    if not surface.n_faces:
        raise ValueError("the result has no surface faces")
    points = np.asarray(surface.points, dtype=float) * coordinate_scale
    if not np.isfinite(points).all() or not np.ptp(points, axis=0).any():
        raise ValueError("surface geometry must have finite coordinates and a nonzero span")
    u, fields, has_deformation = _surface_fields(surface, units)
    return {
        "points": _encode_float32(points), "polys": _encode_uint32(surface.faces),
        "displacement": _encode_float32(u), "fields": fields, "hasDeformation": has_deformation,
        "pointsCount": surface.n_points, "faceCount": surface.n_faces, "unit": units,
    }


def _field_payload(grid, units, coordinate_scale, volume_sections):
    surface = grid if isinstance(grid, pv.PolyData) else grid.extract_surface(algorithm="dataset_surface")
    report = _surface_payload(surface, units, coordinate_scale)
    report["sections"] = {}
    if volume_sections:
        if not isinstance(grid, pv.UnstructuredGrid) or not np.isin(grid.celltypes, [10, 24]).all():
            raise ValueError("volume sections require a VTU tetrahedral result (T4 or T10)")
        bounds = np.asarray(grid.bounds).reshape(3, 2)
        for i, axis in enumerate("xyz"):
            normal = np.eye(3)[i]
            origin = bounds.mean(axis=1)
            sections = []
            for fraction in (.1, .25, .5, .75, .9):
                origin[i] = (1-fraction)*bounds[i,0] + fraction*bounds[i,1]
                cut = grid.slice(normal=normal, origin=origin)
                if cut.n_cells:
                    sections.append({"position": float(origin[i]*coordinate_scale),
                                     **_surface_payload(cut, units, coordinate_scale)})
            report["sections"][axis] = sections
    return report


def _write_report(output, report, *, title, source, note, details, paragraphs):
    if output.suffix.lower() != ".html":
        raise ValueError("report output must end in .html")
    folder = Path(__file__).resolve().parent
    vtk = folder.parents[1] / "mesh-watertight-repair/assets/vtk-32.12.0"
    asset = (vtk / "vtk.js").read_text(encoding="utf-8").replace("</script", r"<\/script")
    license_text = (vtk / "vtk.js.LICENSE.txt").read_text(encoding="utf-8")
    template = (folder / "postprocess_report.html").read_text(encoding="utf-8")
    replacements = {
        "TITLE": escape(title), "SOURCE": escape(source),
        "NOTE": f'<p class="note">{escape(note)}</p>' if note else "",
        "SUMMARY": details, "CONCLUSIONS": paragraphs,
        "DATA": json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c"),
        "VTK": asset, "LICENSE": escape(license_text),
        "VIEWER": (folder / "postprocess_viewer.js").read_text(encoding="utf-8"),
        "PATH_SCRIPT": ((folder / "postprocess_load_path.js").read_text(encoding="utf-8")
                        if "loadPath" in report else ""),
    }
    # Split once so substituted text can contain placeholders verbatim.
    html = re.sub(r"@@([A-Z_]+)@@", lambda match: replacements[match[1]], template)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")


def write_postprocess_html(mesh: Path, output: Path, *, units: str, mesh_units: str,
                           title: str, summary: Path | None = None, note: str = "",
                           volume_sections: bool = False, conclusions: list[str] | None = None) -> None:
    """@entry Package solved fields as an offline HTML report without a new solve."""
    if mesh.suffix.lower() not in {".vtp", ".vtu"}:
        raise ValueError("solved fields must be a VTP or VTU file")
    grid = pv.read(mesh)
    coordinate_scale = _LENGTH_IN_METERS[mesh_units] / _LENGTH_IN_METERS[units]
    # Undo an explicitly stored display deformation before slicing.
    if "geometry_displacement_scale" in grid.field_data:
        stored_scale = float(grid.field_data["geometry_displacement_scale"][0])
        vectors = np.asarray(grid.point_data["displacement"])
        if not np.isfinite(stored_scale) or vectors.shape != (grid.n_points, 3):
            raise ValueError("invalid deformation metadata")
        grid.points = grid.points - stored_scale * vectors / coordinate_scale
    report = _field_payload(grid, units, coordinate_scale, volume_sections)
    metadata = json.loads(summary.read_text(encoding="utf-8")) if summary else {}
    if not isinstance(metadata, dict):
        raise ValueError("summary JSON must contain an object")
    rows = []
    for key, label, unit in (
        ("coil_load_sag_mm", "筒面平均下沉", "mm"),
        ("balance_relative", "相对反力残差", ""),
        ("energy_relative", "相对能量误差", ""),
        ("self_mass_kg", "料盘自重输入", "kg"),
        ("tets", "体单元数", ""),
    ):
        value = metadata.get(key)
        if isinstance(value, (float, int)) and np.isfinite(value):
            rows.append(f"<tr><th>{label}</th><td>{value:.5g} {unit}</td></tr>")
    summary_fields = (metadata.get("results") or {}).get("field_summary") or {}
    units_in_report = metadata.get("units") or {}
    for key, label, kind in (
        ("max_displacement", "模型最大位移", "length"),
        ("max_von_mises", "模型最大等效应力", "stress"),
        ("strain_energy", "应变能", "energy"),
    ):
        value = summary_fields.get(key)
        if isinstance(value, (float, int)) and np.isfinite(value):
            unit = escape(str(units_in_report.get(kind, "")))
            rows.append(f"<tr><th>{label}</th><td>{value:.5g} {unit}</td></tr>")
    details = f'<table class="summary">{"".join(rows)}</table>' if rows else ""
    if conclusions:
        paragraphs = "".join(f"<li>{escape(line)}</li>" for line in conclusions)
    else:
        displacement_peak = report["fields"][0]["max"]
        stress = next((f for f in report["fields"] if f["label"] == "von Mises 等效应力"), None)
        paragraphs = ""
        if report["hasDeformation"]:
            paragraphs = f"<li>所载表面的最大位移幅值为 {displacement_peak:.5g} {units}。</li>"
        if stress is not None:
            paragraphs += f'<li>所载表面的最大等效应力为 {stress["max"]:.5g} {stress["unit"]}。</li>'
        paragraphs += "<li>工程判断需结合工况、材料和验证记录。</li>"

    _write_report(output, report, title=title, source=mesh.name, note=note, details=details, paragraphs=paragraphs)


def _number(value, description):
    if type(value) not in (float, int) or not np.isfinite(float(value)):
        raise ValueError(f"{description} must be a finite number")
    return float(value)


def _path_history(data, units, curve):
    steps = data["steps"]
    if not isinstance(steps, list) or not steps or type(data["converged"]) is not bool:
        raise ValueError("invalid displacement path status or step history")
    drives = {}
    history = []
    for step in steps:
        scale = _number(step["scale"], "step scale")
        if scale < 0 or (history and scale <= history[-1]["scale"]):
            raise ValueError("step scales must increase from zero")
        if type(step["requested"]) is not bool:
            raise ValueError("each step must identify requested increments")
        history.append({"scale": scale, "requested": step["requested"],
                        "residual": _number(step["relativeResidual"], "equilibrium residual"),
                        "energy": _number(step["strain_energy_j"], "strain energy")})
        seen = set()
        for actuator in step["displacement_reactions"]:
            face, displacement, reaction = actuator["face"], actuator["displacement_m"], actuator["reaction_n"]
            if (not isinstance(face, str) or not face or not isinstance(displacement, dict) or not displacement
                    or not isinstance(reaction, dict) or displacement.keys() != reaction.keys()):
                raise ValueError("actuator displacement and reaction must describe the same components")
            for axis in displacement:
                key = (face, axis)
                if axis not in ("x", "y", "z") or key in seen:
                    raise ValueError("invalid or repeated actuator component")
                seen.add(key)
                drive = drives.setdefault(key, {"face": face, "axis": axis, "x": [], "y": []})
                drive["x"].append(_number(displacement[axis], "actuator displacement") / _LENGTH_IN_METERS[units])
                drive["y"].append(_number(reaction[axis], "actuator reaction"))
        if not seen or len(seen) != len(drives) or any(len(drive["x"]) != len(history) for drive in drives.values()):
            raise ValueError("actuator components must be consistent throughout the path")
    final_scale = _number(data["solution_scale"], "solution scale")
    if history[0]["scale"] != 0 or history[-1]["scale"] != final_scale:
        raise ValueError("the last path step must match the stored displacement field")
    failure = data["failure"]
    unmet = None if data["converged"] else _number(failure["first_unmet_requested_scale"], "unmet scale")
    if unmet is not None and unmet <= final_scale:
        raise ValueError("the unmet scale must follow the last converged step")

    if curve is not None:
        label = curve["label"]
        key = (curve["face"], curve["axis"])
        if key not in drives or not isinstance(label, str) or not label.strip():
            raise ValueError("the reference curve requires a label and a matching actuator face and axis")
        x, y = curve["displacement_m"], curve["reaction_n"]
        if not isinstance(x, list) or not isinstance(y, list) or len(x) < 2 or len(x) != len(y):
            raise ValueError("the reference curve requires equal displacement and reaction lists with at least two points")
        drives[key]["reference"] = {"label": label.strip(),
                                    "x": [_number(v, "reference displacement") / _LENGTH_IN_METERS[units] for v in x],
                                    "y": [_number(v, "reference reaction") for v in y]}
    return {"steps": history, "drives": list(drives.values()), "finalScale": final_scale, "unmetScale": unmet}


def _recover_path_fields(grid, points, elements, order, solution_m, meta, units):
    from assembly import Material, material_elasticity, von_mises
    from export_web_case import resolve_material
    from mesh_tet import TetMesh
    from nonlinear_solid import recover_cell_fields

    properties = meta.get("material_properties")
    if not isinstance(properties, dict) or not isinstance(meta.get("material"), str):
        raise ValueError("stress recovery requires the material properties saved with the solution")
    if meta["material"] == "orthotropic":
        material = resolve_material(properties)
    else:
        material = Material(meta["material"], properties["young_modulus_pa"], properties["poisson_ratio"])
    mesh = TetMesh(points * _LENGTH_IN_METERS[meta["coordinate_unit"]], elements, order, meta["model_unit"])
    cauchy, green = recover_cell_fields(mesh, material_elasticity(material), solution_m)
    stress_factor = 1e-6 if units == "mm" else 1.
    indices = ((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (2, 0))
    voigt_stress = np.column_stack([cauchy[:, i, j] for i, j in indices]) * stress_factor
    equivalent = von_mises(voigt_stress)
    grid.cell_data["cauchy_vm"] = equivalent
    for i, axis in enumerate(_STRESS_COMPONENTS):
        grid.cell_data[f"cauchy_{axis}"] = voigt_stress[:, i]
    principal_stress = np.linalg.eigvalsh(cauchy) * stress_factor
    principal_strain = np.linalg.eigvalsh(green) * 100
    for name, i in (("min", 0), ("max", -1)):
        grid.cell_data[f"cauchy_principal_{name}"] = principal_stress[:, i]
        grid.cell_data[f"green_principal_{name}"] = principal_strain[:, i]
    stress_unit = "MPa" if units == "mm" else "Pa"
    return float(equivalent.max()), stress_unit


def write_displacement_path_html(source: Path, output: Path, *, units: str | None, title: str, note: str = "",
                                 reference_curve: Path | None = None, volume_sections: bool = False,
                                 conclusions: list[str] | None = None, recover_stress: bool = False) -> None:
    """@entry Visualize a CLI path history and its last converged displacement field."""
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("analysis") != "geometrically_nonlinear_displacement_path":
        raise ValueError("expected a nonlinear displacement-path report JSON")
    meta = data["metadata"]
    units = units or meta["model_unit"]
    if (units not in _LENGTH_IN_METERS or meta["coordinate_unit"] not in _LENGTH_IN_METERS
            or meta["displacement_unit"] not in _LENGTH_IN_METERS or meta["force_unit"] != "N"
            or meta["connectivity_index_base"] != 0 or meta["dof_order"] != "node-major xyz"):
        raise ValueError("unsupported displacement report units or indexing")
    points = np.asarray(data["coordinates"], dtype=float)
    elements = np.asarray(data["elements"])
    solution = np.asarray(data["solution"], dtype=float)
    order = meta["order"]
    width = {1: 4, 2: 10}.get(order)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all()
            or solution.shape != (3 * len(points),) or not np.isfinite(solution).all()
            or width is None or elements.dtype.kind not in "iu" or elements.ndim != 2
            or elements.shape[1] != width or not len(elements) or np.any(elements < 0) or np.any(elements >= len(points))):
        raise ValueError("invalid tetrahedral mesh or displacement field in the report")
    curve = json.loads(reference_curve.read_text(encoding="utf-8")) if reference_curve else None
    if reference_curve and not isinstance(curve, dict):
        raise ValueError("reference curve JSON must contain an object")
    path = _path_history(data, units, curve)
    grid = to_vtk_grid(points, elements, order)
    solution_m = solution * _LENGTH_IN_METERS[meta["displacement_unit"]]
    grid.point_data["displacement"] = solution_m.reshape(-1, 3) / _LENGTH_IN_METERS[units]
    stress_peak = _recover_path_fields(grid, points, elements, order, solution_m, meta, units) if recover_stress else None
    report = _field_payload(grid, units, _LENGTH_IN_METERS[meta["coordinate_unit"]] / _LENGTH_IN_METERS[units],
                            volume_sections)
    report["loadPath"] = path
    if recover_stress:
        report["defaultField"] = _NONLINEAR_FIELDS[0][1]
    steps = path["steps"]
    rows = [("完成的请求步", str(sum(step["requested"] for step in steps))),
            ("最大平衡残差", f'{max(step["residual"] for step in steps):.4g}'),
            ("末步应变能", f'{steps[-1]["energy"]:.5g} J'),
            ("云图对应位移倍数", f'{path["finalScale"]:.6g}')]
    if stress_peak is not None:
        peak, stress_unit = stress_peak
        rows.append(("末步最大单元等效应力", f"{peak:.5g} {stress_unit}"))
    details = '<table class="summary">' + "".join(f"<tr><th>{key}</th><td>{value}</td></tr>" for key, value in rows) + "</table>"
    messages = conclusions or [f'末步外表面最大位移为 {report["fields"][0]["max"]:.5g} {units}。']
    if recover_stress:
        messages = [*messages, "应力按变形后体积平均，应变按参考体积平均。等效应力和主值从单元平均张量计算。"]
    paragraphs = "".join(f"<li>{escape(line)}</li>" for line in messages)
    _write_report(output, report, title=title, source=source.name, note=note, details=details, paragraphs=paragraphs)

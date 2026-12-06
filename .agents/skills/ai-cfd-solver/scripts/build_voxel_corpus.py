"""Generate grouped transient training cases from the project's native lightweight CFD solver."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
from case_data import read_case, write_npz
from import_voxel_series import convert
from prepare_obstacle_adaptive import augment

L_REF = 0.14
U_REF = 1.0
AREA_REF = 0.0052
POINT_COUNT = 2048
STEPS = tuple(range(0, 161, 8))
TRAIN = ("tapered", "box", "ellipsoid", "yaw-box", "wedge")
HOLDOUT = ("cylinder", "hex-prism")
SETTINGS = {
    "version": 1,
    "cell_size_m": 0.01,
    "time_step_s": 0.0025,
    "max_fractional_volume_imbalance_per_step": 0.0002,
    "geometry": {"type": "empty"},
    "density_kg_m3": 1.0,
    "kinematic_viscosity_m2_s": 0.0008,
    "wall": "no_slip",
    "inlet": "uniform",
    "span": "full",
    "outlet_pressure_pa": 0.0,
    "pressure": "baseline",
}


def prism(footprint, bottom, top):
    """Extrude a closed polygon in the periodic span direction."""
    vertices = np.column_stack((footprint, np.full(len(footprint), bottom)))
    face = pv.PolyData(vertices, [len(vertices), *range(len(vertices))])
    return face.extrude((0, 0, top - bottom), capping=True)


def primitive(name):
    """Build a closed and distinct analytic training or holdout surface in SI units."""
    if name == "box":
        shape = pv.Cube(
            center=(0.268, 0.201, 0.040), x_length=0.100, y_length=0.079, z_length=0.052
        )
    elif name == "ellipsoid":
        shape = pv.Sphere(theta_resolution=12, phi_resolution=8)
        shape.points = shape.points * (0.183, 0.115, 0.056) + (0.273, 0.196, 0.039)
    elif name == "yaw-box":
        center = (0.275, 0.201, 0.041)
        shape = pv.Cube(center=center, x_length=0.127, y_length=0.057, z_length=0.056)
        shape = shape.rotate_z(28, point=center)
    elif name == "wedge":
        shape = prism([(0.194, 0.165), (0.348, 0.200), (0.194, 0.237)], 0.012, 0.068)
    elif name == "cylinder":
        shape = pv.Cylinder(
            center=(0.267, 0.197, 0.040),
            direction=(0, 0, 1),
            radius=0.047,
            height=0.057,
            resolution=16,
            capping=True,
        )
    elif name == "hex-prism":
        shape = prism(
            [
                (0.204, 0.174),
                (0.236, 0.145),
                (0.303, 0.158),
                (0.344, 0.208),
                (0.294, 0.246),
                (0.222, 0.230),
            ],
            0.013,
            0.069,
        )
    else:
        raise ValueError(f"Unknown primitive {name}")
    shape = shape.triangulate().clean()
    if shape.n_open_edges or not shape.is_manifold:
        raise ValueError(f"Expected a closed manifold for {name}")
    return shape.compute_normals(consistent_normals=True, auto_orient_normals=True)


def install_mesh(name, assets, output):
    mesh_path = output / "meshes" / f"{name}.stl"
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    if mesh_path.exists():
        return mesh_path
    if name == "tapered":
        shutil.copyfile(assets / "web/samples/tapered-block-mm.stl", mesh_path)
    else:
        primitive(name).save(mesh_path, binary=True)
    return mesh_path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshot_paths(folder):
    return [folder / f"{step:03d}.vti" for step in STEPS]


def restore_tapered(archive_root, speed, snapshots, case_path, archive):
    """Copy original accepted data verbatim for the existing experiment geometry."""
    previous = archive_root / "obstacle-ramp-C-20261205"
    numerical = archive_root / "numerical" / f"speed-{speed:.1f}"
    shutil.copyfile(numerical / "case.json", case_path)
    for step, dest in zip(STEPS, snapshots, strict=True):
        if speed != 1.0:
            source = previous / "source" / f"{speed:.1f}" / dest.name
        elif step <= 40:
            source = numerical / dest.name
        else:
            source = archive_root / "convergence-20261203/long-reference" / dest.name
        if not dest.exists():
            shutil.copyfile(source, dest)
        if digest(source) != digest(dest):
            raise ValueError(f"Copied snapshot differs from its source: {dest}")
    shutil.copyfile(previous / "data" / f"long-accepted-{speed:.1f}.npz", archive)


def emit(command, path):
    partial = path.with_suffix(path.suffix + ".partial")
    try:
        with partial.open("wb") as stream:
            subprocess.run(command, stdout=stream, check=True)
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def simulate(binary, speed, mesh_path, snapshots, case_path, archive):
    """Use the native CLI for rasterization and every accepted field snapshot."""
    with tempfile.TemporaryDirectory() as folder:
        settings = Path(folder) / "settings.json"
        settings.write_text(json.dumps({**SETTINGS, "inlet_speed_m_s": speed}))
        emit(
            [
                binary,
                "--stl",
                mesh_path,
                "--scale-to-m",
                "1",
                "--settings",
                settings,
                "--case-only",
            ],
            case_path,
        )
        for step, dest in zip(STEPS, snapshots, strict=True):
            if not dest.exists():
                emit([binary, "--case", case_path, "--steps", str(step), "--vti"], dest)
        raw = Path(folder) / "fields.npz"
        fields = convert(snapshots, L_REF, U_REF, AREA_REF, POINT_COUNT)
        write_npz(raw, validator=read_case, **fields)
        augment(raw, mesh_path, case_path, L_REF, archive)


def audit_case(case_path, snapshots, archive, speed):
    """Check archived states, reference scales and native acceptance metadata."""
    case = read_case(archive)
    spec = json.loads(case_path.read_text())
    mesh = spec["source_mesh"]
    if (
        case["volume"].shape != (len(STEPS), POINT_COUNT, 4)
        or not torch.isfinite(case["volume"]).all()
        or case["voxel_grid"] is None
        or not torch.equal(case["initial_values"], case["volume"][0])
        or not np.allclose(case["times"] * L_REF / U_REF, np.array(STEPS) * 0.0025)
        or not np.isclose(case["controls"][-1, 0], speed)
        or not np.isclose(case["conditions"][1], speed)
        or not np.isclose(spec["kinematic_viscosity_m2_s"], 0.0008)
    ):
        raise ValueError(f"Invalid case archive: {archive}")
    revisions, devices, divergence, audits = set(), set(), [], []
    for expected_step, path in zip(STEPS, snapshots, strict=True):
        field = pv.read(path)
        info = json.loads(bytes(field.field_data["manifest_utf8"].ravel()))
        case_info = info["run"]["case"]
        source = case_info["source_mesh"]
        if (
            info["step"] != expected_step
            or info["grid_cells"] != [96, 40, 8]
            or info["pressure_datum_pa"] != 0
            or source["source_fnv1a64"] != mesh["source_fnv1a64"]
            or source.get("raster_fnv1a64") != mesh.get("raster_fnv1a64")
            or case_info["pressure"] != "baseline"
            or not np.isclose(case_info["inlet_speed_m_s"], speed)
            or not np.isclose(
                info["accepted_inlet_m_s"], speed * min(expected_step / 60, 1)
            )
            or info["max_abs_fluid_divergence_s_inv"]
            > info["divergence_tolerance_s_inv"]
        ):
            raise ValueError(f"Invalid snapshot or source geometry: {path}")
        revisions.add(info["solver_revision"])
        devices.add(info["device"])
        divergence.append(info["max_abs_fluid_divergence_s_inv"])
        audits.append(
            {
                "step": expected_step,
                "sha256": digest(path),
                "inlet_speed_m_s": info["accepted_inlet_m_s"],
            }
        )
    return {
        "geometry_fingerprint": mesh["source_fnv1a64"],
        "raster_fingerprint": mesh["raster_fnv1a64"],
        "case_sha256": digest(archive),
        "solver_revisions": sorted(revisions),
        "source_devices": sorted(devices),
        "max_divergence_s_inv": max(divergence),
        "source_fields": audits,
    }


def build_case(name, split, speed, assets, binary, output, archive_root):
    mesh = install_mesh(name, assets, output)
    folder = output / "source" / name / f"{speed:.1f}"
    folder.mkdir(parents=True, exist_ok=True)
    case_path = folder / "case.json"
    snapshots = snapshot_paths(folder)
    case_id = f"{name}-{speed:.1f}"
    archive = output / "data" / f"{case_id}.npz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if name == "tapered":
        restore_tapered(archive_root, speed, snapshots, case_path, archive)
    else:
        simulate(binary, speed, mesh, snapshots, case_path, archive)
    return {
        "id": case_id,
        "geometry": name,
        "split": split,
        "speed_m_s": speed,
        "archive": str(archive.relative_to(output)),
        "mesh": str(mesh.relative_to(output)),
        "source_case": str(case_path.relative_to(output)),
        "snapshots": [str(p.relative_to(output)) for p in snapshots],
        **audit_case(case_path, snapshots, archive, speed),
    }


def build(args):
    """@entry Export real native snapshots and create a geometry-isolated split."""
    torch.set_num_threads(2)
    jobs = [(geom, "train", speed) for geom in TRAIN for speed in (0.8, 1.2)]
    jobs += [(geom, "geometry_holdout", 1.0) for geom in HOLDOUT]
    jobs += [("tapered", "speed_holdout", 1.0)]
    manifest = {
        "format": "lightweight-cfd-ai-voxel-corpus-v1",
        "source": "lightweight-cfd native uniform voxel pressure baseline",
        "steps": STEPS,
        "grid": [96, 40, 8],
        "samples_per_frame": POINT_COUNT,
        "units": {"length_m": L_REF, "velocity_m_s": U_REF, "area_m2": AREA_REF},
        "cases": [],
    }
    for name, split, speed in jobs:
        case = build_case(
            name,
            split,
            speed,
            args.solver_dir,
            args.binary,
            args.output,
            args.archive_root,
        )
        manifest["cases"].append(case)
        print(f"{case['id']} {split} {case['geometry_fingerprint']}", flush=True)
        partial = args.output / "corpus.json.partial"
        partial.write_text(json.dumps(manifest, indent=2) + "\n")
        partial.replace(args.output / "corpus.json")
    groups = {}
    for case in manifest["cases"]:
        group = "train" if case["split"] == "speed_holdout" else case["split"]
        previous = groups.setdefault(case["raster_fingerprint"], group)
        if previous != group:
            raise ValueError("A raster geometry crosses the geometry holdout partition")


def main():
    project = Path(__file__).resolve().parents[4]
    solver = project / ".agents/skills/lightweight-cfd"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--solver-dir", type=Path, default=solver)
    parser.add_argument(
        "--binary", type=Path, default=solver / "target/release/lightweight-cfd"
    )
    parser.add_argument(
        "--archive-root", type=Path, default=project / "outputs/ai-cfd-solver"
    )
    build(parser.parse_args())


if __name__ == "__main__":
    main()

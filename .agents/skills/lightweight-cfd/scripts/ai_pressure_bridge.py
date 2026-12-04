"""Exchange accepted pressure-channel fields with the sibling AI CFD solver."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from check_field_export import inspect, read_field
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

OWNER = Path(__file__).resolve().parents[1]
AI = OWNER.parent / "ai-cfd-solver" / "scripts"


def read_snapshot(path):
    meta, a = read_field(path)
    c = meta["run"]["case"]
    if (
        c["span"] != "plane"
        or c["inlet"] != "pressure"
        or c.get("thermal")
        or c.get("initial_flow")
        or meta["run"]["changes"]
        or meta["active_depth"] != 1
        or meta["sampling"] != "instantaneous"
    ):
        raise ValueError(
            "Expected an isothermal, fixed-pressure planar trajectory from rest"
        )
    inspect(meta, a)
    mask = a["solid_mask"][0].astype(bool)
    # Preserve pressure differences even with a large absolute outlet datum.
    gauge_pa = (
        a["kinematic_pressure_m2_s2"][0][~mask].astype(float) * c["density_kg_m3"]
    )
    fields = np.column_stack((a["velocity_m_s"][0][~mask], gauge_pa))
    return meta, mask, fields


def surface(mask, depth, spacing, wall):
    """Represent each extruded face by its centroid, oriented into the fluid."""
    ny, nx = mask.shape
    parts = []

    def append(x, y, z, axis, sign, tag, area, load=False):
        coords = np.stack(np.broadcast_arrays(x, y, z), axis=-1).reshape(-1, 3)
        normals = np.zeros_like(coords)
        normals[:, axis] = sign
        parts.append(
            (
                coords,
                normals,
                np.full(len(coords), tag),
                np.full(len(coords), area),
                np.full(len(coords), load, bool),
            )
        )

    height = depth / 2
    for axis, length in [(0, nx), (1, ny)]:
        raster = mask if axis == 0 else mask.T
        y, x = np.nonzero(raster[:, 1:] != raster[:, :-1])
        face = x + 1
        along = y + 0.5
        append(
            *((face, along) if axis == 0 else (along, face)),
            height,
            axis,
            np.where(raster[y, x], 1.0, -1.0),
            0,
            depth * spacing**2,
            True,
        )
        for side in [0, 1]:
            along = np.flatnonzero(~raster[:, -1 if side else 0]) + 0.5
            face = float(side * length)
            tag = (2 + side) if axis == 0 else (1 if wall == "no_slip" else 4)
            append(
                *((face, along) if axis == 0 else (along, face)),
                height,
                axis,
                1 - 2 * side,
                tag,
                depth * spacing**2,
            )
    y, x = np.nonzero(~mask)
    for side in [0, 1]:
        append(x + 0.5, y + 0.5, float(side * depth), 2, 1 - 2 * side, 5, spacing**2)
    xyz, normals, tags, areas, loads = (np.concatenate(a) for a in zip(*parts))
    # For an empty no-slip channel use the lower wall as the force reference.
    if not loads.any():
        loads = (tags == 1) & (normals[:, 1] == 1)
        if not loads.any():
            raise ValueError(
                "AI case needs a load surface (body or no-slip channel wall)"
            )
    return xyz * spacing, normals, tags, areas, loads


def nondimensional(fields, case, speed):
    values = fields.astype(np.float64)
    values[:, :3] /= speed
    values[:, 3] *= 2 / (case["density_kg_m3"] * speed**2)
    return values.astype("f")


def ai_case(meta, mask, first, steps, length, speed):
    """Use only step zero and prescribed controls to construct all inference inputs."""
    case = meta["run"]["case"]
    if (
        meta["step"] != 0
        or len(steps) < 2
        or steps[0] != 0
        or np.any(np.diff(steps) <= 0)
    ):
        raise ValueError(
            "Supply step zero followed by strictly increasing forecast steps"
        )
    if min(speed, length) <= 0 or not np.isfinite([speed, length]).all():
        raise ValueError("Positive finite reference length and speed required")
    nx, ny, nz = meta["grid_cells"]
    spacing = meta["spacing_m"][0] / length
    xyz, normals, tags, areas, loads = surface(mask, nz, spacing, case["wall"])
    y, x = np.nonzero(~mask)
    volume = np.column_stack((x + 0.5, y + 0.5, np.full(len(x), nz / 2))) * spacing
    body_height = len(np.nonzero(mask.any(axis=1))[0])
    area = (body_height or nx) * nz * spacing**2
    gradient = (case["inlet_pressure_pa"] - case["outlet_pressure_pa"]) / (
        case["density_kg_m3"] * speed**2 * nx * spacing
    )
    return {
        "schema": "ai-cfd-case-v1",
        "bounds": [[0.0, 0.0, 0.0], np.array([nx, ny, nz]) * spacing],
        "boundary_xyz": xyz,
        "normals": normals,
        "tags": tags,
        "areas": areas,
        "load_mask": loads,
        "reference": [area, 1, 0, 0, 0, 1, 0],
        "conditions": [
            np.log(speed * length / case["kinematic_viscosity_m2_s"]),
            0,
            0,
            0,
            0,
        ],
        "times": np.asarray(steps) * case["time_step_s"] * speed / length,
        "controls": np.tile([0.0, 0.0, 0.0, 0.0, gradient], (len(steps) - 1, 1)),
        "initial_xyz": volume,
        "initial_values": nondimensional(first, case, speed),
        "volume_xyz": volume,
        "wall_xyz": xyz[loads],
    }


def export_series(paths, output, length, speed):
    """@entry Write trainer-compatible volume supervision from accepted VTI snapshots."""
    from case_data import write_npz

    snapshots = [read_snapshot(p) for p in paths]
    base, mask, first = snapshots[0]
    steps, labels, sources = [], [], []
    for path, (meta, other_mask, field) in zip(paths, snapshots, strict=True):
        if (
            meta["run"]["case"] != base["run"]["case"]
            or meta["solver_revision"] != base["solver_revision"]
            or not np.array_equal(mask, other_mask)
            or any(meta[k] != base[k] for k in ("grid_cells", "spacing_m", "origin_m"))
        ):
            raise ValueError(
                "Snapshots must share the physical case, lattice and solver revision"
            )
        steps.append(meta["step"])
        labels.append(nondimensional(field, base["run"]["case"], speed))
        sources.append(
            {
                "step": meta["step"],
                "vti_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                "accepted_batches_fnv1a64": meta["accepted_batches_fnv1a64"],
                "peak_div_s_inv": meta["max_abs_fluid_divergence_s_inv"],
            }
        )
    sample = ai_case(base, mask, first, steps, length, speed)
    manifest = {
        "format": "lightweight-cfd-ai-volume-v1",
        "case": base["run"]["case"],
        "solver_revision": base["solver_revision"],
        "length_m": length,
        "speed_m_s": speed,
        "frames": sources,
        "projection_tolerance_s_inv": base["divergence_tolerance_s_inv"],
    }
    write_npz(
        output, **sample, volume=np.stack(labels), cfd_manifest=json.dumps(manifest)
    )


def project_velocity(mask, values, h):
    """Least-squares fit to both face components with one psi per impermeable component."""
    ny, nx = mask.shape
    if values.shape != ((~mask).sum(), 3) or not np.isfinite(values).all():
        raise ValueError(
            "Expected three finite velocity components for each fluid cell"
        )
    nodes = np.arange((ny + 1) * (nx + 1)).reshape(ny + 1, nx + 1)
    # Locked edges share a streamfunction value. Free edge differences are oriented
    # bottom-to-top (u*h) or left-to-right (-v*h). The bottom wall fixes the gauge.
    solid_x = np.pad(mask, ((0, 0), (1, 0))) | np.pad(mask, ((0, 0), (0, 1)))
    solid_y = np.pad(mask, ((1, 0), (0, 0))) | np.pad(mask, ((0, 1), (0, 0)))
    solid_y[[0, -1]] = True
    pairs = [
        (nodes[:-1, :], nodes[1:, :], solid_x),
        (nodes[:, :-1], nodes[:, 1:], solid_y),
    ]
    lower, upper = (np.concatenate([p[i][p[2]] for p in pairs]) for i in (0, 1))
    graph = sparse.coo_matrix(
        (np.ones(len(lower)), (lower, upper)), shape=(nodes.size, nodes.size)
    )
    count, component = connected_components(graph, directed=False)
    velocity = np.zeros((ny, nx, 3))
    velocity[~mask] = values
    u = np.pad(velocity[:, :, 0], ((0, 0), (1, 1)), mode="edge")
    v = np.pad(velocity[:, :, 1], ((1, 1), (0, 0)), mode="edge")
    targets = (
        h
        * np.r_[
            ((u[:, :-1] + u[:, 1:]) * 0.5)[~solid_x],
            (-(v[:-1] + v[1:]) * 0.5)[~solid_y],
        ]
    )
    a, b = (component[np.concatenate([p[i][~p[2]] for p in pairs])] for i in (0, 1))
    rows = np.arange(len(targets))
    matrix = sparse.csr_matrix(
        (np.r_[-np.ones(len(a)), np.ones(len(b))], (np.r_[rows, rows], np.r_[a, b])),
        shape=(len(a), count),
    )
    free = np.arange(count) != component[0]
    m = matrix[:, free]
    psi = np.zeros(count)
    psi[free] = spsolve((m.T @ m).tocsc(), m.T @ targets)
    if not np.isfinite(psi).all():
        raise ValueError("Could not project predicted velocity on the target lattice")
    return psi[component].reshape(nodes.shape), float(
        np.sqrt(np.mean(((matrix @ psi - targets) / h) ** 2))
    )


def predict_seed(initial_path, checkpoint_path, steps, length, speed, output, binary):
    """@entry Query the linked AI model from step zero and validate its guess with Rust."""
    import torch
    from case_data import read_case, write_npz
    from latent_solver import LatentSolver

    meta, mask, first = read_snapshot(initial_path)
    arrays = ai_case(meta, mask, first, steps, length, speed)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        write_npz(tmp / "request.npz", **arrays)
        c = read_case(tmp / "request.npz")
        # Hash the very bytes used in inference and retain model identity in the replay.
        with Path(checkpoint_path).open("rb") as f:
            model_hash = hashlib.file_digest(f, "sha256").hexdigest()
            f.seek(0)
            ckpt = torch.load(f, weights_only=True, map_location="cpu")
        if ckpt["format"] != "ai-cfd-model-v1":
            raise ValueError("Unsupported AI checkpoint")
        channels = ckpt.get("supervised", {}).get("volume")
        if channels is None or len(channels) != 4 or not channels[:2].all():
            raise ValueError(
                "Checkpoint must have observed both in-plane velocity channels"
            )
        model = LatentSolver(**ckpt["config"])
        model.load_state_dict(ckpt["state"])
        model.eval()
        with torch.inference_mode():
            field = model.bind(c)
            state = field.initialize(c["initial_xyz"], c["initial_values"])
            for dt, control in zip(c["times"].diff(), c["controls"], strict=True):
                state = field.step(state, control, dt)
            forecast = field.query(state, c["volume_xyz"], "volume").numpy()
        if not np.isfinite(forecast).all():
            raise ValueError("AI returned a nonfinite field")
        psi, rmse = project_velocity(
            mask, forecast[:, :3] * speed, meta["spacing_m"][0]
        )
        case = meta["run"]["case"]
        packet = {
            "format": "lightweight-cfd-predicted-psi-v1",
            "case": case,
            "model_sha256": model_hash,
            "field_sha256": hashlib.sha256(
                forecast.astype("<f4").tobytes()
            ).hexdigest(),
            "forecast_time_s": steps[-1] * case["time_step_s"],
            "streamfunction_m2_s": psi.ravel().tolist(),
        }
        (tmp / "case.json").write_text(json.dumps(case, allow_nan=False))
        (tmp / "packet.json").write_text(json.dumps(packet, allow_nan=False))
        seeded = subprocess.check_output(
            [binary, "--predicted-case", tmp / "case.json", tmp / "packet.json"]
        )
    atomic_write(output, seeded)
    return {
        "reference_length_m": length,
        "reference_speed_m_s": speed,
        "forecast_steps": list(steps),
        "initial_solver_revision": meta["solver_revision"],
        "initial_vti_sha256": hashlib.sha256(
            Path(initial_path).read_bytes()
        ).hexdigest(),
        "projected_face_fit_rms_m_s": rmse,
        "discarded_spanwise_rms_m_s": float(
            np.sqrt(np.mean((forecast[:, 2] * speed) ** 2))
        ),
    }


def atomic_write(output, data):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        name = Path(f.name)
        try:
            f.write(data)
            f.close()
            name.replace(output)
        finally:
            name.unlink(missing_ok=True)


def solve(args):
    """@entry Try the external velocity guess, then run the normal steady solver."""

    def run_steady(case):
        return subprocess.run(
            [args.binary, "--steady", case, *([args.policy] if args.policy else [])],
            check=False,
            capture_output=True,
        )

    target = json.loads(args.case.read_text())
    if "format" in target or target.get("initial_flow"):
        raise ValueError(
            "A new AI-assisted steady run requires an unseeded physical case"
        )
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        attempt = {"mode": "ai"}
        try:
            with (tmp / "initial.vti").open("wb") as out:
                subprocess.run(
                    [args.binary, "--case", args.case, "--steps", "0", "--vti"],
                    stdout=out,
                    check=True,
                )
            attempt.update(
                predict_seed(
                    tmp / "initial.vti",
                    args.checkpoint,
                    args.steps,
                    args.length_m,
                    args.speed_m_s,
                    tmp / "seed.json",
                    args.binary,
                )
            )
            initial = run_steady(tmp / "seed.json")
            if initial.returncode:
                raise ValueError("AI-started CFD: " + initial.stderr.decode().strip())
            report = json.loads(initial.stdout)
            if report["steady"]["status"] != "settled":
                raise ValueError("AI-started CFD: " + report["steady"]["status"])
        except Exception as error:
            # The optional predictor (including its model loader) may reject an input.
            # A cold solve is valid only under the exact same original case and policy.
            attempt.update(mode="cold_fallback", reason=str(error))
            cold = run_steady(args.case)
            if not cold.stdout:
                raise RuntimeError(
                    f"{error}; cold solve: {cold.stderr.decode()}"
                ) from error
            report = json.loads(cold.stdout)
            if cold.returncode and report["steady"]["status"] == "settled":
                raise RuntimeError(cold.stderr.decode()) from error
        report["ai_initialization"] = attempt
        atomic_write(args.output, json.dumps(report, allow_nan=False).encode())
        if report["steady"]["status"] != "settled":
            raise RuntimeError(
                f"CFD ended with {report['steady']['status']}; see {args.output}"
            )
        return {
            "mode": attempt["mode"],
            "steps": report["steps"],
            "report": str(args.output),
        }


def main():
    """@entry Export pressure-driven training data or initialize a steady CFD run."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("export")
    sample.add_argument("snapshots", nargs="+", type=Path)
    predict = sub.add_parser("predict")
    predict.add_argument("initial_vti", type=Path)
    steady = sub.add_parser("solve")
    steady.add_argument("case", type=Path)
    steady.add_argument("--policy", type=Path)
    for action in (steady, predict):
        action.add_argument("checkpoint", type=Path)
        action.add_argument("--steps", nargs="+", type=int, required=True)
        action.add_argument(
            "--binary", type=Path, default=OWNER / "target/release/lightweight-cfd"
        )
    for action in (sample, predict, steady):
        action.add_argument("--length-m", type=float, required=True)
        action.add_argument("--speed-m-s", type=float, required=True)
        action.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(AI))
    if args.command == "export":
        export_series(args.snapshots, args.output, args.length_m, args.speed_m_s)
    elif args.command == "solve":
        print(json.dumps(solve(args)))
    else:
        print(
            json.dumps(
                predict_seed(
                    args.initial_vti,
                    args.checkpoint,
                    args.steps,
                    args.length_m,
                    args.speed_m_s,
                    args.output,
                    args.binary,
                )
            )
        )


if __name__ == "__main__":
    main()

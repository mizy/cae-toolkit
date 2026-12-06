"""Optional offline importer for a constant-control, 3D voxel-body VTI trajectory."""

import argparse
import itertools
import json

import numpy as np
from case_data import write_npz


def faces(mask, origin, spacing, wall):
    """Enumerate open-domain faces and solid-to-fluid faces, with inward fluid normals."""
    positions, normals, areas, tags = [], [], [], []

    def append(indices, axis, signs, tag):
        positions.extend(origin + indices * spacing)
        vectors = np.zeros((len(indices), 3))
        vectors[:, axis] = signs
        normals.extend(vectors)
        areas.extend([np.prod(np.delete(spacing, axis))] * len(indices))
        tags.extend([tag] * len(indices))

    for axis in range(3):
        left = mask.take(range(mask.shape[axis] - 1), axis=axis)
        right = mask.take(range(1, mask.shape[axis]), axis=axis)
        ids = np.argwhere(left != right)
        coords = ids.astype(float) + 0.5
        coords[:, axis] += 0.5
        append(coords, axis, np.where(left[tuple(ids.T)], 1, -1), 0)
        plane = list(mask.shape)
        plane[axis] = 1
        coords = np.indices(plane).reshape(3, -1).T.astype(float) + 0.5
        for side in (0, 1):
            coords[:, axis] = mask.shape[axis] * side
            tag = ((2, 3), (wall, wall), (5, 5))[axis][side]
            wet = ~mask.take(0 if side == 0 else -1, axis=axis).ravel()
            if axis == 2:
                # Across the periodic seam a wet cell may face a solid. Such a
                # face belongs to the obstacle, even when it is on the domain cut.
                opposite = mask.take(-1 if side == 0 else 0, axis=axis).ravel()
                append(coords[wet & opposite], axis, 1 - 2 * side, 0)
                wet = wet & ~opposite
            append(coords[wet], axis, 1 - 2 * side, tag)
    return np.array(positions), np.array(normals), np.array(areas), np.array(tags)


def accepted_controls(steps, amplitudes, dims, nominal, reference):
    """Average the native imposed inlet over each discrete step interval."""
    nx, ny = dims[:2]
    if nx <= 0 or nx % 96 or ny != 40 * (nx // 96):
        raise ValueError("Expected native uniform grid dimensions 96*f by 40*f")
    ramp = 60 * (nx // 96)
    if any(
        isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0
        for s in steps
    ):
        raise ValueError("Snapshot steps must be nonnegative integers")
    if any(b <= a for a, b in itertools.pairwise(steps)):
        raise ValueError("Snapshot steps must increase strictly")
    expected = np.array([nominal * min(s / ramp, 1) for s in steps])
    if not np.isfinite(amplitudes).all() or not np.allclose(
        amplitudes, expected, rtol=2e-6, atol=1e-7
    ):
        raise ValueError("Recorded accepted inlet does not match native ramp")

    def cumulative(step):
        n = min(step, ramp)
        return n * (n + 1) / (2 * ramp) + max(step - ramp, 0)

    return np.array(
        [
            nominal / reference * (cumulative(b) - cumulative(a)) / (b - a)
            for a, b in itertools.pairwise(steps)
        ]
    )


def convert(paths, length, speed, area, sample_count, inlet_history="accepted"):
    """@entry Convert VTI snapshots, preserving the chosen inlet history."""
    import pyvista as pv

    if (
        not np.isfinite([length, speed, area]).all()
        or min(length, speed, area, sample_count) <= 0
    ):
        raise ValueError("Expected positive finite references and sample count")
    if inlet_history not in ("accepted", "nominal"):
        raise ValueError("inlet_history must be 'accepted' or 'nominal'")
    labels, times, steps, amplitudes = [], [], [], []
    for path in paths:
        mesh = pv.read(path)
        meta = json.loads(bytes(mesh.field_data["manifest_utf8"].ravel()))
        run = meta["run"]
        desc = run["case"]
        if (
            meta["format"] != "lightweight-cfd-field-v1"
            or meta["sampling"] != "instantaneous"
            or desc["span"] != "full"
            or desc["inlet"] != "uniform"
            or desc["wall"] not in ("no_slip", "slip")
            or run["changes"]
        ):
            raise ValueError(
                "Expected full 3D uniform inlet, constant-control voxel snapshots"
            )
        dims = tuple(np.array(mesh.dimensions) - 1)
        solid = (
            np.array(mesh.cell_data["solid_mask"]).astype(bool).reshape(dims, order="F")
        )
        if not labels:
            source, first_mask = desc, solid
            origin = np.array(mesh.origin) / length
            spacing = np.array(mesh.spacing) / length
            if not solid.any():
                raise ValueError("Need a solid body to define the load surface")
            boundary, normals, areas, tags = faces(
                solid, origin, spacing, 1 if desc["wall"] == "no_slip" else 4
            )
            fluid = np.flatnonzero(~solid.ravel(order="F"))
            ids = np.random.default_rng(42).choice(
                fluid, min(len(fluid), sample_count), replace=False
            )
            xyz = (
                origin
                + (np.array(np.unravel_index(ids, dims, order="F")).T + 0.5) * spacing
            )
        elif (
            desc != source
            or not np.array_equal(solid, first_mask)
            or not np.allclose(mesh.origin, origin * length)
            or not np.allclose(mesh.spacing, spacing * length)
        ):
            raise ValueError("Geometry, medium or boundaries changed between snapshots")
        u = np.asarray(mesh.cell_data["velocity_m_s"])[ids] / speed
        # Source stores (p - p_out)/rho directly, preserving small pressure changes.
        cp = 2 * np.asarray(mesh.cell_data["kinematic_pressure_m2_s2"])[ids] / speed**2
        labels.append(np.column_stack((u, cp)))
        times.append(meta["time_s"] * speed / length)
        if inlet_history == "accepted":
            try:
                steps.append(meta["step"])
                amplitudes.append(float(meta["accepted_inlet_m_s"]))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("Snapshot lacks valid step or accepted inlet") from exc
    if len(times) < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("Supply at least two snapshots in ascending physical time")
    incoming = source["inlet_speed_m_s"] / speed
    controls = np.tile([incoming, 0, 0, 0, 0], (len(times) - 1, 1))
    if inlet_history == "accepted":
        controls[:, 0] = accepted_controls(
            steps, amplitudes, dims, source["inlet_speed_m_s"], speed
        )
    body = tags == 0
    return {
        "schema": "ai-cfd-case-v1",
        "bounds": [origin, origin + spacing * np.array(dims)],
        "boundary_xyz": boundary,
        "normals": normals,
        "areas": areas,
        "tags": tags,
        "load_mask": body,
        "conditions": [
            np.log(speed * length / source["kinematic_viscosity_m2_s"]),
            incoming,
            0,
            0,
            0,
        ],
        "reference": [area / length**2, 1, 0, 0, 0, 1, 0],
        "initial_xyz": xyz,
        "initial_values": labels[0],
        "volume_xyz": xyz,
        "wall_xyz": boundary[body],
        "times": times,
        "controls": controls,
        "volume": labels,
    }


def main():
    """@entry Import VTI snapshots without requiring the source solver at runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+")
    parser.add_argument("--length-m", type=float, required=True)
    parser.add_argument("--speed-m-s", type=float, required=True)
    parser.add_argument("--area-m2", type=float, required=True)
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument(
        "--inlet-history", choices=("accepted", "nominal"), default="accepted"
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    write_npz(
        args.output,
        **convert(
            args.snapshots,
            args.length_m,
            args.speed_m_s,
            args.area_m2,
            args.samples,
            inlet_history=args.inlet_history,
        ),
    )


if __name__ == "__main__":
    main()

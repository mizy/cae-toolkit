"""Score synchronized browser samples against native lightweight CFD snapshots."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv


def score(predicted, truth, speed):
    error = np.asarray(predicted, dtype=np.float64) - truth
    return {
        "velocity_vector_rmse_m_s": float(
            np.sqrt(np.mean(np.sum(error[:, :3] ** 2, axis=1))) * speed
        ),
        "velocity_component_rmse_m_s": (
            np.sqrt(np.mean(error[:, :3] ** 2, axis=0)) * speed
        ).tolist(),
        "cp_rmse": float(np.sqrt(np.mean(error[:, 3] ** 2))),
    }


def read_vti(path):
    field = pv.read(path)
    metadata = json.loads(bytes(field.field_data["manifest_utf8"].ravel()))
    return field, metadata


def physical(field):
    return np.column_stack(
        (field.cell_data["velocity_m_s"], field.cell_data["kinematic_pressure_m2_s2"])
    )


def score_case(case, output, corpus, slug, reference):
    archived = corpus / "view" / slug / "tuned"
    archive_meta = json.loads((archived / "manifest.json").read_text())
    original_bundle = corpus / "rest-view" / slug
    original_meta = json.loads((original_bundle / "manifest.json").read_text())
    if case["manifest"]["case_sha256"] != original_meta["case_sha256"]:
        raise ValueError("Browser rollout does not use the same bound input case")
    # Model cases are a fixed wet-cell subset of horizontal 2×2 blocks in the CFD grid.
    cells = np.fromfile(archived / "wet-indices.u32", "<u4")
    served = np.fromfile(original_bundle / "wet-indices.u32", "<u4")
    np.testing.assert_array_equal(cells, served)
    count = len(cells)
    shape = (archive_meta["frames"], count, 4)
    truth_archive = np.fromfile(archived / "truth.f32", "<f4").reshape(shape)
    torch_reference = None
    if case["manifest"]["checkpoint_sha256"] == archive_meta["checkpoint_sha256"]:
        torch_reference = np.fromfile(archived / "reference.f32", "<f4").reshape(shape)
    meta = json.loads((archived / "view.json").read_text())
    nx, ny, nz = meta["dims"]
    speed = meta["velocity_scale_m_s"]
    archive_snapshots = corpus / "source" / slug.rsplit("-", 1)[0] / "1.0"
    snapshots = reference / slug
    junction = len(truth_archive) - 1
    old, original = read_vti(archive_snapshots / f"{junction * 8:03d}.vti")
    new, replayed = read_vti(snapshots / f"{junction * 8:04d}.vti")
    if original["run"] != replayed["run"]:
        raise ValueError("The reference replay changed the archived run specification")
    np.testing.assert_array_equal(physical(old), physical(new))
    solid = np.asarray(old.cell_data["solid_mask"])
    np.testing.assert_array_equal(np.asarray(new.cell_data["solid_mask"]), solid)
    tiles = (nz, ny, 2, nx, 2)
    np.testing.assert_array_equal(
        np.flatnonzero(~solid.astype(bool).reshape(tiles).any(axis=(2, 4)).ravel()),
        cells,
    )
    rows = []
    frozen = None
    for item in case["frames"]:
        step = item["step"]
        predicted = np.fromfile(output / case["id"] / f"{step:04d}.f32", "<f4").reshape(
            count, 4
        )
        if step < junction:
            truth = truth_archive[step]
        else:
            field, native = read_vti(snapshots / f"{step * 8:04d}.vti")
            if (
                native["format"] != "lightweight-cfd-field-v1"
                or native["sampling"] != "instantaneous"
                or native["run"]["case"] != replayed["run"]["case"]
                or native["step"] != step * 8
                or not np.isclose(native["time_s"], item["time_s"], rtol=1e-6)
                or not np.isclose(native["accepted_inlet_m_s"], speed)
            ):
                raise ValueError(f"Invalid paired CFD snapshot at frame {step}")
            np.testing.assert_array_equal(field.dimensions, old.dimensions)
            np.testing.assert_allclose(field.origin, old.origin)
            np.testing.assert_allclose(field.spacing, old.spacing)
            np.testing.assert_array_equal(
                np.asarray(field.cell_data["solid_mask"]), solid
            )
            channels = physical(field)
            channels[:, :3] /= speed
            channels[:, 3] *= 2 / speed**2
            truth = channels.reshape(*tiles, 4).mean(axis=(2, 4)).reshape(-1, 4)[cells]
            if step == junction:
                np.testing.assert_array_equal(truth, truth_archive[junction])
                frozen = predicted
        row = {**item, **score(predicted, truth, speed)}
        if step > junction:
            row["frozen_frame_20"] = score(frozen, truth, speed)
        if torch_reference is not None and step <= junction:
            row["pytorch_max_abs_normalized"] = float(
                np.max(np.abs(predicted - torch_reference[step]))
            )
        rows.append(row)
    return {
        "name": case["name"],
        "case": slug,
        "checkpoint_sha256": case["manifest"]["checkpoint_sha256"],
        "fluid_points": count,
        "reference_device": replayed["device"],
        "reference_solver_revision": replayed["solver_revision"],
        "junction_native_max_abs_difference": 0.0,
        "first_failure": case["first_failure"],
        "frames": rows,
    }


def main():
    """@entry Produce a local score file without making labels available to the browser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--reference", type=Path, help="Directory of native reference VTI runs")
    args = parser.parse_args()
    measured = json.loads((args.output / "inference.json").read_text())
    # The default workbench orders the two geometry holdouts this way.
    slugs = {"transient-0": "cylinder-1.0", "transient-1": "hex-prism-1.0"}
    cases = [
        score_case(case, args.output, args.corpus, slugs[case["id"]], args.reference or args.output / "reference")
        for case in measured["cases"]
    ]
    (args.output / "error.json").write_text(
        json.dumps({"cases": cases}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

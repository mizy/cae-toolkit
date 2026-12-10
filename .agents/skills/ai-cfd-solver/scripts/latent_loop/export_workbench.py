"""@entry Bind the shared ONNX release to the public workbench display grids."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from latent_loop.data import cylinder_geometry, prepare_steady, query_data
from latent_loop.export import QUERY_INPUTS, bound_inputs, file_digest, packed, step_inputs
from latent_loop.train import QUERY, STATIC, Case, load
from latent_loop.warp_cases import bind_case, bind_query, prepared_grid


def read_json(path):
    return json.loads(path.read_text())


def display_archive(folder):
    view = read_json(folder / "result.json")["view"]
    indices = np.fromfile(folder / "wet-indices.u32", "<u4")
    shape = np.array(view["dims"])
    cells = np.stack(np.unravel_index(indices, shape[::-1])[::-1], axis=1)
    return view, indices, (cells + .5) / shape


@torch.inference_mode()
def export(args):
    torch.set_num_threads(2)
    source = read_json(args.graphs / "bundle.json")
    if source["feedback"] != "candidate" or file_digest(args.checkpoint) != source["checkpoint_sha256"]:
        raise ValueError("Graphs must use candidate feedback and match the checkpoint")
    for name in ("step", "query"):
        if file_digest(args.graphs / f"{name}.onnx") != source[f"{name}_sha256"]:
            raise ValueError(f"Unexpected {name} graph")

    model = load(args.checkpoint, "cpu")
    sources = {entry["name"]: entry for entry in read_json(args.data / "sources.json")}
    cases = []
    for name, prepared, archive in (
        ("comsol-001", "test-comsol-001", "comsol-001"),
        ("comsol-003", "test-comsol-003", "comsol-003"),
        ("aerozoo-2201", "valid-aerozoo-lattice22-2201", "aerozoo-lattice22-2201"),
    ):
        folder = args.archives / archive
        view, indices, coords = display_archive(folder)
        file = args.data / f"{prepared}.npz"
        case = Case(file, "cpu")
        provenance = sources[prepared]
        source_grid = prepared_grid(case, model.grid) if model.warp_background else model.grid
        frame = np.eye(3, dtype="i4")
        if case.steady:
            display = prepare_steady(folder, None, 42, provenance["declared_inlet_direction"], source_grid)
            frame = np.rint(display["frame"]).astype("i4")
            for key in STATIC:
                np.testing.assert_array_equal(display[key], case.static[key].numpy())
            np.testing.assert_array_equal(display["archive_rows"], np.arange(len(indices)))
            start = 0
        else:
            raw_path = args.comsol / (name.rsplit("-", 1)[-1] + ".npz")
            if file_digest(raw_path) != provenance["sha256"]:
                raise ValueError("COMSOL display mesh differs from the initial-state source")
            with np.load(raw_path, allow_pickle=False) as raw, np.load(file, allow_pickle=False) as prepared_case:
                low, span = prepared_case["origin"], prepared_case["span"]
                physical = np.array(view["origin_m"]) + coords * (np.array(view["dims"]) * view["spacing_m"])
                coords = (physical - low) / span
                coords[:, 2] = .5  # The original COMSOL field lives on the XY center plane.
                evaluate, _, _ = cylinder_geometry(raw["mesh_pos"].astype("f8"), raw["cells"], low, span)
                display = query_data(evaluate, prepared_case["parents"], prepared_case["wet"], coords, source_grid)
            start = round(view["times_s"][0] / case.time)
            np.testing.assert_allclose(view["times_s"], (start + np.arange(len(view["times_s"]))) * case.time)

        query = tuple(torch.from_numpy(display[key]) for key in QUERY)
        if model.warp_background:
            bind_case(case, model)
            query = bind_query(case.warp, query)
        step, bound = bound_inputs(model, case, start)
        query = model.query_inputs(bound, query)
        if len(query[0]) != len(indices) or not np.isclose(case.speed, view["velocity_scale_m_s"]):
            raise ValueError("Display coordinates or reference speed do not match the prepared case")
        case_dir = args.output / name
        case_dir.mkdir(parents=True, exist_ok=True)
        inputs = packed(case_dir, {**dict(zip(step_inputs(model), step, strict=True)),
                                  **dict(zip(QUERY_INPUTS[1:], (query[0], query[1].int(), query[2]), strict=True))})
        indices.tofile(case_dir / "wet-indices.u32")
        shutil.copyfile(folder / "surface.stl", case_dir / "surface.stl")
        inlet_axis = int(abs(frame[0]).argmax())
        inlet_sign = int(frame[0, inlet_axis])
        cases.append({"id": name, "inputs": inputs, "view": {**view, "inlet_axis": inlet_axis,
                      "inlet_sign": inlet_sign}, "points": len(indices), "steady": case.steady,
                      "seconds": case.time, "velocity_frame": frame.tolist(), "reference": archive,
                      "prepared_sha256": file_digest(file)})
        if model.warp_background:
            from latent_loop.warp_export import pack_tables

            cases[-1]["warp_tables"] = pack_tables(case_dir, case.warp)
        print(name, len(indices), flush=True)

    for name in ("step.onnx", "query.onnx"):
        shutil.copyfile(args.graphs / name, args.output / name)
    keys = ("checkpoint_sha256", "step_sha256", "query_sha256", "feedback")
    if "correction_gate" in source:
        keys += ("correction_gate",)
    if "gate_scale" in source:
        keys += ("gate_scale",)
    release = {key: source[key] for key in keys}
    release["grid"] = model.grid
    if model.warp_background:
        inverse = source["warp"]
        graph = args.graphs / inverse["file"]
        if file_digest(graph) != inverse["sha256"]:
            raise ValueError("Unexpected inverse map graph")
        shutil.copyfile(graph, args.output / inverse["file"])
        release["warp"] = inverse
    (args.output / "bundle.json").write_text(json.dumps({**release, "cases": cases}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "graphs", "data", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--comsol", type=Path, required=True)
    export(parser.parse_args())


if __name__ == "__main__":
    main()

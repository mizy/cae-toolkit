"""@entry Bind the shared ONNX release to the public workbench display grids."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from latent_loop.data import cylinder_geometry, geom_lookup, prepare_steady, query_data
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


def windsor_cut_input(args, model):
    prepared, reference = args.windsor_cut
    metadata = next(row for row in read_json(reference / "cases.json") if row["case"] == "windsor")
    cut = next(row for row in metadata["cuts"] if row["name"] == "underbody")
    rows = slice(cut["begin"], cut["end"])
    folder = args.archives / "catalogue-windsor-underbody"
    view, indices, _ = display_archive(folder)
    np.testing.assert_array_equal(indices, cut["wet"])
    with np.load(prepared, allow_pickle=False) as source, np.load(reference / "windsor.npz", allow_pickle=False) as grid:
        xyz, wall = grid["xyz"][rows], grid["wall"][rows]
        gids, gweights = geom_lookup(xyz, source["parents"])
        count = len(indices)
        values = {key: source[key] for key in STATIC}
        values.update(xyz=xyz, wall=wall, qgids=gids, qgweights=gweights,
                      qids=np.zeros((count, 8), "i8"), qweights=np.zeros((count, 8), "f4"),
                      qvalid=np.ones(count, bool), source=np.zeros((1, count, 5), "f4"),
                      qsource=np.arange(count), measure=np.ones(count, "f4"),
                      sample_ids=np.zeros((np.prod(model.grid), 1), "i8"),
                      sample_weights=np.ones((np.prod(model.grid), 1), "f4"),
                      near=np.zeros(count, bool), wake=np.zeros(count, bool), probe=-1,
                      seconds=0., dt=0., steady=True, speed=view["velocity_scale_m_s"],
                      channels=np.array([1, 1, 1, 1, 0], "f4"), frame=np.eye(3)[[0, 2, 1]])
    if not model.warp_background:
        raise ValueError("The published Windsor cut requires the warped coordinate query")
    args.output.mkdir(parents=True, exist_ok=True)
    file = args.output / "windsor-underbody.npz"
    np.savez_compressed(file, **values)
    return f"windsor-underbody:{file}:{folder.name}"


def write_binding(args, model, case, name, folder, view, indices, query, frame, file, start, *, scene_id=None):
    active_query = query
    if model.warp_background:
        bind_case(case, model)
        active_query = bind_query(case.warp, query)
    step, bound = bound_inputs(model, case, start)
    active_query = model.query_inputs(bound, active_query)
    if len(active_query[0]) != len(indices) or not np.isclose(case.speed, view["velocity_scale_m_s"]):
        raise ValueError("Display coordinates or reference speed do not match the prepared case")
    case_dir = args.output / name
    case_dir.mkdir(parents=True, exist_ok=True)
    inputs = packed(case_dir, {**dict(zip(step_inputs(model), step, strict=True)),
                              **dict(zip(QUERY_INPUTS[1:], (active_query[0], active_query[1].int(), active_query[2]), strict=True))})
    indices.tofile(case_dir / "wet-indices.u32")
    mesh = folder / "surface.stl"
    if mesh.is_file():
        shutil.copyfile(mesh, case_dir / "surface.stl")
    inlet_axis = int(abs(frame[0]).argmax())
    result = {"id": name, "inputs": inputs, "view": {**view, "inlet_axis": inlet_axis,
              "inlet_sign": int(frame[0, inlet_axis])}, "points": len(indices), "steady": case.steady,
              "seconds": case.time, "velocity_frame": frame.tolist(), "prepared_sha256": file_digest(file)}
    if scene_id:
        result["scene_id"] = scene_id
    else:
        result["reference"] = folder.name
    if model.warp_background:
        from latent_loop.warp_export import pack_tables

        result["warp_tables"] = pack_tables(case_dir, case.warp)
    print(name, len(indices), flush=True)
    return result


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
    if args.windsor_cut:
        args.display_case.append(windsor_cut_input(args, model))
    cases = []
    bindings = [
        ("comsol-001", "test-comsol-001", "comsol-001"),
        ("comsol-003", "test-comsol-003", "comsol-003"),
        ("aerozoo-2201", "valid-aerozoo-lattice22-2201", "aerozoo-lattice22-2201"),
    ]
    for extra in args.case + args.display_case:
        parts = extra.split(":")
        if len(parts) != 3 or not all(parts) or parts[0] in {binding[0] for binding in bindings}:
            raise ValueError(f"Invalid extra case binding: {extra}")
        bindings.append(tuple(parts))
    display_cases = {extra.split(":")[0] for extra in args.display_case}
    pairs = {}
    for pair in args.paired:
        name, scene, length = pair.split(":")
        length = float(length)
        if name not in {binding[0] for binding in bindings} or not scene or not np.isfinite(length) or length <= 0:
            raise ValueError(f"Invalid paired case: {pair}")
        pairs[name] = (scene, length)
    for name, prepared, archive in bindings:
        folder = args.archives / archive
        view, indices, coords = display_archive(folder)
        file = Path(prepared) if name in display_cases else args.data / f"{prepared}.npz"
        case = Case(file, "cpu")
        source_grid = prepared_grid(case, model.grid) if model.warp_background else model.grid
        frame = np.eye(3, dtype="i4")
        if name in display_cases:
            if not case.steady:
                raise ValueError(f"Expected a steady display input for {name}")
            with np.load(file, allow_pickle=False) as prepared_case:
                if "frame" in prepared_case:
                    frame = np.rint(prepared_case["frame"]).astype("i4")
            query = case.query
            if len(query[0]) == 9 * len(indices):
                query = tuple(values[4::9] for values in query)  # Centre of the 3×3 evaluation quadrature.
            start = 0
        elif case.steady:
            provenance = sources[prepared]
            display = prepare_steady(folder, None, 42, provenance["declared_inlet_direction"], source_grid)
            frame = np.rint(display["frame"]).astype("i4")
            for key in STATIC:
                np.testing.assert_array_equal(display[key], case.static[key].numpy())
            np.testing.assert_array_equal(display["archive_rows"], np.arange(len(indices)))
            start = 0
        else:
            provenance = sources[prepared]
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

        if name not in display_cases:
            query = tuple(torch.from_numpy(display[key]) for key in QUERY)
        cases.append(write_binding(args, model, case, name, folder, view, indices, query, frame, file, start))
        if name in pairs:
            scene_id, length = pairs[name]
            alternate = Case(file, "cpu")
            alternate.steady = not case.steady
            alternate.static["condition"][13] = float(alternate.steady)
            alternate_view = {key: value for key, value in view.items() if key not in ("comparison", "times_s")}
            alternate_view["times_s"] = [0.]
            if not alternate.steady:
                # Fixed nondimensional step and quiescent initial observations for a short extrapolation.
                alternate.dt.fill_(.1)
                alternate.time = .1 * length / case.speed
                alternate.samples = torch.zeros_like(alternate.samples[:1])
                alternate_view["times_s"] = (np.arange(17) * alternate.time).tolist()
                alternate_view["max_preview_steps"] = 16
            else:
                alternate.dt.zero_()
                alternate.time = 0.
            suffix = "steady" if alternate.steady else "transient"
            paired = write_binding(args, model, alternate, f"{name}-{suffix}", folder, alternate_view,
                                   indices, query, frame, file, 0, scene_id=scene_id)
            if alternate.steady:
                paired.update(reference=archive, reference_average=True)
            cases.append(paired)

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
    parser.add_argument("--case", action="append", default=[], metavar="ID:PREPARED:ARCHIVE",
                        help="额外的稳态实时绑定；可重复指定")
    parser.add_argument("--display-case", action="append", default=[], metavar="ID:NPZ:ARCHIVE",
                        help="Publish a prepared steady query grid")
    parser.add_argument("--paired", action="append", default=[], metavar="ID:SCENE_ID:LENGTH_M",
                        help="Enable the other mode with the same geometry and operating conditions")
    parser.add_argument("--windsor-cut", nargs=2, type=Path, metavar=("PREPARED", "REFERENCE"))
    export(parser.parse_args())


if __name__ == "__main__":
    main()

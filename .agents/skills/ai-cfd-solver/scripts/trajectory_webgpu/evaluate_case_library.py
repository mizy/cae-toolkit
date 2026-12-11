"""@entry Score the released AI graphs against matching case-library fields."""

import argparse
from base64 import b64decode
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch

from latent_loop.data import condition, geom_lookup, geometry_data, local_geometry, prepare_steady
from latent_loop.export import QUERY_INPUTS, bound_inputs, file_digest, step_inputs
from latent_loop.train import QUERY, Case, load
from latent_loop.warp_cases import bind_case, bind_query
from pack_workbench_result import write_result


HERE = Path(__file__).resolve().parent
LIGHTWEIGHT = HERE.parents[2] / "lightweight-cfd"


def read(path):
    return json.loads(path.read_text())


def polygon_geometry(vertices):
    start = np.asarray(vertices)
    end = np.roll(start, -1, axis=0)
    edge = end - start
    length2 = np.square(edge).sum(1)

    def evaluate(points):
        offset = points[:, None, :2] - start
        fraction = np.clip((offset * edge).sum(2) / length2, 0, 1)
        projected = start + fraction[..., None] * edge
        delta = points[:, None, :2] - projected
        closest = np.square(delta).sum(2).argmin(1)
        nearest = projected[np.arange(len(points)), closest]
        height = points[:, None, 1]
        crossing = (start[:, 1] > height) != (end[:, 1] > height)
        at_height = start[:, 0] + (height - start[:, 1]) * edge[:, 0] / np.where(edge[:, 1], edge[:, 1], 1)
        sign = np.where((crossing & (points[:, None, 0] < at_height)).sum(1) % 2, -1, 1)
        distance = np.linalg.norm(points[:, :2] - nearest, axis=1) * sign
        normal = edge[closest][:, [1, 0]] * [1, -1]
        if np.sum(start[:, 0] * end[:, 1] - start[:, 1] * end[:, 0]) < 0:
            normal *= -1
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        return distance, np.column_stack((nearest, points[:, 2])), np.column_stack((normal, np.zeros(len(points))))

    return evaluate


def planar(archive, grid):
    case = archive["case"]
    low, high = np.asarray(case["geometry"]["bounds_m"])
    span = high - low
    edges_x, edges_y = map(np.asarray, archive["cell_edges_m"])
    nx, ny = len(edges_x) - 1, len(edges_y) - 1
    nx_ny = np.array([nx, ny])
    if not np.allclose(np.r_[np.diff(edges_x), np.diff(edges_y)], np.repeat(span / nx_ny, nx_ny)):
        raise ValueError("Expected a uniform planar display lattice")
    cell = {index: flat for flat, index in enumerate(archive["layout"]) if index is not None}
    indices = np.array([cell[index] for index in archive["reference_support"]], dtype="<u4")
    cell_y, cell_x = np.divmod(indices, nx)
    roots, weights = np.polynomial.legendre.leggauss(3)
    offsets = np.stack(np.meshgrid(roots, roots), axis=-1).reshape(9, 2) / 2
    quadrature = np.outer(weights, weights).ravel() / 4
    points = (np.column_stack((cell_x, cell_y))[:, None] + .5 + offsets) / nx_ny
    points = np.column_stack((points.reshape(-1, 2), np.full(points.size // 2, .5)))
    vertices, = case["geometry"]["solids"]
    evaluate = polygon_geometry((vertices - low) / span)
    features = geometry_data(evaluate, local_geometry(evaluate), points, grid)
    bc = case["boundary_conditions"]
    speed = bc["inlet_speed_m_s"]
    density = case["fluid"]["density_kg_m3"]
    reynolds = speed * span[1] / case["fluid"]["kinematic_viscosity_m2_s"]
    wall_tag = {"no_slip": 3, "slip": 4}
    cond = condition(speed, np.r_[span, .06], True,
                     [1, 2, wall_tag[bc["bottom"]], wall_tag[bc["top"]], 4, 4], reynolds)
    features.update(condition=cond, source=np.zeros((1, len(points), 5), "f4"),
                    qsource=np.arange(len(points)), sample_ids=np.zeros((np.prod(grid), 1), "i8"),
                    sample_weights=np.ones((np.prod(grid), 1), "f4"), measure=np.ones(len(points), "f4"),
                    channels=np.array([1, 1, 0, 1, 0], "f4"), probe=-1, near=np.zeros(len(points), bool),
                    wake=np.zeros(len(points), bool), dt=0., seconds=0., speed=speed, steady=True)
    reference = np.frombuffer(b64decode(archive["frames"]["steady"]["reference_f32_base64"]), "<f4").reshape(-1, 3)
    normalized = np.column_stack((reference[:, :2] / speed, np.zeros(len(reference)),
                                  (reference[:, 2] - bc["outlet_pressure_pa"]) / (.5 * density * speed**2)))
    view = {"dims": [nx, ny, 1], "origin_m": [*low, 0.], "spacing_m": [*(span / nx_ny), .001],
            "times_s": [0.], "planar": True, "velocity_scale_m_s": speed, "pressure_label": "Cp"}
    return features, view, indices, normalized, quadrature


def predict(model, sessions, file, coordinates=None):
    case = Case(file, "cpu")
    if model.warp_background:
        bind_case(case, model)
    step, bound = bound_inputs(model, case, 0)
    query = case.query
    if coordinates is not None:
        xyz, wall = coordinates
        gids, gweights = geom_lookup(xyz, case.static["parents"].numpy())
        positions, gids, gweights, wall = map(torch.from_numpy, (xyz, gids, gweights, wall))
        query = bind_query(case.warp, (positions, None, None, gids, gweights, wall))
    query = model.query_inputs(bound, query)
    feeds = {name: tensor.numpy() for name, tensor in zip(step_inputs(model), step, strict=True)}
    start = perf_counter()
    refined, = sessions[0].run(["query_state"], feeds)
    features, ids, weights = (tensor.numpy() for tensor in (query[0], query[1].int(), query[2]))
    slices = []
    for left in range(0, len(ids), 8192):
        batch = slice(left, left + 8192)
        field, = sessions[1].run(None, dict(zip(QUERY_INPUTS, (refined, features[batch], ids[batch], weights[batch]), strict=True)))
        slices.append(field[:, :4])
    return np.concatenate(slices), (perf_counter() - start) * 1000


def publish(output, key, title, view, indices, field, truth, source, milliseconds, scope, surface=None):
    delta = field - truth
    dimensions = 2 if view.get("planar") else 3
    stats = {"velocity_rmse_over_u": float(np.sqrt(np.mean(np.square(delta[:, :dimensions]).sum(1)))),
             "cp_rmse": float(np.sqrt(np.mean(np.square(delta[:, 3])))),
             "cpu_ms": round(milliseconds, 2), "scope": scope, "points": len(indices)}
    write_result(output / ("catalogue-" + key), title, {**view, "comparison": stats}, indices,
                 [("current", "当前 AI 预测", field[None]), ("independent", source, truth[None])],
                 reference="independent", detail=scope, surface=surface)
    return stats


def mit_square_comparison(args, model, sessions):
    source = LIGHTWEIGHT / "web/samples/planar-experiments/mit-square.json"
    data = read(source)
    speed, side = data["inlet_m_s"], data["diameter_mm"] / 1000
    x, y = np.asarray(data["x"]) * side, np.asarray(data["y"])[::-1] * side
    nx, ny = len(x), len(y)
    dx, dy = x[1] - x[0], y[1] - y[0]
    np.testing.assert_allclose(np.diff(x), dx)
    np.testing.assert_allclose(np.diff(y), dy)
    fields = [np.frombuffer(b64decode(channel), "<f4").reshape(ny, nx)[::-1].ravel()
              for channel in json.loads(gzip.decompress(b64decode(data["fields"])))]
    xy = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    observed = np.isfinite(fields[0]) & np.isfinite(fields[1])
    observed &= (abs(xy) > side / 2).any(axis=1)
    indices = np.flatnonzero(observed)

    # Use the published square 0° DNS box, then query only the measured plane.
    domain_low = side * np.array([-12., -20.])
    span = side * np.array([42., 40., 1.5 * np.pi])
    vertices = side * np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    evaluate = polygon_geometry((vertices - domain_low) / span[:2])
    points = np.column_stack(((xy[indices] - domain_low) / span[:2], np.full(len(indices), .5)))
    features = geometry_data(evaluate, local_geometry(evaluate), points, model.grid)
    count = len(indices)
    features.update(condition=condition(speed, span, True, [1, 2, 4, 4, 4, 4], 10000),
                    source=np.zeros((1, count, 5), "f4"), qsource=np.arange(count),
                    sample_ids=np.zeros((np.prod(model.grid), 1), "i8"),
                    sample_weights=np.ones((np.prod(model.grid), 1), "f4"), measure=np.ones(count, "f4"),
                    channels=np.array([1, 1, 0, 0, 0], "f4"), probe=-1, near=np.zeros(count, bool),
                    wake=np.zeros(count, bool), dt=0., seconds=0., speed=speed, steady=True)
    file = args.report.parent / "mit-square-piv.npz"
    np.savez_compressed(file, **features)
    ai, milliseconds = predict(model, sessions, file)
    reference = np.column_stack((fields[0][indices], fields[1][indices], np.zeros((count, 2)))).astype("f4")
    ai[:, 2:] = 0  # The PIV comparison exposes only the two measured velocity components.
    error = ai[:, :2] - reference[:, :2]
    wake = (xy[indices, 0] > side / 2) & (xy[indices, 0] <= 3 * side) & (abs(xy[indices, 1]) <= side)
    def rmse(delta):
        return float(np.sqrt(np.mean(np.square(delta).sum(1))))

    scope = "MIT PIV 平均速度 · Re 10,000 · AI 外推，展向周期和出口缓冲层使用通用编码"
    stats = {"velocity_rmse_over_u": rmse(error), "wake_velocity_rmse_over_u": rmse(error[wake]),
             "u_rmse_over_u": float(np.sqrt(np.mean(error[:, 0] ** 2))),
             "v_rmse_over_u": float(np.sqrt(np.mean(error[:, 1] ** 2))),
             "cpu_ms": round(milliseconds, 2), "scope": scope, "points": count,
             "source_md5": data["source_md5"], "source": "https://doi.org/10.7910/DVN/4POHU5"}
    view = {"dims": [nx, ny, 1], "origin_m": [x[0] - dx / 2, y[0] - dy / 2, -.0005],
            "spacing_m": [dx, dy, .001], "times_s": [0.], "planar": True,
            "velocity_scale_m_s": speed, "pressure_available": False, "comparison": stats,
            "section_outline_m": vertices.tolist()}
    write_result(args.output / "catalogue-mit-square-piv", "MIT 水槽实验 · 方柱绕流", view, indices,
                 [("current", "AI 平均尾迹预测", ai[None]), ("piv", "MIT PIV 平均速度", reference[None])],
                 reference="piv", detail=scope)
    return stats


def poiseuille_reference(output, samples):
    sys.path.insert(0, str(LIGHTWEIGHT / "scripts/external-accuracy"))
    from poiseuille import analytic_strip_average

    case = read(samples / "planar-poiseuille.json")
    low, high = np.asarray(case["geometry"]["bounds_m"])
    length, height = high - low
    nx, ny = case["grid"]["cells"]
    bc, fluid = case["boundary_conditions"], case["fluid"]
    pressure_drop = bc["inlet_pressure_pa"] - bc["outlet_pressure_pa"]
    gradient = pressure_drop / length
    times = np.linspace(0., 10., 41)
    def profile(time):
        return analytic_strip_average(height, height / ny, time, gradient,
                                      fluid["density_kg_m3"], fluid["kinematic_viscosity_m2_s"])

    for case_id, title, width in [("planar-channel", "二维 MAC · 平板 Poiseuille", nx),
                                  ("poiseuille-1d", "一维平板 Poiseuille", 1)]:
        cells = width * ny
        x = length * (np.arange(width) + .5) / width
        pressure = bc["outlet_pressure_pa"] + gradient * (length - x)
        view = {"dims": [width, ny, 1], "origin_m": [*low, 0.], "spacing_m": [length / width, height / ny, .001],
                "times_s": [0.], "planar": True, "velocity_scale_m_s": 1., "pressure_label": "Pa"}
        def values(speed):
            return np.column_stack((np.repeat(speed, width), np.zeros((cells, 2)), np.tile(pressure, ny)))

        write_result(output / ("catalogue-" + case_id), title, view, np.arange(cells),
                     [("analytic", "Poiseuille 解析解", values(profile(np.inf))[None])],
                     detail="稳态解析解 · 压差 0.05 Pa · 当前 AI 无压差输入")
        startup = np.stack([values(profile(time) if time else np.zeros(ny)) for time in times])
        write_result(output / ("catalogue-" + case_id + "-startup"), title, {**view, "times_s": times}, np.arange(cells),
                     [("analytic", "Poiseuille 启动解析解", startup)],
                     detail="启动解析解 · 0–10 s · 压差 0.05 Pa · 当前 AI 无压差输入")


def windsor_comparison(args, model, sessions):
    prepared, reference = args.windsor
    metadata = next(case for case in read(reference / "cases.json") if case["case"] == "windsor")
    cut = next(cut for cut in metadata["cuts"] if cut["name"] == "underbody")
    rows = slice(cut["begin"], cut["end"])
    with np.load(reference / "windsor.npz") as data:
        output, milliseconds = predict(model, sessions, prepared, (data["xyz"][rows], data["wall"][rows]))
        truth = data["truth"][0, rows]
    nx, ny = cut["shape"][::-1]
    left, right, bottom, top = cut["extent"]
    dx, dy = (right - left) / (nx - 1), (top - bottom) / (ny - 1)
    view = {"dims": [nx, ny, 1], "origin_m": [left - dx / 2, bottom - dy / 2, 0.],
            "spacing_m": [dx, dy, .001], "times_s": [0.], "planar": True,
            "velocity_scale_m_s": 40., "pressure_label": "Cp"}
    order = [0, 2, 1, 3]
    return publish(args.output, "windsor-underbody", "Windsor · Flow360 车底切面", view, cut["wet"],
                   output[:, order], truth[:, order], "Flow360 SST 参考", milliseconds,
                   "已见几何诊断 · Flow360 半域 40 m/s · 切面内速度")


def ahmed_comparison(args, model, sessions):
    import pyvista as pv

    reader = pv.OpenFOAMReader(str(args.ahmed_case))
    reader.set_active_time_value(reader.time_values[-1])
    volume = reader.read()["internalMesh"]
    lower = np.asarray(volume.bounds[::2])
    upper = np.asarray(volume.bounds[1::2])
    dims = np.array([64, 16, 24])
    spacing = (upper - lower) / dims
    grid = pv.ImageData(dimensions=tuple(dims), spacing=tuple(spacing), origin=tuple(lower + .5 * spacing))
    sampled = grid.sample(volume)
    indices = np.flatnonzero(sampled["vtkValidPointMask"])
    speed = 40.
    surface = args.ahmed_case.parent / "constant/triSurface/ahmed.stl"
    truth = np.column_stack((sampled["U"][indices] / speed, sampled["p"][indices] / (.5 * speed**2))).astype("f4")
    view = {"dims": dims.tolist(), "origin_m": lower.tolist(), "spacing_m": spacing.tolist(),
            "times_s": [0.], "velocity_scale_m_s": speed, "pressure_label": "Cp"}
    reference = args.report.parent / "ahmed35-center-reference"
    write_result(reference, "Ahmed 35°", view, indices, [("openfoam", "OpenFOAM", truth[None])],
                 reference="openfoam", surface=surface)
    features = prepare_steady(reference, None, 42, [1, 0, 0], model.grid)
    bounds = pv.read(surface).bounds
    length = bounds[1] - bounds[0]
    features["condition"] = condition(speed, upper - lower, True, [1, 2, 4, 4, 3, 4], speed * length / 1.5e-5)
    file = args.report.parent / "ahmed35.npz"
    np.savez_compressed(file, **features)
    field, milliseconds = predict(model, sessions, file)
    return publish(args.output, "ahmed35", "Ahmed 35° · OpenFOAM 对照", view, indices, field, truth,
                   "OpenFOAM SST 参考", milliseconds, "40 m/s · 地板无滑移 · 对称边界使用通用编码", surface)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "bundle", "prepared", "archive_root", "output", "report"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--windsor", nargs=2, type=Path, metavar=("PREPARED", "REFERENCE"))
    parser.add_argument("--ahmed-case", type=Path)
    parser.add_argument("--mit-square-only", action="store_true", help="Evaluate only the MIT square PIV benchmark")
    args = parser.parse_args()
    torch.set_num_threads(2)
    bundle = read(args.bundle / "bundle.json")
    if file_digest(args.checkpoint) != bundle["checkpoint_sha256"] or bundle["feedback"] != "candidate":
        raise ValueError("Checkpoint and released graphs differ")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sessions = []
    for graph in ("step", "query"):
        file = args.bundle / (graph + ".onnx")
        if file_digest(file) != bundle[graph + "_sha256"]:
            raise ValueError("Unexpected graph " + graph)
        sessions.append(ort.InferenceSession(str(file), options, providers=["CPUExecutionProvider"]))
    model = load(args.checkpoint, "cpu")
    samples = LIGHTWEIGHT / "web/samples"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.mit_square_only:
        stats = mit_square_comparison(args, model, sessions)
        hashes = {key: bundle[key] for key in ("checkpoint_sha256", "step_sha256", "query_sha256")}
        args.report.write_text(json.dumps({**hashes, "backend": "ONNX Runtime CPU", "cases": {"mit-square-piv": stats}},
                                          ensure_ascii=False, indent=2) + "\n")
        print(stats, flush=True)
        return
    score = {}
    poiseuille_reference(args.output, samples)
    for short, title in [("ramp", "二维 35° 折角"), ("square", "二维方柱绕流")]:
        key = "planar-" + short
        archive = read(samples / (key + "-results.json"))
        arrays, view, indices, truth, weights = planar(archive, model.grid)
        file = args.report.parent / (key + ".npz")
        np.savez_compressed(file, **arrays)
        field, milliseconds = predict(model, sessions, file)
        field = np.einsum("npc,p->nc", field.reshape(-1, len(weights), 4), weights)
        field[:, 2] = 0
        scope = "稳态外推 · 同工况 NGSolve 定常解 · 完整流体格"
        if short == "square":
            scope += " · 滑移使用通用边界编码"
        score[key] = publish(args.output, key, title, view, indices, field, truth, "NGSolve 定常参考", milliseconds, scope)
        print(key, score[key], flush=True)
    sources = {item["name"]: item for item in read(args.prepared / "sources.json")}
    for key, original, prepared, scope in [
        ("aerozoo-0509", "aerozoo-lattice22-0509", "train", "训练几何复测 · OpenFOAM"),
        ("aerozoo-1382", "aerozoo-lattice22-1382", "train", "训练几何复测 · OpenFOAM"),
        ("block", "block-flow360-trained", "test", "Flow360 对照 · 滑移与周期使用通用边界编码"),
    ]:
        folder = args.archive_root / original
        manifest = read(folder / "result.json")
        view = manifest["view"]
        indices = np.fromfile(folder / "wet-indices.u32", "<u4")
        truth = np.fromfile(folder / (manifest["reference"] + ".f32"), "<f4").reshape(-1, 4)
        direction = sources[prepared + "-" + original]["declared_inlet_direction"]
        arrays = prepare_steady(folder, None, 42, direction, model.grid)
        if key == "block":
            arrays["condition"] = condition(arrays["speed"], arrays["span"], True, [1, 2, 4, 4, 4, 4], 1.2)
        np.testing.assert_array_equal(arrays["archive_rows"], np.arange(len(indices)))
        file = args.report.parent / (key + ".npz")
        np.savez_compressed(file, **arrays)
        field, milliseconds = predict(model, sessions, file)
        field[:, :3] = field[:, :3] @ arrays["frame"]
        surface = folder / "surface.stl" if manifest.get("surface") else None
        reference = "OpenFOAM 参考" if prepared == "train" else "Flow360 参考"
        score[key] = publish(args.output, key, manifest["name"], view, indices, field, truth, reference, milliseconds, scope, surface)
        print(key, score[key], flush=True)
    if args.windsor:
        score["windsor-underbody"] = windsor_comparison(args, model, sessions)
        print("windsor-underbody", score["windsor-underbody"], flush=True)
    if args.ahmed_case:
        score["ahmed35"] = ahmed_comparison(args, model, sessions)
        print("ahmed35", score["ahmed35"], flush=True)
    hashes = {key: bundle[key] for key in ("checkpoint_sha256", "step_sha256", "query_sha256")}
    args.report.write_text(json.dumps({**hashes, "backend": "ONNX Runtime CPU", "cases": score},
                                      ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

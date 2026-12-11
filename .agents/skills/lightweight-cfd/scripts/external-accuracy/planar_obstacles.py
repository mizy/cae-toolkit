"""@entry Record native XY obstacle runs and package their FEM field comparison."""

import argparse
import base64
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from planar_fem import RUNS
from planar_pressure import FRAME_KEYS, packed_field, read, write

SAMPLES = Path(__file__).resolve().parents[2] / "web/samples"
BACKFLOW = -.02  # normalized by the specified inlet velocity


def run_native(binary, name, out):
    out.mkdir(parents=True, exist_ok=False)
    steps, stride, window, limit, _ = RUNS[name]
    policy = read(SAMPLES / "planar-poiseuille-steady.json")
    policy.update(window_steps=window, sample_stride_steps=stride, max_steps=limit)
    write(out / "policy.json", policy)
    for mode, args in (
        ("startup", ["--steps", str(steps), "--sample-stride", str(stride)]),
        ("steady", ["--steady", out / "policy.json"]),
    ):
        start = time.monotonic()
        with (out / f"{mode}.jsonl").open("w") as data, (out / f"{mode}.log").open("w") as log:
            try:
                result = subprocess.run([binary, "--case", SAMPLES / f"planar-{name}.json", *args],
                                        stdout=data, stderr=log, timeout=60)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        write(out / f"{mode}-timing.json", {"exit_code": code, "wall_s": time.monotonic() - start})
        if code:
            raise RuntimeError(f"native {mode} exited {code}; see {out / f'{mode}.log'}")


def accepted(path, steps, timing):
    fields = [json.loads(line) for line in path.open()]
    if timing["exit_code"] or not fields or (steps is not None and [f["step"] for f in fields] != steps):
        raise ValueError(f"incomplete native output: {path}")
    first = fields[0]
    frames = []
    for field in fields:
        values = np.asarray(field["cell_field"])
        if (field["format"] != "lightweight-cfd-planar-field-v1"
                or any(field[k] != first[k] for k in ("case", "grid", "device", "solver_revision"))
                or abs(field["time_s"] - field["step"] * field["case"]["time_step_s"]) > 1e-10
                or values.shape != (field["grid"]["fluid_cells"], 3) or not np.isfinite(values).all()
                or not 0 <= field["peak"]["max_abs_divergence_s_inv"] <= field["divergence_tolerance_s_inv"]
                or not 0 <= field["peak"]["momentum_transport_number"] <= 1):
            raise ValueError(f"invalid native sample at step {field['step']}: {path}")
        frames.append({**{k: field[k] for k in FRAME_KEYS}, "values": values})
    return first, frames


def metrics(actual, expected, area, downstream, velocity, rho):
    scale = np.array([velocity, velocity, .5 * rho * velocity ** 2])
    error = np.sqrt(np.average((actual - expected) ** 2, weights=area, axis=0))
    a = (actual[:, 0] < BACKFLOW * velocity) & downstream
    b = (expected[:, 0] < BACKFLOW * velocity) & downstream
    union = area[a | b].sum()
    return dict(rmse=error.tolist(), normalized_rmse_pct=(100 * error / scale).tolist(),
                backflow_mac_m2=float(area[a].sum()), backflow_fem_m2=float(area[b].sum()),
                backflow_iou=float(area[a & b].sum() / union) if union else None)


def record(frame, ref):
    values = frame["values"]
    return {**{k: frame[k] for k in FRAME_KEYS}, "field_f32_base64": packed_field(values),
            **({"reference_f32_base64": packed_field(ref)} if ref is not None else {})}


def pack(name, out, output):
    steps, stride, _, _, _ = RUNS[name]
    expected_steps = list(range(0, steps + 1, stride))
    startup_timing, steady_timing = (read(out / f"{mode}-timing.json") for mode in ("startup", "steady"))
    start, frames = accepted(out / "startup.jsonl", expected_steps, startup_timing)
    end, [steady] = accepted(out / "steady.jsonl", None, steady_timing)
    case = start["case"]
    if any(start[k] != end[k] for k in ("case", "grid", "device", "solver_revision")):
        raise ValueError("startup and steady used different case, grid or solver")
    if end["steady"]["status"] not in ("settled", "budget_exhausted"):
        raise ValueError("expected a terminal steady assessment")
    if end["steady"]["status"] == "budget_exhausted" and end["step"] != end["steady"]["policy"]["max_steps"]:
        raise ValueError("steady field stopped before its recorded budget")
    fem, coarse = [np.load(out / f"fem-{level}.npz") for level in ("fine", "coarse")]
    reference, coarse_meta = [json.loads(f["metadata"].item()) for f in (fem, coarse)]
    # FEM does not use the MAC projection acceptance tolerance.
    tolerance = "max_fractional_volume_imbalance_per_step"
    reference_case = {key:value for key,value in case.items() if key != tolerance}
    for meta in (reference, coarse_meta):
        if ({key:value for key,value in meta["case"].items() if key != tolerance} != reference_case
                or meta["startup_steps"] != expected_steps):
            raise ValueError("FEM and MAC physics or sample times differ")
    support = fem["support"]
    leaves = start["grid"]["cells"]
    x, y = start["grid"]["cell_edges_m"]
    expected_bounds = [[[a,c],[b,d]] for c,d in zip(y, y[1:]) for a,b in zip(x, x[1:])]
    if [c["bounds_m"] for c in leaves] != expected_bounds:
        raise ValueError("expected Cartesian cells ordered from left to right, bottom to top")
    cells = sorted((cell for cell in leaves if cell["value_index"] is not None),
                   key=lambda c: c["value_index"])
    if not np.array_equal(support, coarse["support"]) or not np.array_equal(
        support, [c["value_index"] for c in cells if c["fluid_fraction"] == 1.],
    ):
        raise ValueError("FEM and MAC comparison support does not match")
    bounds = np.array([cells[i]["bounds_m"] for i in support])
    area = np.diff(bounds, axis=1).prod(axis=2).ravel()
    solid, = case["geometry"]["solids"]
    if name == "ramp":
        floor = sorted(p for p in solid if p[1] > case["geometry"]["bounds_m"][0][1])
        downstream_x = next(a[0] for a,b in zip(floor, floor[1:]) if b[1] < a[1])
    else:
        downstream_x = max(p[0] for p in solid)
    downstream = bounds.mean(1)[:, 0] >= downstream_x
    velocity = case["boundary_conditions"]["inlet_speed_m_s"]
    rho = case["fluid"]["density_kg_m3"]
    refs = fem["startup"]
    if refs.shape != (len(frames), len(support), 3) or not np.isfinite(refs).all():
        raise ValueError("missing finite FEM samples")
    trajectory = [record(f, p) for f, p in zip(frames, refs, strict=True)]
    stats = [metrics(f["values"][support], p, area, downstream, velocity, rho)
             for f, p in zip(frames, refs, strict=True)]
    sensitivity = [metrics(a, b, area, downstream, velocity, rho)
                   for a, b in zip(coarse["startup"], refs, strict=True)]
    sensitivity_steady = metrics(coarse["steady"], fem["steady"], area, downstream, velocity, rho)
    settled = end["steady"]["status"] == "settled"
    steady_stats = metrics(steady["values"][support], fem["steady"], area, downstream, velocity, rho) if settled else None
    metadata = {"fine": reference, "coarse": coarse_meta,
                "startup_sensitivity": sensitivity, "steady_sensitivity": sensitivity_steady}
    for meta in (reference, coarse_meta):
        del meta["case"], meta["startup_steps"]
    blob = gzip.compress(json.dumps(trajectory[:-1], separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    steady_record = {**record(steady, fem["steady"]), "steady": end["steady"], "wall_s": steady_timing["wall_s"]}
    write(output, {
        "format": "lightweight-cfd-planar-obstacle-v1", "case_id": name, "case": case,
        "policy": end["steady"]["policy"], "reference": metadata,
        "layout": [cell["value_index"] for cell in leaves],
        "cell_edges_m": [x,y], "reference_support": support.tolist(),
        "backflow_start_x_m": downstream_x, "backflow_threshold_u_over_inlet": BACKFLOW,
        "frames": {"startup": {**trajectory[-1], "wall_s": startup_timing["wall_s"]}, "steady": steady_record},
        "startup_replay": {"frame_count": len(frames), "stride_steps": stride,
                           "gzip_base64": base64.b64encode(blob).decode("ascii")},
    })
    write(out / "report.json", {
        "case": case, "reference": metadata, "support_cells": len(support), "support_area_m2": float(area.sum()),
        "backflow_start_x_m": downstream_x, "backflow_threshold_u_over_inlet": BACKFLOW,
        "startup": {**startup_timing, "frames": [{"step": f["step"], "time_s": f["time_s"], **m}
                                                for f, m in zip(frames, stats, strict=True)]},
        "steady": {**steady_timing, "monitor": end["steady"], "metrics": steady_stats},
        "mac_grid": case["grid"]["cells"], "mac_revision": end["solver_revision"], "mac_device": end["device"],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=RUNS)
    parser.add_argument("directory", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--binary", type=Path, help="record native fields into a new directory")
    action.add_argument("--archive", type=Path, help="package existing native and FEM results")
    args = parser.parse_args()
    if args.binary:
        run_native(args.binary.resolve(strict=True), args.case, args.directory)
    else:
        pack(args.case, args.directory, args.archive)


if __name__ == "__main__":
    main()

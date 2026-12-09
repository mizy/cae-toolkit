"""@entry Compare three static MAC grids with one binary on common fluid sample points."""
import argparse
from bisect import bisect_right
import hashlib
import json
from math import isfinite, prod, sqrt
from pathlib import Path
import struct
import subprocess
import time


def f32(x):
    return struct.unpack("=f", struct.pack("=f", x))[0]


def mid(a, b):
    return f32(a + f32(f32(b - a) * 0.5))


def validate_pair(configs):
    coarse, local, fine = configs
    physical = lambda c: {k: v for k, v in c.items() if k not in {"cell_edges_m", "max_cells"}}
    if not physical(coarse) == physical(local) == physical(fine):
        raise ValueError("medium, boundaries, step and divergence tolerance must match")
    if coarse["cell_edges_m"] != local["cell_edges_m"]:
        raise ValueError("coarse and local cases must share every parent face")
    for e, refined in zip(coarse["cell_edges_m"], fine["cell_edges_m"], strict=True):
        e = list(map(f32, e))
        target = [x for a, b in zip(e, e[1:]) for x in (a, mid(a, b))] + [e[-1]]
        got = list(map(f32, refined))
        if len(got) != len(target) or any(abs(a-b) > 2e-7 * max(1, abs(b)) for a, b in zip(got, target)):
            raise ValueError("the fine reference must bisect the same physical parents")


def run_one(args, label, case_path):
    field_path = args.output / (label + ".field.json")
    log_path = args.output / (label + ".log")
    tick = time.monotonic()
    try:
        with field_path.open("x") as out, log_path.open("x") as err:
            result = subprocess.run([args.binary, "--local-mac", args.stl, case_path, "--steps", str(args.steps)],
                                    stdout=out, stderr=err, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return None, {"status": "timeout", "external_wall_s": time.monotonic()-tick,
                      "log": str(log_path)}
    elapsed = time.monotonic()-tick
    log = log_path.read_text().splitlines()
    timing = next((json.loads(line) for line in reversed(log) if line.startswith("{")), None)
    meta = {"external_wall_s": elapsed, "timing": timing, "log": str(log_path), "exit_code": result.returncode}
    data = json.loads(field_path.read_text()) if field_path.stat().st_size else None
    meta["step"] = data.get("step") if data else None
    if result.returncode or not data or data["step"] != args.steps:
        return None, {**meta, "status": "rejected", "last_message": log[-1] if log else None}
    if (not all(isfinite(v) for v in data["peak"].values())
            or data["peak"]["max_abs_divergence_s_inv"] > data["divergence_tolerance_s_inv"]
            or data["peak"]["momentum_transport_number"] > 1):
        return None, {**meta, "status": "invalid numerical diagnostics"}
    meta["status"] = "accepted"
    mesh = data["mesh"]
    meta.update({k: data[k] for k in ("time_s", "solver_revision", "device", "peak", "allocated_buffer_bytes",
                                     "projection_iterations_dispatched", "check_readbacks", "inlet_flux_m3_s",
                                     "outlet_flux_m3_s", "divergence_tolerance_s_inv")})
    meta.update({k: mesh[k] for k in ("leaf_cells", "fluid_cells", "interface_coarse_sides",
                                     "maximum_interface_area_relative_error", "sealed_fluid_volume_m3")})
    inlet = data["inlet_flux_m3_s"]
    meta["port_imbalance_relative"] = abs(inlet-data["outlet_flux_m3_s"]) / abs(inlet) if inlet else None
    meta["section_pressure_drop_pa"] = (data["inlet_pressure_area_integral_pa_m2"]/mesh["inlet_open_area_m2"]
                                        - data["outlet_pressure_area_integral_pa_m2"]/mesh["outlet_open_area_m2"])
    return data, meta


def center(leaf):
    lo, hi = leaf["bounds_m"]
    return tuple((a+b)*0.5 for a, b in zip(lo, hi))


def lookup(data):
    edges = data["case"]["cell_edges_m"]

    def parent(point):
        return tuple(bisect_right(e, x)-1 for e, x in zip(edges, point))

    index = {}
    for leaf in data["leaves"]:
        index.setdefault(parent(center(leaf)), []).append(leaf)

    def value(point):
        for leaf in index.get(parent(point), ()):
            lo, hi = leaf["bounds_m"]
            if all(a <= x < b for a, x, b in zip(lo, point, hi)):
                cell = leaf["value_index"]
                if cell is not None and leaf["fluid_fraction"] >= 1-1e-6:
                    return data["cell_field"][cell]
                break
        return None

    return value


def compare(snapshots):
    coarse, local, fine = snapshots
    a_sample, b_sample = map(lookup, (coarse, local))
    body_lo, body_hi = fine["mesh"]["cut"]["bounds_m"]
    bins = {k: [] for k in ("all", "near_wake", "outside_fine_box")}
    box_lo, box_hi = local["mesh"]["fine_box_m"]
    for leaf in fine["leaves"]:
        if leaf["fluid_fraction"] < 1-1e-6 or leaf["value_index"] is None:
            continue
        point = center(leaf)
        a, b = a_sample(point), b_sample(point)
        if a is None or b is None:
            continue
        ref = fine["cell_field"][leaf["value_index"]]
        lo, hi = leaf["bounds_m"]
        volume = prod(b-a for a, b in zip(lo, hi))
        entry = volume, a, b, ref
        bins["all"].append(entry)
        if not all(a <= v < b for a, v, b in zip(box_lo, point, box_hi)):
            bins["outside_fine_box"].append(entry)
        x, y, z = point
        if (body_hi[0] <= x <= body_hi[0]+0.75*(body_hi[0]-body_lo[0])
                and y <= body_hi[1]+0.25*(body_hi[1]-body_lo[1]) and body_lo[2] <= z <= body_hi[2]):
            bins["near_wake"].append(entry)

    def summarize(rows):
        volume = sum(row[0] for row in rows)
        entry = {"samples": len(rows), "sample_volume_m3": volume}
        if not volume:
            return entry
        for label, column in [("coarse", 1), ("local", 2)]:
            rms = [sqrt(sum(row[0]*(row[column][i]-row[3][i])**2 for row in rows)/volume) for i in range(4)]
            entry[label+"_rms"] = dict(zip(("u_m_s", "v_m_s", "w_m_s", "pressure_pa"), rms))
        return entry

    return {"method": "piecewise-constant sampling at the same full-fluid reference cell centers, volume weighted",
            "bins": {name: summarize(rows) for name, rows in bins.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("stl", type=Path)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("fine", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--timeout", type=float, default=60)
    args = parser.parse_args()
    if args.steps <= 0 or not 0 < args.timeout <= 300:
        parser.error("the run needs a positive step count and a deadline up to 300 seconds")
    cases = args.coarse, args.local, args.fine
    validate_pair([json.loads(path.read_text()) for path in cases])
    args.output.mkdir()
    snapshots = []
    report = {"binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
              "stl_sha256": hashlib.sha256(args.stl.read_bytes()).hexdigest(), "steps": args.steps, "runs": {}}
    for label, path in zip(("coarse", "local", "fine"), cases):
        data, stats = run_one(args, label, path)
        snapshots.append(data)
        report["runs"][label] = stats
        print(label, stats["status"], f"{stats['external_wall_s']:.3f} s", flush=True)
    accepted = all(snapshots)
    if accepted:
        if len({d["solver_revision"] for d in snapshots}) != 1:
            raise ValueError("mixed solver revision across runs")
        report["comparison"] = compare(snapshots)
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2)+"\n")
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())

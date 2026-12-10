"""@entry Compare native XY pressure-channel output to the Poiseuille solution."""

import argparse
import base64
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from poiseuille import analytic_strip_average

STARTUP_STEPS = 4000
STARTUP_STRIDE = 100
FRAME_KEYS = ("step", "time_s", "peak", "device", "solver_revision",
              "inlet_flux_m2_s", "outlet_flux_m2_s", "divergence_tolerance_s_inv")


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run_native(solver, directory):
    samples = Path(__file__).resolve().parents[2] / "web/samples"
    directory.mkdir(parents=True, exist_ok=False)
    setup = samples / "planar-poiseuille.json"
    policy = samples / "planar-poiseuille-steady.json"
    for mode, args in (
        ("startup", ["--steps", str(STARTUP_STEPS), "--sample-stride", str(STARTUP_STRIDE)]),
        ("steady", ["--steady", policy]),
    ):
        started = time.monotonic()
        output = directory / ("startup-frames.jsonl" if mode == "startup" else "steady.json")
        with output.open("w") as field, (directory / f"{mode}.log").open("w") as log:
            result = subprocess.run([solver, "--case", setup, *args, "--face-fields"],
                                    stdout=field, stderr=log, timeout=180)
        write(directory / f"{mode}-timing.json", {
            "exit_code": result.returncode, "wall_s": time.monotonic() - started,
        })
        if result.returncode:
            raise RuntimeError(f"native {mode} failed; see {directory / f'{mode}.log'}")
        if mode == "startup":
            terminal = ""
            with output.open() as fields:
                for line in fields:
                    terminal = line
            if not terminal:
                raise ValueError("the solver produced no startup frames")
            (directory / "startup.json").write_text(terminal)


def packed_field(values):
    return base64.b64encode(values.astype("<f4").tobytes()).decode("ascii")


def pack_startup(path, final):
    frames = []
    baseline = None
    pressure_change = 0.
    shape = (len(final["cell_field"]), 3)
    field = None
    with path.open() as source:
        for i, line in enumerate(source):
            field = json.loads(line)
            values = np.asarray(field["cell_field"])
            step = i * STARTUP_STRIDE
            limit = field["divergence_tolerance_s_inv"]
            if (field["format"] != final["format"] or field["case"] != final["case"]
                    or field["grid"]["cell_edges_m"] != final["grid"]["cell_edges_m"]
                    or field["solver_revision"] != final["solver_revision"] or field["device"] != final["device"]
                    or field["step"] != step or abs(field["time_s"] - step * field["case"]["time_step_s"]) > 1e-10
                    or values.shape != shape or not np.isfinite(values).all()
                    or not 0 <= field["peak"]["max_abs_divergence_s_inv"] <= limit
                    or not 0 <= field["peak"]["momentum_transport_number"] <= 1):
                raise ValueError(f"invalid startup sample at step {step}")
            if baseline is None:
                baseline = values[:, 2].copy()
            pressure_change = max(pressure_change, float(np.max(abs(values[:, 2] - baseline))))
            # The endpoint already appears in the archive's terminal field.
            if step < STARTUP_STEPS:
                frames.append({**{key: field[key] for key in FRAME_KEYS}, "field_f32_base64": packed_field(values)})
    if len(frames) != STARTUP_STEPS // STARTUP_STRIDE or field != final:
        raise ValueError("startup samples do not cover the complete accepted run")
    blob = gzip.compress(json.dumps(frames, separators=(",", ":"), allow_nan=False).encode(), mtime=0)
    return {"frame_count": len(frames) + 1, "stride_steps": STARTUP_STRIDE,
            "max_pressure_change_from_start_pa": pressure_change,
            "gzip_base64": base64.b64encode(blob).decode("ascii")}


def compare(field, timing, steady):
    if timing["exit_code"] or field["format"] != "lightweight-cfd-planar-field-v1":
        raise ValueError("expected a completed native planar field")
    if steady and field["steady"]["status"] != "settled":
        raise ValueError("the planar run did not meet its steady monitoring criteria")
    if not steady and abs(field["time_s"] - 10.) > 1e-5:
        raise ValueError("the nonsteady field did not reach 10 s")
    case, grid = field["case"], field["grid"]
    x, y = (np.asarray(axis) for axis in grid["cell_edges_m"])
    dx, dy = np.diff(x), np.diff(y)
    nx, ny = len(dx), len(dy)
    height, length = y[-1] - y[0], x[-1] - x[0]
    if not np.allclose(dy, height / ny, rtol=1e-5, atol=1e-8):
        raise ValueError("expected a uniform wall-normal grid")
    for index, cell in enumerate(grid["cells"]):
        j, i = divmod(index, nx)
        if (cell["value_index"] != index or cell["fluid_fraction"] != 1.
                or cell["bounds_m"] != [[x[i], y[j]], [x[i+1], y[j+1]]]):
            raise ValueError("unexpected pressure-channel cell layout")
    bc, medium = case["boundary_conditions"], case["fluid"]
    span_pressure = bc["inlet_pressure_pa"] - bc["outlet_pressure_pa"]
    u = analytic_strip_average(height, height / ny, np.inf if steady else field["time_s"],
                               span_pressure / length, medium["density_kg_m3"],
                               medium["kinematic_viscosity_m2_s"])
    pressure = bc["outlet_pressure_pa"] + span_pressure * (x[-1] - (x[1:] + x[:-1]) / 2) / length
    values = np.asarray(field["cell_field"]).reshape(ny, nx, 3)
    areas = dy[:, None] * dx[None, :]
    volume = np.sum(areas)
    faces = np.asarray(field["face_field"])
    if not np.isfinite(values).all() or not np.isfinite(faces).all():
        raise ValueError("nonfinite planar velocity, pressure or face flux")

    net_flux = np.zeros(nx * ny)
    sections = np.zeros(len(x))
    for geometry, (_, flux, _) in zip(grid["faces"], faces, strict=True):
        a, b = geometry["negative_cell"], geometry["positive_cell"]
        if a is not None:
            net_flux[a] += flux
        if b is not None:
            net_flux[b] -= flux
        if geometry["axis"] == 0:
            pos = int(np.searchsorted(x, geometry["open_center_m"][0]))
            if pos >= len(x) or abs(x[pos] - geometry["open_center_m"][0]) > 1e-7:
                raise ValueError("unexpected streamwise face position")
            sections[pos] += flux
    divergence = np.max(np.abs(net_flux.reshape(ny,nx) / areas))
    limit = field["divergence_tolerance_s_inv"]
    if divergence > limit + 1e-5 or field["peak"]["max_abs_divergence_s_inv"] > limit:
        raise ValueError("shared-face flux exceeds the recorded divergence tolerance")

    flow = float(u @ dy)
    units = {
        "u_relative_l2_pct": float(100 * np.sqrt(np.sum((values[:,:,0] - u[:,None])**2 * areas) / np.sum(u[:,None]**2 * areas))),
        "u_max_abs_error_m_s": float(np.max(np.abs(values[:,:,0] - u[:,None]))),
        "v_max_abs_m_s": float(np.max(np.abs(values[:,:,1]))),
        "pressure_rms_pa": float(np.sqrt(np.sum((values[:,:,2] - pressure[None,:])**2 * areas) / volume)),
        "pressure_rms_over_drop_pct": float(100 * np.sqrt(np.sum((values[:,:,2] - pressure[None,:])**2 * areas) / volume) / abs(span_pressure)),
        "flow_exact_m2_s": flow,
        "flow_inlet_relative_error_pct": float(100 * (sections[0] / flow - 1)),
        "flow_outlet_relative_error_pct": float(100 * (sections[-1] / flow - 1)),
        "flow_sections_max_relative_error_pct": float(100 * np.max(abs(sections - flow)) / abs(flow)),
        "flow_sections_max_drift_pct": float(100 * np.max(abs(sections - sections[0])) / abs(flow)),
        "recomputed_peak_final_divergence_s_inv": float(divergence),
    }
    summary = {key: field[key] for key in FRAME_KEYS}
    summary.update(grid=[nx,ny], wall_s=timing["wall_s"], metrics=units)
    if steady:
        summary["steady"] = field["steady"]
    frame = {**summary, "field_f32_base64":packed_field(values)}
    return summary, frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory with startup/steady JSON fields and their timing files")
    parser.add_argument("--binary", type=Path, help="run both cases into a new directory before comparing")
    parser.add_argument("--workbench-output", type=Path, help="workbench JSON path, defaults beside the report")
    args = parser.parse_args()
    out = args.directory
    if args.binary:
        run_native(args.binary.resolve(strict=True), out)
    reports, frames = {}, {}
    startup = read(out / "startup.json")
    for mode in ("startup", "steady"):
        field = read(out / f"{mode}.json")
        reports[mode], frames[mode] = compare(field, read(out / f"{mode}-timing.json"), mode == "steady")
    if startup["case"] != read(out / "steady.json")["case"]:
        raise ValueError("startup and steady stages used different setups")
    case = read(out / "steady.json")["case"]
    archive = {"format":"lightweight-cfd-planar-poiseuille-v1", "case":case, "frames":frames}
    replay_path = out / "startup-frames.jsonl"
    if replay_path.is_file():
        replay = pack_startup(replay_path, startup)
        archive["startup_replay"] = replay
        reports["startup"]["replay"] = {key: value for key, value in replay.items() if key != "gzip_base64"}
    write(out / "report.json", {"case":case, "runs":reports})
    write(args.workbench_output or out / "workbench.json", archive)
    lines = [
        "# 二维 MAC · 平板 Poiseuille 精度基准",
        "",
        "与一维基准使用相同的 0.96 × 0.40 m 双平板、入口表压 0.05 Pa、出口表压 0 Pa、无滑移壁和静止初值。",
        "二维 MAC 在整个 XY 网格上求解。解析解在各网格条带取平均，按格面积统计全场速度和压力误差。压力 RMS 以入口至出口压差归一化。",
        "",
        "| 模式 | 物理时间 | 全场 U 相对 L₂ | 压力 RMS / 压差 | 最大横向速度 | 进／出口流量误差 | 求解墙钟 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, r in reports.items():
        m = r["metrics"]
        label = "非稳态" if mode == "startup" else "稳态"
        lines.append(f"| {label} | {r['time_s']:.3g} s | {m['u_relative_l2_pct']:.5g}% | {m['pressure_rms_over_drop_pct']:.5g}% | "
                     f"{m['v_max_abs_m_s']:.5g} m/s | {m['flow_inlet_relative_error_pct']:+.5g}% / {m['flow_outlet_relative_error_pct']:+.5g}% | {r['wall_s']:.2f} s |")
    r = reports["steady"]
    g = r["steady"]
    if "startup_replay" in archive:
        lines += ["", f"非稳态存档共 {replay['frame_count']} 帧，每 {replay['stride_steps']} 步采样一次。",
                  f"全程表压相对初始场的最大变化为 {replay['max_pressure_change_from_start_pa']:.6g} Pa。"]
    lines += ["", f"稳态每 {g['policy']['sample_stride_steps']} 步采样一次，并在连续 {g['passing_streak']} 个窗口满足全场和流量变化限值后停止。",
              f"求解器版本 `{r['solver_revision']}`。逐格复算了接受的 MAC 面通量和最终散度，原始数据与完整误差保存在同目录。"]
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

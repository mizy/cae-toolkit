"""@entry Run and report a matched 1D, 2D and 3D CFD accuracy suite."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / path) for path in ("external-accuracy", "vof")]
import dfg_re20 as dfg
import poiseuille as plane
from compare_marin import compare as compare_marin

SAMPLES = ROOT / "web/samples"
POISEUILLE_STEPS = 4000
POISEUILLE_SAMPLE_STRIDE = 100
PLANAR_STEPS = 4800
MARIN_STEPS = 1250
MARIN_SHA256 = "8126f8c8f6effb9e8bfb245a2d098186e9ebee2ef6e75fcb1b3166af17883d8c"
LIMIT_S = 240
CASES = {
    "poiseuille": (
        1, "平板 Poiseuille", "静止起步 · 压差 0.05 Pa · 基准帧 10 s",
        "速度只沿壁法向变化。使用生产 MAC 的一维不变流路径，比较相同网格条带的解析平均值。",
    ),
    "poiseuille-steady": (
        1, "稳态平板 Poiseuille", "静止起步 · 固定压差 · 通过稳态判定后取场",
        "在与启动案例相同的平板和边界条件下推进，检查速度场、压力和流量的变化，再对照稳态抛物线的网格条带平均值。",
    ),
    "dfg": (
        2, "DFG 2D-1 · 圆柱绕流", "不可压层流，Re = 20，抛物线入口，稳态。",
        "二维物理工况通过周期展向 MAC 运行。圆柱为整格体素，出口为定压。"
        "基准采用自然出流条件。公开参考页提供标量，中心线图仅显示求解结果。",
    ),
    "planar-duct": (
        2, "二维 MAC · 平直风道", "真实二维输入，均匀速度入口，无滑移上下壁，比较 t = 3.6 s 的内部充分发展段。",
        "与定流量充分发展 Poiseuille 解比较流量、压降和速度条带。列出轴向剖面变化以检查所选区间的发展程度。",
    ),
    "marin": (
        3, "SPHERIC 02 · 放水撞挡板", "三维气液自由面，MARIN 水箱，比较首 1 s。",
        "同一探针与实验时刻。P1 表压扣除各自 0.12 s 前基线。"
        "水闸瞬时移除，压力峰值受空间分辨率及压力采样影响。",
    ),
}


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def execute(args, output, errors):
    started = time.perf_counter()
    with output.open("wb") as stdout, errors.open("wb") as stderr:
        with subprocess.Popen(args, stdout=stdout, stderr=stderr, start_new_session=True) as proc:
            try:
                code = proc.wait(timeout=LIMIT_S)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise
    if code:
        raise RuntimeError(f"exit {code}; see {errors}")
    return time.perf_counter() - started


def metric(key, name, unit, value):
    return {"id": key, "label": name, "unit": unit, "value": value}


def trace(key, label, x, y, points):
    return {"id": key, "label": label, "x": x, "y": y, "points": points}


def reference(key, title, kind, url, values, series=None):
    return {"id": key, "title": title, "kind": kind, "url": url, "values": values, "series": series or {}}


def metadata(revision, device, steps, t, grid, wall_s, state, checks):
    return dict(revision=revision, device=device, steps=steps, time_s=t, grid=grid,
                wall_s=wall_s, state=state, check_metrics=checks)


def poiseuille(output, binary, *, steady=False):
    output.mkdir(exist_ok=True)
    case_path, field = output / "case.json", output / "field.vti"
    policy_path, replay_path = output / "policy.json", output / "steady-replay.json"
    if binary:
        write_json(case_path, read_json(SAMPLES / "cfd-benchmarks/poiseuille.json"))
        if steady:
            write_json(policy_path, read_json(SAMPLES / "cfd-benchmarks/poiseuille-steady-policy.json"))
            steady_s = execute([binary, "--steady", case_path, policy_path], replay_path, output / "native.log")
            export_s = execute([binary, "--case", replay_path, "--vti"], field, output / "replay.log")
            timing = {"steady_wall_s": steady_s, "replay_export_wall_s": export_s}
        else:
            wall_s = execute(
                [binary, "--case", case_path, "--steps", str(POISEUILLE_STEPS), "--vti"],
                field, output / "native.log",
            )
            timing = {"wall_s": wall_s}
        write_json(output / "timing.json", timing)
    timing = read_json(output / "timing.json")
    meta, arrays = plane.read_field(field)
    summary, checks = plane.evaluate(meta, arrays), plane.inspect(meta, arrays)
    if steady:
        replay = read_json(replay_path)
        gate = replay["steady"]
        if (replay["steps"] != summary["steps"] or replay["solver_revision"] != summary["solver_revision"]
                or gate["status"] != "settled" or gate["initial_condition"] != "rest"
                or gate["passing_streak"] < gate["policy"]["consecutive_windows"]
                or gate["peak_divergence_s_inv"] > gate["divergence_tolerance_s_inv"]):
            raise ValueError("accepted VTI and a passing steady report are required")
    elif summary["steps"] != POISEUILLE_STEPS:
        raise ValueError("incomplete Poiseuille run")
    nx, ny, nz = meta["grid_cells"]
    case = meta["run"]["case"]
    h = case["cell_size_m"]
    y = (np.arange(ny) + 0.5) * h
    u = arrays["velocity_m_s"][nz // 2, :, nx // 2, 0]
    gradient = (case["inlet_pressure_pa"] - case["outlet_pressure_pa"]) / (nx * h)
    density, viscosity = case["density_kg_m3"], case["kinematic_viscosity_m2_s"]
    dt = case["time_step_s"]

    def analytic(t):
        return plane.analytic_strip_average(ny * h, h, t, gradient, density, viscosity)

    exact = analytic(np.inf if steady else summary["time_s"])
    regime = "steady" if steady else "transient"
    run = metadata(summary["solver_revision"], summary["device"], summary["steps"],
                   summary["time_s"], meta["grid_cells"], timing["steady_wall_s" if steady else "wall_s"],
                   "settled" if steady else "completed", [
                       metric("profile_l2", "速度剖面相对 L₂", "%", 100 * summary[f"{regime}_strip_average_relative_l2"]),
                       metric("max_div", "峰值散度", "s⁻¹", checks["max_abs_div_s_inv"]),
                       metric("flow_drift", "流向通量最大漂移", "%", 100 * checks["max_streamwise_flow_drift_relative"]),
                   ])
    if steady:
        run["steady"] = {key: gate[key] for key in ("policy", "passing_streak", "effective_window_s", "windows_checked")}
        run["replay_export_wall_s"] = timing["replay_export_wall_s"]
    metrics = [
        metric("flow", "单位展宽流量", "m²/s", summary["section_flow_m2_s_per_span"]),
        metric("dp", "风道 ¼ 到 ¾ 位置压降", "Pa", summary["measured_pressure_drop_x_quarter_to_three_quarters_pa"]),
    ]
    series = [trace("u", "流向速度剖面", "距下壁高度 / m", "流向速度 / (m/s)", np.column_stack((y, u)).tolist())]
    url = "https://mfix.netl.doe.gov/doc/vvuq-manual/main/html/fluid/fld-01.html" if steady else "https://doi.org/10.1093/MNRAS/STS015"
    refs = [reference("analytic", "稳态抛物线解析解" if steady else "瞬态解析解", "解析解", url,
                      {"flow": summary[f"{regime}_exact_flow_m2_s_per_span"], "dp": summary["expected_pressure_drop_x_quarter_to_three_quarters_pa"]},
                      {"u": np.column_stack((y, exact)).tolist()})]
    # The browser advances once and compares every sampled step to the same
    # independent strip averages used by the native terminal comparison.
    if not steady:
        refs[0]["startup"] = {
            "dt_s": dt,
            "samples": [
                {"step": step, "u_m_s": (analytic(step * dt) if step else np.zeros(ny)).tolist()}
                for step in range(0, POISEUILLE_STEPS + 1, POISEUILLE_SAMPLE_STRIDE)
            ],
        }
    return run, metrics, series, refs


def cylinder(output, binary):
    output.mkdir(exist_ok=True)
    if binary:
        execute([sys.executable, Path(dfg.__file__), binary, output, "--grid", "10mm"],
                output / "runner.json", output / "runner.log")
    path = output / "10mm"
    data = read_json(path / "summary.json")
    details = data["comparison"]
    if "downstream_centerline_u" not in details:
        details = dfg.inspect(path / "accepted.vtr", read_json(path / "steady-replay.json"))
    flow = details["mass_conservation"]
    run = metadata(data["solver_revision"], data["device"], data["accepted_steps"], data["time_s"],
                   data["grid_cells"], data["native_steady_wall_s"] + data["native_replay_and_export_wall_s"],
                   data["state"], [
                       metric("max_div", "峰值散度", "s⁻¹", data["peak_divergence_s_inv"]),
                       metric("div_limit", "散度门槛", "s⁻¹", data["divergence_tolerance_s_inv"]),
                       metric("flow_mismatch", "进出口流量偏差", "%", 100 * flow["final_inout_flux_mismatch_fraction"]),
                   ])
    values = details["values"]
    metrics = [metric(key, label, unit, values[key]) for key, label, unit in (
        ("cd", "阻力系数 Cd", ""), ("cl", "升力系数 Cl", ""),
        ("dp_pa", "圆柱前后压差", "Pa"), ("wake_length_m", "中线回流长度", "m"),
    )]
    refs = [
        reference("spectral", "FeatFlow 高精度参考解", "独立 CFD", dfg.REFERENCE["featflow_url"], dfg.REFERENCE["spectral"]),
        reference("original", "Schäfer–Turek 原始区间", "独立 CFD", dfg.REFERENCE["schaefer_turek_url"], dfg.REFERENCE["table_3_intervals"]),
    ]
    near_wake = [p for p in details["downstream_centerline_u"] if p[0] <= .30]
    series = [trace("centerline", "圆柱后 0.30 m 中线", "距圆柱后缘 / m", "流向速度 / (m/s)", near_wake)]
    return run, metrics, series, refs


def planar_duct(output, binary):
    output.mkdir(exist_ok=True)
    case_path, field_path = output / "case.json", output / "field.json"
    length, height, speed, density, viscosity, dt = 0.8, 0.08, 0.2, 1., 0.002, 0.00075
    if binary:
        case = {
            "physics": "planar_mac",
            "geometry": {"bounds_m": [[0, 0], [length, height]], "solids": []},
            "grid": {"cells": [160, 16]},
            "boundary_conditions": {
                "inlet_speed_m_s": speed, "inlet_ramp_steps": 160,
                "outlet_pressure_pa": 0., "bottom": "no_slip", "top": "no_slip",
            },
            "fluid": {"density_kg_m3": density, "kinematic_viscosity_m2_s": viscosity},
            "time_step_s": dt, "max_fractional_volume_imbalance_per_step": dt * 0.005,
        }
        write_json(case_path, case)
        wall_s = execute([binary, "--case", case_path, "--steps", str(PLANAR_STEPS), "--face-fields"],
                         field_path, output / "native.log")
        write_json(output / "timing.json", {"wall_s": wall_s})
    data = read_json(field_path)
    grid, peak = data["grid"], data["peak"]
    div_limit = data["divergence_tolerance_s_inv"]
    if (data["format"] != "lightweight-cfd-planar-field-v1" or data["step"] != PLANAR_STEPS
            or not np.isclose(data["time_s"], dt * PLANAR_STEPS, rtol=0, atol=1e-6)
            or peak["max_abs_divergence_s_inv"] > div_limit or peak["momentum_transport_number"] > 1):
        raise ValueError("planar time, projection or transport verification failed")
    cell = np.asarray(data["cell_field"])
    face = np.asarray(data["face_field"])
    if not np.isfinite(cell).all() or not np.isfinite(face).all():
        raise ValueError("nonfinite planar field")
    x_faces, u, widths = [], [], []
    for geom, values in zip(grid["faces"], face, strict=True):
        if geom["axis"] == 0:
            x_faces.append(geom["open_center_m"][0])
            u.append((geom["open_center_m"][1], values[0]))
            widths.append(geom["open_length_m"])
    x_faces, u, widths = map(np.asarray, (x_faces, u, widths))
    stations = np.unique(x_faces[(x_faces >= .28) & (x_faces <= .60)])
    center = stations[np.argmin(abs(stations - .4))]
    at_center = np.flatnonzero(x_faces == center)
    at_center = at_center[np.argsort(u[at_center, 0])]
    y, profile = u[at_center].T
    h = widths[at_center]
    expected = 6 * speed * (y * (height - y) - h**2 / 12) / height**2
    ordered = [u[x_faces == x][np.argsort(u[x_faces == x, 0]), 1] for x in stations]
    variation = float(np.max(np.ptp(ordered, axis=0)) / speed)
    x_cells = np.asarray([np.mean(np.asarray(c["bounds_m"])[:, 0]) for c in grid["cells"]])
    xc = np.unique(x_cells)
    x1, x2 = [xc[np.argmin(abs(xc - x))] for x in (.32, .56)]
    dp = float(cell[x_cells == x1, 2].mean() - cell[x_cells == x2, 2].mean())
    exact_dp = 12 * density * viscosity * speed * float(x2 - x1) / height**2
    run = metadata(data["solver_revision"], data["device"], data["step"], data["time_s"],
                   [len(axis) - 1 for axis in grid["cell_edges_m"]], read_json(output / "timing.json")["wall_s"],
                   "completed", [
                       metric("profile_l2", "中截面速度相对 L₂", "%", float(100 * np.linalg.norm(profile - expected) / np.linalg.norm(expected))),
                       metric("profile_variation", "轴向剖面变化 / 平均流速", "%", 100 * variation),
                       metric("max_div", "峰值散度", "s⁻¹", peak["max_abs_divergence_s_inv"]),
                   ])
    metrics = [
        metric("flow", "中截面单位展宽流量", "m²/s", float(np.dot(profile, h))),
        metric("dp", f"{x1:.4f}–{x2:.4f} m 段压降", "Pa", dp),
    ]
    series = [trace("u", "中截面速度剖面", "距下壁高度 / m", "流向速度 / (m/s)", np.column_stack((y, profile)).tolist())]
    refs = [reference("analytic", "充分发展解析解", "解析解", "https://mfix.netl.doe.gov/doc/vvuq-manual/main/html/fluid/fld-01.html",
                      {"flow": speed * height, "dp": exact_dp}, {"u": np.column_stack((y, expected)).tolist()})]
    return run, metrics, series, refs


def dam_break(output, binary, workbook):
    output.mkdir(exist_ok=True)
    if hashlib.sha256(workbook.read_bytes()).hexdigest() != MARIN_SHA256:
        raise ValueError("MARIN workbook differs from the verified public Test 02 workbook")
    case_path, raw = output / "case.json", output / "history.json"
    if binary:
        case = dict(read_json(SAMPLES / "vof-dam.json"), grid=[96, 32, 32],
                    dt_s=0.0008, momentum_scheme="muscl_minmod")
        write_json(case_path, case)
        wall_s = execute([binary, "--case", case_path, "--steps", str(MARIN_STEPS), "--json"],
                         raw, output / "native.log")
        write_json(output / "timing.json", {"wall_s": wall_s})
    history = read_json(raw)
    final = history["history"][-1]
    if final["step"] != MARIN_STEPS or abs(final["time_s"] - 1.) > 1e-6:
        raise ValueError("incomplete MARIN run")
    result, figure = compare_marin(workbook, [raw], 1., include_series=True)
    figure.savefig(output / "marin-probes.png", dpi=145)
    data = result["runs"][0]
    run = metadata(data["revision"], history.get("device"), final["step"], data["completed_s"],
                   data["grid"], read_json(output / "timing.json")["wall_s"], "completed", [
                       metric("water_budget", "水量最大相对误差", "%", 100 * data["max_abs_water_budget_error"]),
                       metric("max_div_dt", "max |∇·u| Δt", "", data["max_div_dt"]),
                       metric("h2_rmse", "H2 水位 RMSE", "m", data["rms_height_m_H1_H2_H3_H4"][1]),
                       metric("h4_rmse", "H4 水位 RMSE", "m", data["rms_height_m_H1_H2_H3_H4"][3]),
                       metric("p1_rmse", "P1 压力 RMSE", "Pa", data["P1_rms_pa"]),
                   ])
    metrics = [
        metric("h2_arrival", "H2 到达 20 mm 的时间", "s", data["arrival_s_H1_H2_H3"][1]),
        metric("p1_peak", "P1 压力峰值", "Pa", data["P1_peak_pa"]),
        metric("p1_time", "P1 峰值时间", "s", data["P1_peak_time_s"]),
        metric("p1_impulse", "P1 压力时间积分", "Pa·s", data["P1_pressure_impulse_pa_s"]),
    ]
    refs = [reference("experiment", "MARIN 实测", "标准实验", "https://www.spheric-sph.org/tests/test-02", {
        "h2_arrival": result["experiment_arrival_s_H1_H2_H3"][1],
        "p1_peak": result["experiment_P1_peak_pa"],
        "p1_time": result["experiment_P1_peak_time_s"],
        "p1_impulse": result["experiment_P1_pressure_impulse_pa_s"],
    }, result["series"])]
    refs[0]["sha256"] = result["reference_sha256"]
    series = [trace(key, label, "物理时间 / s", units, data["series"][key]) for key, label, units in (
        ("h2", "H2 水位", "水位 / m"), ("h4", "H4 水位", "水位 / m"), ("p1", "P1 压力", "表压 / Pa"),
    )]
    # Full-precision metrics stay in the reports. A separate PNG holds the full measured time series.
    write_json(output / "comparison.json", result)
    return run, metrics, series, refs


def display(value):
    if value is None:
        return "—"
    if isinstance(value, list):
        return "–".join(map(display, value))
    return f"{value:.7g}"


def markdown(report):
    lines = ["# 轻量 CFD 精度基准", "", f"生成时间 {report['generated_utc']}", "",
             "计时为原生进程端到端墙钟。运行完成与参考验收分别记录。", ""]
    for case in report["cases"]:
        lines += [f"## {case['dimension']}D · {case['title']}", "", case["condition"], "", case["method"], ""]
        if "error" in case:
            lines += [f"运行失败 · {case['error']}", ""]
            continue
        run = case["run"]
        device = f" · {run['device']}" if run["device"] else ""
        cells = " × ".join(map(str, run["grid"]))
        lines += [f"`{run['revision']}`{device} · {cells} · {run['steps']} 步 · {run['time_s']:.6g} s 物理时间",
                  f"\n运行状态 `{run['state']}` · {run['wall_s']:.3f} s 墙钟", ""]
        if setup := case.get("setup"):
            nx, ny, nz = setup["grid_cells"]
            h = setup["cell_size_m"]
            lines += [
                f"- 平板风道长 {nx * h:g} m、板间距 {ny * h:g} m、展向长度 {nz * h:g} m。上下壁固定无滑移，展向周期。",
                f"- 入口定压 {setup['inlet_pressure_pa']:g} Pa、出口定压 {setup['outlet_pressure_pa']:g} Pa。",
                f"- 初始流体全域静止，压力沿流向由入口值线性降至出口值。步长 {setup['time_step_s'] * 1000:g} ms。",
                "",
            ]
        if gate := run.get("steady"):
            lines += [f"- 稳态判定 {gate['passing_streak']}/{gate['policy']['consecutive_windows']} 个连续窗口通过，每窗 {gate['effective_window_s']:.3g} s。",
                      f"- 原生场重放与导出 {run['replay_export_wall_s']:.3f} s。", ""]
        lines += [f"- {m['label']}　{display(m['value'])} {m['unit']}" for m in run["check_metrics"]] + [""]
        for ref in case["references"]:
            lines += [f"### {ref['title']}", "", f"[{ref['kind']}]({ref['url']})", "",
                      "| 指标 | 求解值 | 参考 | 差异 |", "|---|---:|---:|---:|"]
            for m in case["metrics"]:
                value, target = m["value"], ref["values"].get(m["id"])
                delta = "—"
                if value is not None and target is not None:
                    if isinstance(target, list):
                        delta = "区间内" if target[0] <= value <= target[1] else "区间外"
                    else:
                        delta = display(value - target) + (f" ({100 * (value - target) / abs(target):+.3g}%)" if target else "")
                lines.append(f"| {m['label']} {m['unit']} | {display(value)} | {display(target)} | {delta} |")
            lines += [""]
    return "\n".join(lines)


def main():
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--marin-data", type=Path, required=True)
    parser.add_argument("--from-artifacts", action="store_true", help="report from existing raw runs, without advancing the solver")
    args = parser.parse_args()
    if args.from_artifacts == (args.binary is not None):
        parser.error("choose either --binary to run a suite or --from-artifacts to rebuild a report")
    output = args.output.resolve()
    if not args.from_artifacts:
        output.mkdir(parents=True, exist_ok=False)
    elif not output.is_dir():
        parser.error("artifact directory does not exist")
    binary = args.binary.resolve(strict=True) if args.binary else None
    workbook = args.marin_data.resolve(strict=True)
    report = {"format": "lightweight-cfd-dimensional-v1", "generated_utc": datetime.now(timezone.utc).isoformat(),
              "cases": []}
    runners = {
        "poiseuille": poiseuille,
        "poiseuille-steady": lambda path, solver: poiseuille(path, solver, steady=True),
        "dfg": cylinder, "planar-duct": planar_duct,
        "marin": lambda path, solver: dam_break(path, solver, workbook),
    }
    for key, (dimension, title, condition, method) in CASES.items():
        item = dict(id=key, dimension=dimension, title=title, condition=condition, method=method)
        try:
            run, metrics, series, refs = runners[key](output / key, binary)
            item.update(run=run, metrics=metrics, series=series, references=refs)
            if dimension == 1:
                item["setup"] = read_json(output / key / "case.json")
        except (OSError, RuntimeError, ValueError, KeyError, AssertionError, subprocess.TimeoutExpired) as error:
            item["error"] = str(error).replace(str(output), ".") or type(error).__name__
        report["cases"].append(item)
        print(f"{dimension}D {title} · {item.get('error') or run['state']}", flush=True)
    write_json(output / "report.json", report)
    (output / "report.md").write_text(markdown(report))
    print(output / "report.md")
    return int(any("error" in case for case in report["cases"]))


if __name__ == "__main__":
    sys.exit(main())

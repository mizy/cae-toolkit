# 均匀 MAC 网格上的窄缝流量和壁面力

本文的 Ahmed 测量对照使用历史解析外形（无支撑杆）。新版公开源模型、四支撑杆与当前算例见[几何来源](ahmed-source.md)。

2026-12-04，Apple M2 Pro。比较同一 Rust/wgpu 求解器的线性和二次壁面黏性通量。两个三维方块均从静止启动，通过压力投影接受每一批时间步。原始工况、分项误差、采样窗与计时数据可供复查。[可运行工况](../../web/samples/laminar-gap.json) · [数值结果](wall-flux.json) · [基准几何、FEM 方法和风洞数据来源](README.md)

## 方块与窄缝

入口速度 0.02 m/s，运动黏度 0.002 m²/s，按块高 0.10 m 计算 Re = 1。每级网格两种格式共用几何、边界条件、压力算法和 4 × 10⁻⁵ s⁻¹ 最大单元散度容差。原方块窄缝在周期拼接处总宽 20 mm，对应 10 mm 网格上的两层流体单元。偏置方块保持长、高，展向占据 z = 20–60 mm，高度范围改为 y = 20–120 mm。这样同时出现总宽 40 mm 的展向通道和下方 20 mm 的滑移壁通道。

采用贴体 Taylor–Hood 有限元独立求稳态参照解。原方块最细半域有 167,311 个自由度，偏置方块有 154,492 个。偏置方块最后两级参照的缝流变化小于 0.71%，压力阻力分项相差约 3%。原方块在 (24, 27] 和 (27, 30] s 各取六帧，偏置方块取 (54, 57] 和 (57, 60] s。以下采用后一窗。流量使用相同测站的有符号法向通量，压力统一参考出口上游 x = 0.86 m 的截面均压，全场速度在每个流体单元中心与 FEM 对齐。

| 几何和网格 | 展向缝流误差，线性 → 二次 | 下方通道流量误差 | 压降误差 | 整体阻力误差 | 速度向量 RMS 差 / 来流 |
|---|---:|---:|---:|---:|---:|
| 原方块，10 mm | +58.0% → +5.9% | — | −4.22% → −3.30% | −8.04% → −6.95% | 1.46% → 1.18% |
| 原方块，5 mm | +17.1% → +3.8% | — | −1.86% → −1.51% | −4.77% → −4.33% | 0.65% → 0.54% |
| 偏置方块，10 mm | +20.2% → +7.3% | +22.1% → +9.0% | −3.55% → −2.79% | −7.20% → −6.25% | 1.38% → 1.06% |

二次方案三个工况的最后两窗之间，阻力和缝流变化均小于 0.002%，截面静压降变化小于 0.012%。这给出了时间推进的稳定程度。对照 FEM 的误差仍在百分比量级。

原方块 10 mm 网格的截面静压降误差只有几个百分点，原缝流误差却达 58%。这条缝仅输送约 0.15% 的入口流量。全局质量闭合和截面静压降都可能掩盖局部流量偏差。二次方案下，粗网格原方块的压力阻力仍低估约 15%，下一项优先检查迎风面、背风面的壁面压力与积分载荷。

## 动量、载荷与稳定性

在一侧无滑移壁旁，令相邻两个切向速度面条带的面积均值为 u₀、u₁，格宽为 h。用满足壁面零速度的二次函数拟合两个面积均值，得到朝流体方向的壁面导数 (7u₀−u₁)/(2h)。与把面值视作点值的二次拟合相比，这一约束直接匹配 MAC 通量的面积平均定义。没有第二条可用湿面的局部采用线性闭合，对面的滑移对称边界使用偶延拓。均匀网格的黏性更新和表面力积分共用这个壁面梯度。锐边处按可用壁面分配半条带载荷。

平行板回归在给定压差下从解析抛物面均值启动，检查 32 步后的速度剖面、两端流量及解析壁面剪应力。另一个算例主动触发局部对流加黏性显式步长超限，在最后接受的第 24 步恢复速度、压力场和稳定性指标，之后可以继续单步推进。新格式需要更严格的显式时间步上限。输入预检和推进中的局部检查同时启用。均匀网格可通过 `wall_flux: "quadratic"` 选择该格式，旧工况继续使用线性格式。

独立双端回归读取倾斜 STL 体素算例第 128 步的相同 30,176 个湿单元。在原生 Metal 与 Chrome WebGPU 之间，压力最大绝对差 3.44 × 10⁻⁶ Pa 以内，速度分量最大绝对差 5.97 × 10⁻⁷ m/s 以内。用实际保存的面通量重新积分的散度与外边界流量之差为 7.58 × 10⁻²⁰ m³/s。此差检验离散通量记账，物理精度采用上面的独立 FEM 对照。

## 压力阻力低估来自哪里

固定二次方案已求出的流场，对前后两个垂直于 x 的块面做一次独立积分。先用贴体 FEM 自己的壁面积分作参照，再把同一个 FEM 压力场采到 MAC 最近一层湿单元中心，以求解器现有规则求力。最后在同一组位置将 FEM 压力替换为 MAC 压力。两项有符号偏差相加，等于当前压力阻力的总偏差。分母始终为贴体 FEM 的压力阻力。

| 工况 | FEM 取最近一层代替壁面积分 | 同位置 MAC 压力与 FEM 的差 | 当前压力阻力总误差 | 仅用相邻两层线性外推到壁面的试算 |
|---|---:|---:|---:|---:|
| 原方块 10 mm | −10.34% | −4.83% | −15.17% | −9.69% |
| 原方块 5 mm | −4.76% | −3.54% | −8.30% | −4.03% |
| 偏置方块 10 mm | −11.72% | −5.09% | −16.80% | −10.86% |

表中第一项包含面内求积、距壁采样和边角附近的参照离散误差。外推一列仅为后处理诊断。它说明在这两种粗格几何上，优先检查从压力场得到表面力的方式有定量依据。下一次用包围障碍物的控制体动量收支，连同前后壁的分项积分和独立网格参照检验修改。单元只剩一层或斜面由台阶表示时，仍需分别试验。

## 同网格耗时

每次新建求解器，固定入口、容差与物理时间，包含初始化、推进、采样与读回。浏览器计时从已载入 WASM 后开始，原生计时覆盖可执行程序运行。10 mm 网格做四对交错排序的试验，舍弃第一对预热，取余下三次中位数。5 mm 只记录一对，不能据此估算重复性。两端各自比较同网格格式。此处计时到 30 s 物理时间，未测首次达到稳态的耗时。

| 端与格宽 | 线性 | 二次 | 同网格变化 |
|---|---:|---:|---:|
| Chrome WebGPU，10 mm | 3.398 s | 3.401 s | +0.1% |
| 原生 Metal，10 mm | 3.976 s | 4.439 s | +11.6% |
| Chrome WebGPU，5 mm，单次 | 149.54 s | 151.27 s | +1.2% |
| 原生 Metal，5 mm，单次 | 166.94 s | 213.57 s | +27.9% |

原生 10 mm 的中位开销超过此轮同网格 5% 的预算。新格式保留为均匀网格上的显式选项。对有窄小通道的工况可同时检查局部通量误差和实际设备耗时，单靠总压降无法选定网格。

## 25° Ahmed 体的独立几何试验

在相同原生内核、96 × 40 × 64 单元、40 m/s 来流和 0.05 ms 步长下再做一个拉伸网格 A/B。保留线性壁面格式，只重排下部竖直网格并重新体素化，使车底离地从 47.26 mm 对齐几何的 50.00 mm。两种网格都从静止推进 16,000 步，用 (0.4, 0.6] 和 (0.6, 0.8] s 两窗的时间平均场对齐同一批激光测速数据。

| 测量 | 风洞 | 原网格 | 对齐离地间隙 |
|---|---:|---:|---:|
| 车尾后 38 mm、离地 28 mm 的轴向速度 | 42.75 m/s | 10.14 m/s | 10.63 m/s |
| 车尾后 200 mm 测面内回流面积占比 | 0% | 4.85% | 1.57% |
| +80 mm 测面的轴向速度 RMS 误差 | — | 8.76 m/s | 8.81 m/s |
| +200 mm 测面的轴向速度 RMS 误差 | — | 8.46 m/s | 8.37 m/s |
| +500 mm 测面的轴向速度 RMS 误差 | — | 6.15 m/s | 6.30 m/s |
| 两窗整体平均 Cd | 同装置力数据待核实 | 0.489 | 0.515 |

三个测面共 2,520 个位置。修正间隙后，200 mm 处回流面积改善，另外两个测面的轴向误差略升，近地速度仍严重低估。维持原演示网格。低 Re 方块的结论仅适用于本轮均匀网格验证范围。Ahmed 的车底速度与真实尾迹仍需单独建模和验证。[原始实验说明与测点注册](README.md)

## 复算

在 lightweight-cfd 目录下使用已装有 NumPy、SciPy、Matplotlib、NGSolve 的 Python。以下零初速计算对齐了正文的时间窗，基准页列出了各级 FEM 网格尺寸与风洞原始数据下载方式。

```sh
out=$(mktemp -d)
node scripts/field-feedback/cases.mjs "$out/cases"
python - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
for h, name in [(10, "block_unseen"), (5, "block_unseen-fine")]:
    base = json.loads((out / "cases" / (name + ".json")).read_text())
    base["max_fractional_volume_imbalance_per_step"] = 4e-5 * base["time_step_s"]
    for scheme in ("linear", "quadratic"):
        cfg = dict(base, wall_flux=scheme)
        (out / f"{scheme}-{h}.json").write_text(json.dumps(cfg))
        if h == 10:
            cfg["geometry"] = {"type": "voxel_body", "solid_runs": [
                [32 + 96 * (j + 40 * k), 14] for k in range(2, 6) for j in range(2, 12)
            ]}
            (out / f"offset-{scheme}.json").write_text(json.dumps(cfg))
PY
for scheme in linear quadratic; do
  cargo run --release --example validation_windows -- "$out/$scheme-10.json" "$out/$scheme-10" 4800 6 100
  cargo run --release --features refined-volume --example validation_windows -- "$out/$scheme-5.json" "$out/$scheme-5" 19200 6 400
  cargo run --release --example validation_windows -- "$out/offset-$scheme.json" "$out/offset-$scheme" 10800 6 100
done
python scripts/external-accuracy/block_fem.py "$out/fem" .022 .0034
python scripts/external-accuracy/block_fem.py "$out/offset-fem" .022 .0034 --block-y .02 .12 --span-clearance .02
python scripts/external-accuracy/verify_wall.py "$out/quadratic-10" "$out/fem"
python scripts/external-accuracy/verify_wall.py "$out/offset-quadratic" "$out/offset-fem"
node scripts/external-accuracy/wall_browser.mjs "$out/linear-10.json" "$out/web-10.json" 4
python scripts/ahmed_case.py --legacy-analytic --align-clearance "$out/clearance.json"
python3 scripts/ahmed_case.py --legacy-analytic "$out/ahmed-historical.json"
cargo run --release --features wide-span --example validation_windows -- "$out/ahmed-historical.json" "$out/control/ahmed" 8000 50 80
cargo run --release --features wide-span --example validation_windows -- "$out/clearance.json" "$out/aligned/ahmed" 8000 50 80
```

Chrome 计时入口需要 Playwright 与硬件 WebGPU。如已将 Playwright 安装在其他项目，可以用 `PLAYWRIGHT_MODULE` 指向其 ES 模块。原生与浏览器的三维场对照复用 `scripts/check_dual_runtime.mjs --volume --fields --quadratic-wall`。网页可直接加载窄缝工况、修改壁面格式并导出，五个既有三维场快照已与对应的内核版本和阻力历史对齐。

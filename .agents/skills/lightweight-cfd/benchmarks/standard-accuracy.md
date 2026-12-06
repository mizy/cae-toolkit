# CFD 标准算例精度基线

2026-12-05 在 Apple M2 Pro 上使用发布构建原生求解。单相 MAC 核对解析层流、圆柱绕流和 Ahmed 风洞尾流，VOF 核对三维溃坝。各指标按自己的量纲或参考量报告。守恒误差与物理参考解偏差分别记录。原生与浏览器短程复算用于检查两个执行后端的数值一致性。

## 平行板 Poiseuille 层流

通道长 0.96 m、高 0.40 m，展向周期，密度 1 kg/m³，运动黏度 0.004 m²/s，入口和出口分别施加 0.05 Pa 和 0 Pa。流体从静止起步，采用 96 × 40 × 8 网格，时间步 2.5 ms。下表速度误差用解析解在各格心的位置作为参考，压差比较 x24 和 x72 单元中心之间的 0.025 Pa。 [美国 NETL MFiX 的标准算例与解析解](https://mfix.netl.doe.gov/doc/vvuq-manual/main/html/fluid/fld-01.html)

| 壁面通量 | 10 s 速度剖面 L₂ 误差 | 10 s 流量偏差 | 50 s 速度剖面 L₂ 误差 | 50 s 流量偏差 |
|---|---:|---:|---:|---:|
| 线性 | 0.0818% | +0.1211% | 0.0821% | +0.1212% |
| 二次 | 0.0332% | −0.0046% | 0.0320% | −0.0038% |

10 s 对照从静止启动的瞬态解析解，50 s 对照充分发展的抛物线。若用各格条内的解析平均速度作参考，50 s 的线性和二次结果分别偏差 0.1107% 和 0.00386%。50 s 最大截面流量漂移小于 7.5 × 10⁻⁸，压差相对误差小于 0.001%。当前加密构建只接受速度入口的体素工况，本项是单一网格上的两种壁面算法对照。

```sh
out=$(mktemp -d)
cargo build --release --bin lightweight-cfd
python3 scripts/external-accuracy/poiseuille.py --binary target/release/lightweight-cfd --output "$out/channel"
```

## DFG 2D-1 圆柱 Re 20

通道长 2.2 m、高 0.41 m，圆柱直径 0.1 m，圆心 (0.2, 0.2) m。上下壁采用无滑移，入口平均速度 0.2 m/s，按抛物线在每条入口网格面上的解析平均值驱动。计算用展向周期的 96 × 40 × 8 网格和体素圆柱。两种网格总数相同，圆柱附近代表宽度为 10 和 7 mm。下游采用指定压力出流，标准参考采用自然应力出流。压差以外侧格心压力外推至前后探针，回流长度用圆柱中心线零速度插值估计。 [FeatFlow 标准设置与高精度参考](https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html) · [Schäfer–Turek 原始参考区间](https://www.mathematik.tu-dortmund.de/lsiii/cms/papers/SchaeferTurek1996.pdf)

| 指标 | 参考 | 10 mm | 7 mm |
|---|---:|---:|---:|
| 阻力系数 Cd | 5.579535 | 5.355864 (−4.01%) | 5.202383 (−6.76%) |
| 升力系数 Cl | 0.010619 | 0.014062 (+32.43%) | 0.012407 (+16.83%) |
| 圆柱前后点压差 | 0.117520 Pa | 0.116756 Pa (−0.65%) | 0.115808 Pa (−1.46%) |
| 中心线回流长度 | 84.2–85.2 mm | 81.65 mm | 80.08 mm |

投影容差为 0.02 s⁻¹ 时，两组在 18 s 预算内因压力窗口抖动未通过稳态判据。将投影容差收紧至 0.000625 s⁻¹ 后，同一稳态判据分别于 16 s 和 15 s 通过。最终进出口相对流量差约 1.77 × 10⁻⁷ 和 4.39 × 10⁻⁸，四项结果仍全部落在原始参考区间之外。只重新分配圆柱附近格数改善了升力误差，阻力、压差和回流长度在这对网格上偏差扩大。

同一 10 mm 网格改用圆柱浸没壁面、以施力反作用累计载荷，16 s 通过稳态判据。Cd 由 5.355864 变为 6.256415（相对参考 +12.13%），Cl 为 0.014212（+33.83%），前后点压差为 0.115411 Pa（−1.79%）。回流长度增至 85.39 mm，接近参考区间。圆柱壁面法向速度 RMS 为入口均速的 7.16%，绝对穿透通量约为入口流量的 4.63%。这一对照说明壁面处理对载荷敏感，能把后续改进从 Ahmed 的高雷诺数效应中部分分离。两种载荷均除以 `0.5 ρ U² D Lz = 0.00032 N`。

7 mm 工况另在同一源指纹 `fnv1a64-c35d1329865a0fe0` 下用原生 Metal 和 Chrome WebGPU 各跑 64 步。最大交错面速度差 2.24 × 10⁻⁷ m/s，最大压力差 3.31 × 10⁻⁵ Pa，两端都通过导出字段和离散守恒核对。长程稳态表采用原生端。

```sh
out=$(mktemp -d)
cargo build --release --bin lightweight-cfd
python3 scripts/external-accuracy/dfg_re20.py target/release/lightweight-cfd "$out/dfg" --max-divergence .000625
python3 scripts/external-accuracy/dfg_re20.py target/release/lightweight-cfd "$out/dfg" --immersed-wall
```

## Ahmed 25° 三维风洞

用标准 STL、40 m/s 入口、无 SGS 的浸没壁面。两组均为 96 × 40 × 64，时间步 50 µs，从静止推进 16,000 步，并在 (0.4, 0.8] s 等间隔取 100 帧。按相同坐标插值至三个测面，每面 840 个 LDV 测点，轴向速度误差使用测点面积加权 RMS。发布预览的源指纹为 `fnv1a64-9dbd1889dd939e44`。本轮新增入口处理后的 wide-span 构建 `fnv1a64-a9e6930b96bd7e20` 重跑这两组，速度和压力平均场逐字节一致。 [ERCOFTAC 工况说明](https://www.ercoftac.org/downloads/sig15/report_9th_sig15_workshop_darmstadt_ercoftac_bulletin_no55_2002.pdf) · [原始测量表的固定版本镜像](https://github.com/yalcinkayaefe0/ahmed-body-cfd/tree/ad8d92ef223d9284567f7887bff44e2b78bdec87/data/ercoftac)

| 网格 | 车后 80 mm | 车后 200 mm | 车后 500 mm | 200 mm 回流面积 |
|---|---:|---:|---:|---:|
| 默认拉伸网格 | 12.557 m/s | 11.899 m/s | 9.123 m/s | 6.86% |
| 保持总格数，圆鼻处重新分配轴向网格 | 12.595 m/s | 11.995 m/s | 9.014 m/s | 7.06% |
| 风洞测区 | — | — | — | 0% |

默认网格三个测面的误差为来流速度的 31.4%、29.7% 和 22.8%。将圆鼻处轴向格宽从约 26.2 mm 缩到 6.6 mm，两个近尾流测面略变差，500 mm 测面的改进 0.109 m/s 小于时间窗之间的流场差异。车尾前 562 mm、车顶上方 25 mm 的测点，实验为 +43.24 m/s，默认与圆鼻加密结果分别为 −6.60 与 −8.13 m/s。两个算例的采样单元最大散度分别为 0.959 和 1.444 s⁻¹，均低于 1.5 s⁻¹。由此可定位当前主要误差仍在分离和尾流恢复，重新分配这一段轴向网格的收益不足。该公开数据用来检验速度，整车阻力和压力场需独立参考。 [曲面壁面诊断](external-accuracy/immersed-wall.md)

复算时，将 `LDV_DIR` 指向固定版本测量数据的本地目录。在技能目录执行以下命令。

```sh
out=$(mktemp -d)
cargo build --release --features wide-span --example validation_windows
python3 scripts/ahmed_case.py "$out/stock.json"
python3 scripts/ahmed_case.py "$out/nose.json" --nose-grid rerasterized
for mesh in stock nose; do
    target/release/examples/validation_windows "$out/$mesh.json" "$out/$mesh/ahmed" 8000 50 80
    python3 scripts/external-accuracy/compare.py "$out/$mesh" "$LDV_DIR" --case ahmed
done
```

## SPHERIC Test 02 三维溃坝

采用官方水箱尺寸和实验探头。水位从液相体积分数积分得到，P1 取挡板上游，实验与模拟各自扣除起始 0–0.12 s 的压力基线。四组都从静止推进 1 s，步长固定 0.8 ms。通过相同网格同时跑 MUSCL minmod 和一阶迎风，可以分开比较空间分辨率与动量方案的影响。VOF 源指纹 `fnv1a64-3de40a95d73bc050`，输入工作簿 SHA-256 为 `8126f8c8f6effb9e8bfb245a2d098186e9ebee2ef6e75fcb1b3166af17883d8c`。 [SPHERIC 原始工况和工作簿](https://www.spheric-sph.org/tests/test-02)

| 网格与动量方案 | H2 到达时间偏差 | H2 / H4 水位 RMS 差 | P1 峰值偏差 | P1 压力积分偏差 |
|---|---:|---:|---:|---:|
| 48 × 16 × 16，MUSCL | +6.03% | 17.38 / 6.49 mm | −38.31% | −15.67% |
| 96 × 32 × 32，MUSCL | +2.85% | 13.56 / 6.67 mm | −4.12% | +4.55% |
| 120 × 40 × 40，MUSCL | +2.81% | 14.86 / 6.68 mm | −0.73% | +6.69% |
| 96 × 32 × 32，一阶迎风 | +5.34% | 9.51 / 5.68 mm | −12.92% | +1.47% |

实验 H2 水位首次达到 20 mm 的时间为 0.36740 s，P1 峰值 11.266 kPa，P1 压力积分 2900.90 Pa·s。最细网格的峰值大小误差在 1% 以内，峰值仍比实验晚约 15 ms，整段压力 RMS 差为 1.22 kPa。96 × 32 × 32 的同网格对照中，MUSCL 更接近到达时间和冲击峰值，一阶迎风更接近整段水位及压力积分。各组水量收支最大相对误差约 0.001%。这组结论针对固定步长和 0–1 s 的测量窗。 [测点约定](vof/README.md#水箱实验)

```sh
out=$(mktemp -d)
cargo build --release
python3 scripts/vof/marin_grid_study.py target/release/lightweight-cfd reference.xls "$out/marin"
```

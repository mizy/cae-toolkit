# 25° Ahmed 体的湍流、壁面与网格对照

本文的 Ahmed 测量对照使用历史解析外形（无支撑杆）。新版公开源模型、四支撑杆与当前算例见[几何来源](ahmed-source.md)。

**优先验证车头到车顶的附着流动，再决定粗网格壁面处理。** 在前端圆角后，车顶上方约 25 mm 就出现流向错误。离车尾 562 mm 的上游测点，风洞为 +43.24 m/s，关闭显式 SGS 的原网格为 −12.53 m/s，开启静态 Smagorinsky 后约为 −10.1 m/s。两种配置都把明显的顺流算成回流，误差在气流到达斜背前已经存在。圆鼻细化后重新体素化使这个点变成约 +3.2 m/s，但三个下游测面误差同时上升。仅凭改善一个车顶点或一个阻力系数会选错方案。

**SGS 改善了车底射流的一处测点，同时放大了整个尾流的误差。** 车后 188 mm、离地 28 mm 处，模型从 −0.30 提高到 +28.40 m/s，实测 +29.42 m/s。车后 200 mm 的完整测面上，风洞 840 个点全部向下游流动，而计算的面积加权回流比例从 4.85% 升到 7.25%。这里整体速度亏损从 8.22 增到 9.26 m/s，实验只有 4.21 m/s。前后两个统计时段的三个测面都出现相同的全场误差劣化方向。将系数从 0.12 减半，三个测面的误差都介于基线和强 SGS 之间。

当前 SGS 用局部速度变化率与网格宽度计算附加涡黏度。粗网格上的受限迎风输运本身也有数值耗散。两者叠加，加上错误的上游来流剖面，是尾流混合改变的可能机制。现有平均场没有给出湍动能收支或独立壁面剪切测量，无法把总误差按上述来源分摊。LES 的精度还取决于能解析哪些涡和如何处理近壁流动。[Ahmed 体 LES/DES 联合研究](https://www.sciencedirect.com/science/article/pii/S0045793011001885)

**二次壁面梯度的收益很小。** 保持 SGS 系数不变，单独把分子黏性壁面梯度从线性改成二次，三个截面的 RMS 变化都不到 0.13 m/s。平车顶第一层中心距壁面约 5.39 mm，边界处的 SGS 切向应力取零，两种重构都靠分子黏性估算壁面摩擦。这个对照只排查了梯度重构的阶数，湍流壁面应力和曲面法向仍有待单独验证。

**局部加密有明显的指标取舍。** 保持体素车形不动，车底从 5 层加到 7 层并加密尾流后，关闭 SGS 时，车后 188 mm 的近地速度从 −0.30 提高到 +20.60 m/s。同一改动使 200 mm 整面误差从 8.46 升到 9.14 m/s。新网格上再启用 SGS，误差升至 12.09 m/s。把 5 层车底精确对齐至 50 mm 的另一组也没有在三个面同时获益。初版更激进的 10 层网格在第一步用尽 600 次压力扫掠，散度仍约 33.1 s⁻¹，未纳入精度排名。最终 7 层方案按启动时能达到原投影容差选定。

**按开发成本，先给壁面剪切做独立标定。** 在同一 MAC 内核上以湍流平板的摩擦系数和速度剖面对照公开基准，用两个近壁格宽检查壁面应力模型对第一层位置的敏感性。回到 Ahmed 时，先看前圆角、车顶和斜背剖面，再看三个尾流面，在相同精度下记录耗时。这条路径能区分壁面摩擦的问题和台阶几何提前诱发分离的问题。若平板通过而圆鼻后的流向仍错误，优先检验带真实壁面位置与法向的浸入边界处理。[平板参考数据与网格](https://tmbwg.github.io/turbmodels/flatplate_val.html)

**面向平均风阻的下一款闭合模型，建议对照带近壁处理的 k–ω SST RANS。** 当前 40 m/s 属于低马赫数，按车长计仍是高雷诺数。静态 Smagorinsky 能直接复用非稳态 MAC 速度梯度，不需要额外推进湍流输运方程。SST 需要输运湍动能和比耗散率，提供入口湍流条件、壁距及相容的近壁处理。也有直接以 k–ε 配合壁面函数模拟同一背角 Ahmed 体的商业算例。SST 在本内核上尚无同容差计时或对照结果，平均场收益需要实测。[SST 模型方程](https://tmbwg.github.io/turbmodels/sst.html) · [COMSOL 的 Ahmed 体配置](https://doc.comsol.com/6.3/doc/com.comsol.help.models.cfd.ahmed_body/ahmed_body.html)

## 实测数据

后三个测面均位于车尾下游。车顶列取轴向位置 −562 mm、离地 363 mm 的流向速度，实测 +43.24 m/s。近地列取车尾后 188 mm、离地 28 mm 的速度，实测 +29.42 m/s。Cd 为时均整车阻力系数，当前测量表提供速度，缺少同装置载荷校验。

| 配置 | 80 mm 误差 | 200 mm 误差 | 500 mm 误差 | 车顶速度 | 近地速度 | Cd | 单次耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原网格，无显式 SGS | 8.76 | 8.46 | 6.15 | -12.53 | -0.30 | 0.489 | 89.3 s |
| 原网格，SGS 0.12 | 9.57 | 10.02 | 8.29 | -10.05 | +28.40 | 0.454 | 105.5 s |
| 原网格，SGS 0.06 | 9.41 | 9.25 | 7.24 | -12.05 | +12.21 | 0.479 | 105.5 s |
| 二次壁面，无显式 SGS | 8.75 | 8.38 | 6.14 | -12.77 | +1.05 | 0.490 | 95.3 s |
| 二次壁面，SGS 0.12 | 9.55 | 10.07 | 8.41 | -10.82 | +28.54 | 0.452 | 历史场 |
| 50 mm 离地，无显式 SGS | 8.81 | 8.37 | 6.30 | -11.55 | -0.81 | 0.515 | 82.6 s |
| 50 mm 离地，SGS 0.12 | 10.21 | 10.27 | 9.00 | -11.29 | +25.71 | 0.474 | 103.9 s |
| 车头细格，保留原台阶 | 10.55 | 10.56 | 8.07 | +2.65 | -6.30 | 0.554 | 77.4 s |
| 相同车头细格，重采样圆鼻 | 11.06 | 11.35 | 9.41 | +3.19 | -7.22 | 0.486 | 80.7 s |
| 车底和尾流细格，无显式 SGS | 8.93 | 9.14 | 6.54 | -2.54 | +20.60 | 0.501 | 100.6 s |
| 车底和尾流细格，SGS 0.12 | 11.24 | 12.09 | 10.89 | -3.18 | +27.56 | 0.443 | 107.5 s |

表中误差与速度的单位均为 m/s。原网格关闭和启用 SGS 0.12 的两个半窗平均场分别与此前结果逐字节相同。[此前实验记录](../wake-loading-les.md)

## 怎么比

各组用同一个 Rust/wgpu 原生可执行文件（Apple M2 Pro，内核指纹 `fnv1a64-bae8d26d9b162c12`）。车长 1.044 m、宽 0.389 m、高 0.288 m，背角 25°。入口速度 40 m/s，运动黏度 1.5 × 10⁻⁵ m²/s，按车长计 Re = 278 万。网格均为 96 × 40 × 64，共 245,760 个格子。固定地面、均匀入口、顶部滑移、展向周期，模型省略风洞支撑杆。测量来自 Lienhart、Becker 等人的激光测速。车尾原点和地面基准按风洞坐标注册，所有网格都使用同一组绝对测点。[实验数据和坐标](README.md)

全部从静止以 0.05 ms 步长推进 16,000 步，每步最大单元散度接受阈值 1.5 s⁻¹。在 (0.4, 0.6] 和 (0.6, 0.8] s 分别采样 50 个三维场。插值到车后 80、200、500 mm 的三个平面，各 840 个测点，以测点覆盖的物理面积对流向速度误差做均方根（RMS）。各纵向剖面的最低实测点还校核了插值格子均为流体。两个半窗用于观察结果漂移，估计统计置信区间仍需更长计算和独立采样。

表中时间为启动进程至两个平均场和载荷写完的单次实测，含求解器初始化及读回，不含 Python 对比和画图。各求解串行，GPU 计时无交叉。原网格二次壁面 + SGS 一项沿用相同内核、批次、初态和时间窗的历史场。所有配置按相同算法重新后处理。这里的时间只用于估算这个算例的原生运行成本。

## 网格对照怎样隔离因素

- **车底高度对齐**。原网格有 5 层车底流体单元，实际离地 47.26 mm。移动底部网格面，使离地变为设计值 50.00 mm，再体素化。这个测试同时改变格宽和离散几何。
- **车头网格**。在原来覆盖圆鼻的 5 个轴向格里，每格四等分，局部格宽约从 26 mm 减到 6.6 mm。单元从车身直段和下游调入。“保留外形”组把旧体素边界原样放入新网格。“重采样圆鼻”组在完全相同的新格上重新离散解析几何。前者与基线比较考察网格分配。后两者比较隔离离散车形。中心面圆鼻上缘台阶从 3 种高度变为 7 种。
- **车底与尾流网格**。底部 47.26 mm 从 5 层增到 7 层，同时对车尾附近 12 个轴向格和尾迹中心区域 4 个展向格二等分，从其他位置合并等量网格面。实体边界和底部间隙原样保留。计算两个网格的公共细分，原网格与两种“保留外形”配置的实体对称差体积均为零。这是固定预算下的局部网格敏感性检验。全域多级网格收敛仍需另验。

## 复算

在 lightweight-cfd 技能目录运行，`PYTHON` 指向装有 NumPy、SciPy、Matplotlib 的解释器，`LDV_DIR` 为上述四份原始测量文件所在目录，`OUT` 为本次输出路径。

```sh
mkdir -p "$OUT"
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/stock.json"
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/stock-sgs.json" --smagorinsky .12
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/weak-sgs.json" --smagorinsky .06
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/wall-only.json" --quadratic-wall
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/sgs-wall.json" --smagorinsky .12 --quadratic-wall
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/align.json" --align-clearance
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/align-sgs.json" --align-clearance --smagorinsky .12
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/nose-frozen.json" --nose-grid frozen
"$PYTHON" scripts/ahmed_case.py --legacy-analytic "$OUT/nose-round.json" --nose-grid rerasterized
"$PYTHON" scripts/external-accuracy/ahmed_wake_grid.py "$OUT/stock.json" "$OUT/wake.json"
"$PYTHON" scripts/external-accuracy/ahmed_wake_grid.py "$OUT/stock-sgs.json" "$OUT/wake-sgs.json"

cargo build --release --features wide-span --example validation_windows
for key in stock stock-sgs weak-sgs wall-only sgs-wall align align-sgs nose-frozen nose-round wake wake-sgs; do
    target/release/examples/validation_windows "$OUT/$key.json" "$OUT/$key/ahmed" 8000 50 80 || exit 1
    "$PYTHON" scripts/external-accuracy/compare.py "$OUT/$key" "$LDV_DIR" --case ahmed || exit 1
done
```

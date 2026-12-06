# 工业实验精度基线

这一轮使用正式的 Rust/wgpu MAC 求解器，关闭 AI 初场。工况、原始数据来源、处理方式、误差及未执行的原因分别保留。绝对误差用同一物理量和测量位置计算。通过压力投影和质量检查是比较的前提，工程准确度还要看实测量和场数据。

| 工况 | 执行状态 | 关键结果 |
| --- | --- | --- |
| FDA 理想医疗器械喷嘴，突然扩张，喉部 Re 500 | 原生和 Chrome WebGPU 均运行，实测场和压差对照完成 | 中心线轴向速度归一化 RMS 3.1–11.3%，径向轴向速度剖面 4.1–6.7%。计算静压差 300.7 Pa，四份原始压力记录为 205.5–523.2 Pa。 |
| ASHRAE RP-1682，两个 305 mm Z 形弯头 | 运行两种间距和直管基线，未达到实验精度 | 模拟 2.187 和 2.240，实验回归 0.257 和 0.222。远距工况按同工况实验直管压损去皮后为 2.289，实验单点为 0.294。 |
| Loughborough DrivAer Fastback，固定地面风洞 | 实验载荷、压力、PIV 齐备，完成替代 CAD 筛查 | 替代几何仅用于诊断。按风洞中心面工况的参考面积换算，两个时间窗口的模拟 Cd 约 0.397，实验单点为 0.3088。 |
| UC3M 铝制冷板，方形和十字形蛇形通道 | 整理实验压降、温度、热响应和输入，原生端口检查拒绝 | 两个开口均在同一面，当前长轴开口只允许一进一出位于对面。尚无预测温度或压降。 |
| OECD/NEA Vattenfall 冷热水 T 形混合 | 整理测速和测温数据并完成原生端口检查，原生拒绝 | 需要独立的主管和侧支入口、两股水的热输运。尚无预测温度谱。 |

## FDA 喷嘴

核心几何按公开尺寸重建。入口和出口直径为 12 mm，喉部直径为 4 mm，收缩段为 22.685 mm，喉段为 40 mm。计算直管端点取突扩前 105 mm 和后 110 mm，入口给定抛物线速度，体积流量 5.20624 mL/s，参考材料密度 1056 kg/m³、动力黏度 0.0035 Pa·s。模拟使用直角体素壁面、96 × 40 × 64 交错网格、二阶有限体积动量输运和二次黏性壁面格式，无湍流模型。原生设备为 Apple M2 Pro Metal，轴向流量校正后的压力投影仍按每个流体单元检查离散散度。[FDA 工况与实验数据](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/benchmark-dataset-validating-computational-fluid-dynamic-cfd-simulation-blood-flow-through) · [收缩和喉部尺寸](https://link.springer.com/article/10.1007/s11517-020-02188-8)

- 原生 5.120 s 时，所有网格截面流量相对入口的最大差为 2.65 ppm。单元最大绝对散度 0.00517 s⁻¹，设定上限 0.02 s⁻¹。1.024、3.072、5.120 s 的中心线指标在表中精度下相同，压差变化小于 0.01 Pa。这个检查覆盖所比较的静态指标和三个时刻。
- 中心线归一化 RMS 用喉部平均速度 0.4143 m/s 作分母，逐份实验计算。径向剖面先按每个测面算 RMS，再等权汇总；剔除距名义壁面 0.45 mm 以内的点，减少体素边缘插值把固体零速度混进比较。压差取突扩上游 −76.96 mm 到 −8.00 mm 的静压之差。求解端取同站外层流体单元的面积加权压力作为壁压近似。壁压曲线用 −19.99 mm 对齐零点，避开突扩处的取压半径歧义。
- 公开数据有五组速度和四组可读取的壁面压力。原作者 Re 500 的压力比较剔除了一组显著测量错误，并报告了约 100–250 Pa 的参考压力偏移。这里保留四组原始记录各自的结果，不把四组平均值当作标定真值。最大可见偏差之一是计算压差 300.7 Pa 对实验 243 的 458.1 Pa，低 34.4%。[原作者 interlaboratory study](https://github.com/OSEL-DAM/CFD-and-Blood-Damage-Benchmarks/blob/76cdd3423845a398fc75f8121be4130caca4de90/Nozzle/Publications/Stewart%20et%20al%20-%20Nozzle%20CFD%20Sudden%20Expansion%20CVET%202012.pdf)
- 控制实验使用同样的 245,760 个单元。壁面改用线性格式，压差降到 292.2 Pa；把横截面网格向喉部集中，压差为 299.6 Pa，中心线 RMS 整体增大，下游径向剖面有升有降。两项试验均未消除与实验 243 的压差偏差，单纯重分配网格预算暂未改善总体误差。
- Chrome 硬件 WebGPU 和原生 Metal 相同修订 `fnv1a64-8c3236b0239a9f7a`，用完全相同的 4,096 步回放。全场压力最大分量差 0.00255 Pa，全场单元中心速度最大分量差 2.79 × 10⁻⁶ m/s。实测数据评级以物理量为准，双端差衡量复现性。

从仓库根目录复现。数据归档 SHA-256 为 `c33d8d604c072edd0298890274e9b8d625bb39281e2b691c51dac639aaf95d58`。Python 需要 NumPy、SciPy、VTK。

```sh
skill=.agents/skills/lightweight-cfd
out=outputs/lightweight-cfd/industrial-benchmarks/fda
mkdir -p "$out/experiment"
curl -fL 'https://raw.githubusercontent.com/OSEL-DAM/CFD-and-Blood-Damage-Benchmarks/76cdd3423845a398fc75f8121be4130caca4de90/Nozzle/Data/SE_exp_0500.zip' -o "$out/SE_exp_0500.zip"
unzip -oj "$out/SE_exp_0500.zip" 'experiment/PIV_Sudden_Expansion_500_*.txt' -d "$out/experiment"
python3 "$skill/scripts/external-accuracy/fda_nozzle.py" case "$out/case.json"
cargo run --manifest-path "$skill/Cargo.toml" --release --features wide-span --bin lightweight-cfd -- \
  --case "$out/case.json" --steps 20480 --vtr > "$out/5120ms.vtr"
python3 "$skill/scripts/external-accuracy/fda_nozzle.py" compare \
  "$out/5120ms.vtr" "$out/experiment" "$out/5120ms.metrics.json"
```

## 其余工况

- [ASHRAE RP-1682 的复现、直管去皮和时间复核](external-accuracy/hvac-rp1682.md)
- [DrivAer Fastback 的风洞数据和替代 CAD 筛查](external-accuracy/drivaer-fastback.md)
- [UC3M 冷板的压降、温度和双开口检查](external-accuracy/uc3m-cold-plate.md)
- [Vattenfall 混合三通的 LDV、PIV、温度谱和侧开口检查](external-accuracy/vattenfall-mixing-tee.md)

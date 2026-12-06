# UC3M 液冷板，方形与十字形

两块铝板均为 150 × 150 × 10 mm，中央为直径 6 mm、长度 439 mm 的单条圆形水道。原始示意图中两端口在同一侧，相距 37.5 mm。公开设计图数字化后得到的水道长度为 437.53 / 436.36 mm，端口距离为 37.62 / 37.57 mm（方形 / 十字形）。按设计图像素计算，整块平板离水道边缘的最大距离为 54.46 / 37.11 mm。论文的对应值为 53.4 / 36.8 mm。数字化几何可重建形状和端口位置。实物弯曲半径、管壁粗糙度、接头和压差取压点的坐标仍缺失。[2022 原始设计与表 1](https://doi.org/10.3390/app12073350) · [2024 试验与图 1](https://doi.org/10.1016/j.icheatmasstransfer.2024.107532)

## 试验对照值

| 指标 | 方形 | 十字形 | 来源 |
|---|---:|---:|---|
| 等温 Re=2000 压降 | 432 Pa | 516 Pa | 2024 表 1 的试验拟合式 |
| 3 mW 时 Re | 1816 | 1693 | 2024 表 2，2025 表 4 |
| 3 mW 瞬态最热点降至无量纲 0.5 | 33 s | 29 s | 2024 表 3 |
| 3 mW 瞬态最大无量纲温差 | 0.52 | 0.37 | 2024 表 3 |
| 3 mW 稳态出口水温 | 约 28.86 °C | 约 29.34 °C | 2025 图 5 实验点 |
| 3 mW 稳态顶面平均温度 | 约 36.70 °C | 约 35.21 °C | 2025 图 9 实验点 |
| 3 mW 稳态顶面最高温度 | 约 40.84 °C | 约 38.86 °C | 2025 图 8 实验点 |
| 3 mW 稳态顶面温差与 IUT | 约 11.11 K / 1.91 K | 约 9.53 K / 1.44 K | 2025 图 8 / 9 实验点 |

稳态文章为 2025 卷，DOI 中的年份为 2024。稳态热源为底面均布 200 W，实验平均来流和室温为 23.0 和 23.8 °C。侧面绝热，顶面自然对流，铝的面内/厚向导热率为 123.4 / 131.0 W/(m·K)。依据论文表 4 的 Re、文中给出的十字形 26.8 kg/h 工况和图 5 的出口水温，独立计算各试验点的水吸热为 195.6–199.5 W，包含图读温度和推定流量的误差。压降拟合和同功率设置的维度核对得到 0.991–3.998 mW。方形 4 mW 设定的 Re=2032 超出独立压降试验的 Re=2000 上限。稳态图读值估计另有 0.1 °C/K 图读误差，原始 IR 和时间序列在两篇论文的可用性声明中均为按需提供。[稳态论文 PDF](https://e-archivo.uc3m.es/bitstreams/6fcda387-dc04-4318-8784-e675e984ec4f/download) · [瞬态论文](https://doi.org/10.1016/j.icheatmasstransfer.2024.107532)

## 原生校验结果

当前 96 × 40 × 64 轴向端口构建在实际拓扑的方形和十字形体素输入上都找到两个 −X 端口和零个 +X 端口，CLI 返回 `axial duct has no open outlet faces`，推进 0 步。即使只比较等温压降，也需要同一面的两块独立边界。将其中一个端口延伸到另一面会改变水道、接头和压降。共轭换热还需要各向异性固体导热、底面表面热通量、顶面环境对流和圆管截面网格收敛证据。当前仅有原始参考、图形重建、能量平衡和输入校验结果。

## 复现

从仓库根目录运行。依赖 Pillow、NumPy、SciPy 和 scikit-image。`sources/` 的链接和 SHA-256 记录在 `manifest.json` 中。图读标记坐标随脚本保存，可用 `pdftoppm -r 150` 对照原文 PDF 的第 8、11、12 页。

```sh
.venv/bin/python .agents/skills/lightweight-cfd/scripts/industrial-benchmarks/prepare_cold_plate.py outputs/lightweight-cfd/industrial-benchmarks/cold-plate
.venv/bin/python .agents/skills/lightweight-cfd/scripts/industrial-benchmarks/check_thermal_case_ports.py outputs/lightweight-cfd/industrial-benchmarks .agents/skills/lightweight-cfd/target/release/lightweight-cfd
```

`pressure-fit.csv` 保存实验拟合曲线，`equal-pumping-power.csv` 保存表值、实验曲线点和独立平衡，`geometry.json` 保存设计图重建。`*-native-port-probe.json` 是用于复现几何拓扑拒绝的探测输入。`native-preflight.json` 记录实际 CLI 反馈和二进制哈希。

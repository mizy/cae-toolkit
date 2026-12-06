# OECD/NEA Vattenfall 混合三通

主管内径 140 mm，支管内径 100 mm，交汇唇口圆角小于 0.2 mm 且没有实测半径。水从 −X 和 +Z 两面分别以 9.0 和 6.0 L/s 流入，热实验的入口温度为 19 和 36 °C。由报告的流量和 Argonne 的入口物性计算，两个入口的平均速度为 0.585 和 0.764 m/s，Re 约 79,400 和 107,500。计算几何由两个圆柱并集构造，采用公开测得的入口剖面位置，出口放在 22D，超过最后一个 20D 温度站。冷进口和热支管的 2006 原始 LDV 表中共提取了 134 行。冷入口需按现工况将 12 L/s 缩放至 9 L/s。下游 PIV 采用独立的等温试验条件。[NEA 报告 §3 及 Annex A](https://www.oecd-nea.org/upload/docs/application/pdf/2021-03/csni-r2011-5.pdf) · [Argonne 报告表 1、2 及 §3](https://publications.anl.gov/anlpubs/2011/08/70802.pdf)

## 试验对照值

热电偶在离壁约 1 mm 处，以 0° 表示管顶、180° 表示管底，第 4D 站实测均值约为 0.527 / 0.373 / 0.078 / 0.323（0° / 90° / 180° / 270°，按 17 K 温差归一化）。该站 90° 实测 RMS 约 0.177；2D 270°、4D 90°、4D 270° 三个测点有约 3.5 Hz 的峰。图读误差估计为 0.003，实验的均值不确定性为 ±0.5 °C，RMS 不确定性为 8%，底部为 13%。图 13–18 的 33 个 PIV 实验图读点包含 1.6D 的主管轴向速度横向双峰、竖向强梯度和横向速度 RMS。5.5 节中的远端均匀混合近似是 0.38。由两侧流量与水的热容流率独立计算的绝热混合结果为 25.78 °C（归一化 0.399）。此计算用于守恒核对，各局部对照仍使用相应实测点。[NEA 报告 §3.2、§5.4–5.6、图 13–18 与 30–37](https://www.oecd-nea.org/upload/docs/application/pdf/2021-03/csni-r2011-5.pdf)

## 原生校验结果

当前 96 × 40 × 64 轴向端口构建可检测三通的两个轴向截面及热支管开口，CLI 返回 `axial duct must be separated from the periodic z seam by solid cells`，推进 0 步。重现实验需要真正的侧向入口、入口剖面及单独的热边界条件。当前温度为单入口配置，LES 和热传输使用不同的求解器配置。等温 PIV 子集也需要侧向入流。公开报告中的图读点足以检查局部均值、RMS 和峰位，原始下游历史未取得，无法复核完整幅频曲线或重新估计实验不确定性。

## 复现

从仓库根目录运行。数据准备脚本需要 Poppler，体素探测脚本需要 NumPy 和 SciPy。`manifest.json` 保存两份原始 PDF 的来源、SHA-256、重建几何、取样坐标及流量与能量核对。可用 `pdfimages -f 40 -l 42 -png` 和 `pdfimages -f 48 -l 52 -png` 复核脚本中的图读坐标。

```sh
python3 .agents/skills/lightweight-cfd/scripts/industrial-benchmarks/prepare_mixing_tee.py outputs/lightweight-cfd/industrial-benchmarks/mixing-tee
.venv/bin/python .agents/skills/lightweight-cfd/scripts/industrial-benchmarks/check_thermal_case_ports.py outputs/lightweight-cfd/industrial-benchmarks .agents/skills/lightweight-cfd/target/release/lightweight-cfd
```

`inlet-ldv.csv` 保存公开上游表值。`thermocouples.csv` 保存全部 24 个坐标及可识别的实验图读标记，空字段对应未取点。`downstream-piv.csv` 保存选定的等温实验图读点。`native-preflight.json` 记录实际 CLI 结果和二进制哈希。

# 三维预览的尾迹与实验对照

## 如何观察真实的时间变化

[圆柱涡街](http://127.0.0.1:8741/volume-preview.html?case=cylinder&grid=5)默认显示 XY 面上的展向涡量 ωz = ∂v/∂x − ∂u/∂y。红蓝代表相反的旋转方向，色标关于零对称，P98.5 色限用于显示尾迹中的较弱涡量。拖动切面位置可锁定测站。关闭粒子和瞬时流线后，非稳态求解仍会逐批刷新固定切面。暂停求解后，同一切面保留最后一次接受的场。也可以暂停求解并开启扫动，观察同一个物理时刻的不同位置。浏览器重建原生快照期间显示重建步数，物理时间在重建完成后继续增加。

## 截图里为什么只有一条低速带

[原锥形体](http://127.0.0.1:8741/volume-preview.html?case=tapered&grid=5)的速度模能显示尾迹亏损。为检查原始场，在 5 mm 网格上从静止重算，两个探针均读取同一高度和展向的流体单元中心横向速度 v，每 0.02 s 采样。圆柱直径 0.08 m，入口 1 m/s，ν = 0.0008 m²/s。圆柱中心 (0.232, 0.192) m，贯穿周期展向，通道上下壁滑移。该工况使用三维内核，几何和入口沿展向一致，预期主要出现平面脱涡。

| 几何与采样位置 (m) | 时间窗 | 上游探针 v 范围 (m/s) | 下游探针 v 范围 (m/s) |
|---|---|---|---|
| 锥形体，x = 0.45、0.60，y = 0.20，z = 0.041 | 3–10 s | −0.000431 至 −0.000415 | −0.001698 至 −0.001683 |
| 圆柱，x = 0.39、0.55，y = 0.192，z = 0.041 | 3–6 s | −0.764 至 +0.750 | −0.652 至 +0.641 |

圆柱第一探针的 8 次正向过零给出 7 个完整周期。对过零时刻作线性插值后，平均周期为 0.3956 s，St = D/(UT) = 0.2022。锥形体两个探针在所测窗口均未过零。该结论限于这两个测站、工况和网格。流线按瞬时速度积分，示踪粒子在显示时钟上采样当前速度，用户可独立控制两者。

## Ahmed 25° 粗网格

[默认算例](http://127.0.0.1:8741/volume-preview.html?case=ahmed)参考全尺寸 Ahmed 体，长 1.044 m、宽 0.389 m、高 0.288 m，离地间隙 0.050 m。空气入口 40 m/s，运动黏度 1.5 × 10⁻⁵ m²/s。车头近似圆角、体素车身、固定无滑移地面、滑移顶面、周期展向。当前模型省略支撑杆，网格无法解析高雷诺数壁面湍流，未使用经验证的湍流闭合。风洞宽度和高度取 1.87 m 和 1.40 m。[试验几何和工况](https://www.eccomas2016.org/proceedings/pdf/10023.pdf) · [ERCOFTAC 研讨会](https://www.ercoftac.org/downloads/sig15/report_9th_sig15_workshop_darmstadt_ercoftac_bulletin_no55_2002.pdf)

96 × 40 × 64 个正交拉伸单元。车尾和近尾迹的流向格宽约 16.8 mm，至远下游可达 589 mm。车底间隙内的垂向格宽约 9.45 mm，车身侧缘的展向格宽约 7.73 mm。动量通量、压力修正、表面力、VTR 导出和页面网格线均使用各轴实际边界坐标。此布局沿三个坐标轴拉伸，局部细格会延伸为贯穿截面的网格带。

检查第 1536 步的全部 231,922 个流体单元。用 VTR 原始交错面速度按各自格宽独立重建散度，最大值为 0.7513 s⁻¹，步接受限值为 1.5 s⁻¹。出入口流量之差约 −1.35 × 10⁻⁶ m³/s，全域散度体积分与外边界净流量之差约 1.0 × 10⁻¹⁷ m³/s。

在车尾后方 80 mm 的对称面，取风洞数据文件中全部 24 个高度（28–538 mm）的平均轴向速度。数值模型从静止推进至 0.8 s，在 (0.4, 0.8] s 每隔 0.004 s 读取一次速度，总计 100 个瞬时场。按物理坐标在单元中心线性插值至测点，等权平均。测点 RMS 差为 **15.50 m/s（38.75% 来流速度）**，前后两个半窗的 RMS 差分别为 15.70 和 15.31 m/s。一个明显偏差在离地 78 mm 处，实验为 −13.19 m/s，这版求解得到 +0.82 m/s。模型在这个位置漏掉了回流。数值 Cd 在同一时间窗的均值约 0.488，参考面积 0.389 × 0.288 m²。现有定量证据支持继续用此算例暴露误差，尚不足以用作整车阻力预测。[Lienhart 与 Becker 原论文](https://doi.org/10.4271/2003-01-0656) · [原作者署名测量数据的固定版本镜像](https://github.com/yalcinkayaefe0/ahmed-body-cfd/blob/ad8d92ef223d9284567f7887bff44e2b78bdec87/data/ercoftac/ahmed-25-xp080-yz.dat)

同工况新增 Smagorinsky 和二次壁面的 A/B。对全部 840 个风洞测点检查可区分中线回流改善和完整截面误差。详见[匹配采样和三截面对照](wake-loading-les.md)。

## 复算

在技能目录执行。测点文件采用实验坐标，x 从车尾起算，z 表示离地高度；求解域的 x 从入口起算，y 表示离地高度。示例读取求解坐标 x = 3.212 m、z = 0.935 m 的轴向速度垂向剖面。

```sh
python3 scripts/cylinder_case.py --fine /tmp/cylinder-fine.json
cargo run --release --features refined-volume --example wake_probes -- /tmp/cylinder-fine.json 4800 .39 .55 .192 .041 > /tmp/cylinder-probes.csv
cargo run --release --features refined-volume -- --stl web/samples/tapered-block-mm.stl --scale-to-m .001 --case-only > /tmp/tapered-fine.json
cargo run --release --features refined-volume --example wake_probes -- /tmp/tapered-fine.json 8000 .45 .60 .20 .041 > /tmp/tapered-probes.csv
cargo run --release --features wide-span --example wake_profile > /tmp/ahmed-profile.csv
gzip -dc web/samples/ahmed-25.vtr.gz > /tmp/ahmed.vtr
python3 scripts/check_field_export.py /tmp/ahmed.vtr
```

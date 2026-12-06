# 三维尾迹、升阻力频谱与壁面精度

本文的 Ahmed 测量对照使用历史解析外形（无支撑杆）。新版公开源模型、四支撑杆与当前算例见[几何来源](external-accuracy/ahmed-source.md)。

## Ahmed 体与风洞

后续用相同单元预算单独比较 SGS 强度、壁面梯度、离地间隙、圆鼻和尾流区网格，并沿车顶追踪误差出现的位置。[风洞对照和优化优先级](external-accuracy/ahmed-attribution.md)

在同一个 25° Ahmed 体上，从静止计算到 0.80 s，来流 40 m/s，96 × 40 × 64 拉伸网格，固定地面，展向周期。每步接受条件为最大单元散度 ≤ 1.5 s⁻¹。在 (0.40, 0.80] s 每 80 步取一个三维场，共 100 个场。三种配置采用相同的批次和采样顺序。对各测面 840 个 LDV 测点做物理坐标插值和面积加权。中线指标对 24 个高度等权。三组都省略了风洞支撑杆。[逐测面误差、半窗漂移和数据校验值](external-accuracy/ahmed-sgs-comparison.json) [基线工况、测量来源和坐标转换](external-accuracy/README.md)

| 模型和壁面 | 中线 U 的 RMS 误差，80 mm | 测面 U 的 RMS 误差，80 / 200 / 500 mm | 78 mm 高度的 U，实测 −13.19 m/s | 平均 Cd |
|---|---:|---:|---:|---:|
| 分子黏性，线性壁面 | 15.21 m/s | 8.76 / 8.46 / 6.15 m/s | +0.70 m/s | 0.489 |
| Smagorinsky，线性壁面 | 14.53 m/s | 9.57 / 10.02 / 8.29 m/s | −4.95 m/s | 0.454 |
| Smagorinsky，二次壁面 | 14.69 m/s | 9.55 / 10.07 / 8.41 m/s | −6.51 m/s | 0.452 |

Smagorinsky 在中线测出了回流，但三个完整测面上的 U 误差都增大了，因此预览保留原默认设置。Cd 使用 0.389 × 0.288 m² 的参考面积，本次对照缺少同装置实测力。声源强度还需要独立的实验载荷或声压标定。现有测量支持用这些算例做误差诊断。

在工况中设置 `"turbulence":{"model":"smagorinsky","coefficient":0.12}` 启用静态亚格子模型。每个流体单元用实际三向格宽乘积的立方根作为滤波宽度，在交错面和边上离散对称应力。每个单元多用 4 字节存涡黏度，当前 Ahmed 网格增加 0.94 MiB。几何边界的亚格子切应力取零，壁面使用分子黏性。模型限于三维等温拉伸网格，粗网格近壁仍缺少经验证的壁面模型。运行时检查对流、分子黏性与亚格子扩散的显式步长限值，超限批次回滚。制造解覆盖剪切、刚体旋转和回滚。

可单独设置 `"wall_flux":"quadratic"`。邻壁流体条带宽度为 h，后一条带宽度为 rh，切向面速度平均值为 u₀、u₁。对二次多项式的两个条带积分，得到从壁面指向流体的导数 h∂u/∂n = 2u₀ + [(4+2r)u₀−2u₁]/(1+r)²。动量预测和固体受力使用同一导数。缺少第二个可用条带时使用局部单条带闭合。制造解分别检查不等宽条带的壁面预测和各方向的压力、黏性力。

Apple M2 Pro 原生端另做短程冷启动计时。两组各预热一次，交替顺序跑三对，每次新建进程和求解器，640 步，每批 8 步，读回四个三维场。基线总耗时中位数 9.46 s（8.63–9.74 s），Smagorinsky 为 9.78 s（9.57–10.19 s）。该计时包含初始化，样本范围重叠，不能由此推算长程每步开销或浏览器速度。

## 圆柱频谱和接收点

5 mm 体素圆柱，直径 0.08 m，来流 1 m/s，Re = 100。三维求解器逐步积分物体所受 Fx、Fy，按物理展向长度输出 N。展向贯穿周期边界，该工况用于测试以平面脱涡为主的非稳态流动。在第 2401–6496 步取 4096 点，Δt = 0.00125 s，频率分辨率 0.1953125 Hz。去均值并加周期 Hann 窗后，Fy 主峰 2.5391 Hz，Fx 主峰 5.0781 Hz，升力对应 St = 0.2031。两个主峰在这些 FFT 分箱上满足两倍频关系。SciPy 对同一记录的单边功率谱复算，升力和阻力谱的相对 L2 差均小于 4 × 10⁻¹⁵。载荷幅值仍需网格收敛和独立测力对照。

页面可导出逐步 Fx、Fy 的 CSV 及含频谱、工况、投影检查的 JSON。稳态模式同时监视两方向的力。声学后处理用 −(nₓ dFx/dt + nᵧ dFy/dt) 计算 x–y 平面上自由场紧致偶极的远场辐射，保留传播时延。方向改变可复用已存的双分量载荷。旧轴向记录缺少 Fy 时，离轴声压需要重新计算 CFD 载荷。FLOW-01 麦克风的实验比较单独使用测得的信号。[麦克风数据与误差范围](heat-front-microphones.md)

## 可复现的初场扰动

在等距三维体素工况中加入 `"wake_pulse":{"center_xy_m":[0.39,0.205],"radius_m":0.04,"peak_speed_m_s":0.03}`。这个局部涡只写入初场，其后由 MAC 时间推进。速度取角点紧支撑流函数的离散旋度，沿展向重复。验证包括域边界、实体接触、离散散度与初场输运限值。

原锥形体在 5 mm 网格上，x = 0.45 和 0.60 m，y = 0.20 m，z = 0.041 m 的横向探针，3–10 s 内两处均无正向过零。上述扰动仍给出零次。10 mm 网格在相同物理时窗从静止出发，两处有 12 和 13 次正向过零，施加扰动后为 16 和 15 次。两级各用与其分辨率配套的时间步和体素几何。该结果说明这次粗格振荡存在明显分辨率敏感性。查看稳定可复现的交替脱涡可选 Re 100 圆柱。

## 热锋面

`thermal.advection_scheme = "muscl_mc"` 启用 monotonized-central 限制器，沿用现有的多维有界重构和守恒面通量。在 1 cm 网格、0.50 s 暖风道算例中，一阶迎风、MUSCL-minmod、MUSCL-MC 的 10–90% 温度锋宽分别为 14.71、7.21、4.73 cm，对 80 倍细化的一维参考解的剖面 RMSE 分别为 2.08、1.17、0.85 K。参考锋宽 1.74 cm。Chrome WebGPU 实测 MC 锋宽 4.733 cm；原生回归同时检查单调性、温度范围和能量平衡。默认仍为现有 minmod，旧输入缺省时保留一阶。[参考解、初始条件和计时边界](heat-front-microphones.md)

## 复算

在技能目录执行。LDV_DIR 指向[基准说明](external-accuracy/README.md)列出的四份原始风洞数据，OUT 为已有输出目录。各配置的两个半窗、三分量误差、回流面积和数据校验值由比较脚本导出。

```sh
python3 scripts/ahmed_case.py --legacy-analytic "$OUT/les.json" --smagorinsky .12
python3 scripts/ahmed_case.py --legacy-analytic "$OUT/wall.json" --smagorinsky .12 --quadratic-wall
cargo build --release --features wide-span --example validation_windows
python3 scripts/ahmed_case.py --legacy-analytic "$OUT/baseline.json"
for model in baseline les wall; do
    casefile="$OUT/$model.json"
    target/release/examples/validation_windows "$casefile" "$OUT/$model/ahmed" 8000 50 80
    python3 scripts/external-accuracy/compare.py "$OUT/$model" "$LDV_DIR" --case ahmed
done

python3 scripts/cylinder_case.py --fine "$OUT/cylinder.json"
jq '{format:"lightweight-cfd-run-v1",case:.,steps:6496}' "$OUT/cylinder.json" > "$OUT/run.json"
echo '{"first_step":2401,"samples":4096}' > "$OUT/window.json"
cargo run --release --features refined-volume -- --loading "$OUT/run.json" "$OUT/window.json" > "$OUT/loads.json"

cargo build --release
python3 scripts/check_thermal_front.py
```

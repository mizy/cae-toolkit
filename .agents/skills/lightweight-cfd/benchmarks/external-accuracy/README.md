# 三维 MAC 与独立 CFD、风洞测量的精度对照

后续汽车空气动力学工况按[逐场景验证顺序](validation-sequence.md)推进。该页记录每一项的参考数据、验收量和当前状态。

本文的 Ahmed 测量对照使用历史解析外形（无支撑杆）。新版公开源模型、四支撑杆与当前算例见[几何来源](ahmed-source.md)。

2026-12-04，在 Apple M2 Pro 上用 Rust/wgpu 原生内核冷启动重算。有限跨度方块用于检查三维速度、压力和载荷。25° Ahmed 体用于检查真实高雷诺数尾迹。两例均通过工程场导出口采样。本文数字用于量化 MAC 离散和后处理的误差，AI 初场、训练、浏览器性能另行评测。

后续已将均匀网格的二次黏性通量与表面阻力积分对齐，并验证第二种缝宽与偏置位置。[当前内核、误差分解和双端计时](wall-flux.md)

## 有限跨度方块

使用 AI 留出几何 `block_unseen`。计算域 0.96 × 0.40 × 0.08 m，障碍物范围为 (0.32–0.46, 0.16–0.26, 0.01–0.07) m。均匀入口 0.020 m/s，ρ = 1 kg/m³，ν = 0.002 m²/s，以块高 0.10 m 计 Re = 1。上下壁滑移，展向周期，障碍物无滑移。几何面恰好落在两级 MAC 网格的面上，消除了加密时外形变化的影响。周期拼接后的两块体之间有 20 mm 通道，10 mm 网格只有两层单元，5 mm 网格有四层。

独立参照用 NGSolve 求稳态不可压 Navier–Stokes 方程。贴体四面体网格采用二次速度、一次压力的 Taylor–Hood 元。利用展向镜面对称计算半域，在两个对称面令法向速度为零、切向自由，重建整域时翻转法向分量。FEM 出口采用自然应力条件，MAC 出口给定参考压力并外推速度，两种开边界的离散有差异。五级独立网格检查数值敏感性，最细半域有 31,556 个四面体、167,311 个自由度，Picard 最后一次相对更新为 4.4 × 10⁻¹⁰。总阻力由壁面自由度的动量反力求得，压力阻力由壁面积分求得。[独立参照实现](../../scripts/external-accuracy/block_fem.py) · [NGSolve 方程与反力方法](https://docu.ngsolve.org/latest/i-tutorials/unit-3.2-navierstokes/navierstokes.html)

MAC 两网格均从静止运行 30 s，步长分别为 0.005 和 0.00125 s，每步最大散度容差 4 × 10⁻⁵ s⁻¹。在 (24, 27] s 与 (27, 30] s 各取六帧，以下为后一窗。10 mm 和 5 mm 的两窗全域速度向量 RMS 差各为来流的 0.027% 和 0.026%。5 mm 两窗压降变化约 0.013%，下半面份额变化 0.0026 个百分点。

| 同一物理量 | 最细 FEM | 10 mm MAC | 5 mm MAC |
|---|---:|---:|---:|
| 0.10 至 0.86 m 截面平均静压降 | 2.2434 mPa | 2.1488 mPa（−4.22%） | 2.2016 mPa（−1.86%） |
| 0.48 m 截面下半部的有符号流量占比 | 56.140% | 56.019%（−0.121 个百分点） | 56.092%（−0.048 个百分点） |
| 方块中段两侧窄缝的合计流量 | 0.9517 mL/s | 1.5032 mL/s（+57.95%） | 1.1140 mL/s（+17.05%） |
| 整块的轴向阻力 | 71.775 µN | 66.006 µN（−8.04%） | 68.349 µN（−4.77%） |
| 全流体域速度向量 RMS 差 / 来流速度 | — | 1.46% | 0.65% |
| 全流体域压力 RMS 差 / 参考压降 | — | 2.69% | 1.42% |
| 距块面 20 mm 内的速度 RMS / 来流、压力 RMS / 参考压降 | — | 3.74%、5.74% | 1.66%、4.69% |

每级分别在其全部湿单元中心直接评价连续 FEM 场，压力统一减去 0.86 m 截面均值。分流和缝流使用轴向 MAC 面速度。平均场保留了相邻两面速度的算术平均，利用已知入口递推还原各面，再校核封闭面速度与每一截面的质量流量。额外导出 10 mm 网格 30 s 的原始 VTI，递推值与实际存储的全部轴向面速度最大绝对差为 5.03 × 10⁻⁸ m/s。直接读面的瞬时缝流为 1.50318 mL/s。窄缝测站为 x = 0.39 m、y = 0.16–0.26 m、z = 0–0.01 与 0.07–0.08 m。FEM 用 0.5 mm 面积求积计算缝流。缝流仅占总入口流量的约 0.15%，所以整体流量吻合时局部相对误差仍可很大。

FEM 最后两级的压降和总阻力均相差约 0.13%，缝流相差 1.50%，压力阻力相差 2.69%；在 5 mm MAC 中心上，两个参照压力场的 RMS 差为参考压降的 0.96%。这些是加密敏感性，细小压力差和阻力分项的可信位数受此限制。完整分量、湿单元数、时间窗及网格列表见[方块测量结果](block-comparison.json)。

![展向 37.5 mm 截面的贴体 FEM、5 mm MAC 和差场](block-fields.png)

### 同网格的壁面试验

在单独构建的均匀网格内核中，只改障碍物展向壁面对切向速度的黏性扩散。原公式用镜像速度施加无滑移，新公式由壁面零速度和两个湿面速度拟合二次曲线。平流通量、压力投影、网格、步长和停止时间均沿用基线。本次不含计时对照。[可重放的 WGSL 改动](../../scripts/external-accuracy/span-wall.patch)

| 相对 FEM 的误差 | 10 mm 基线 → 试验 | 5 mm 基线 → 试验 |
|---|---:|---:|
| 窄缝流量 | +58.0% → +19.9% | +17.1% → +7.5% |
| 压降 | −4.22% → −3.92% | −1.86% → −1.77% |
| 原表面力读数 | −8.04% → −11.59% | −4.77% → −6.83% |
| 对试验场计入新增壁面黏性动量通量后的阻力误差 | −7.66% | −4.63% |

由压力和各壁面剪切重建的基线力，与内核原读数一致，相对差小于 5 × 10⁻⁶。试验场继续使用原有的表面剪切公式会漏计已加进动量方程的壁面通量。上表末行在离线后处理中，按每个实际修改过的 MAC 对偶面的等量反作用补上这一项。独立的稳态控制体动量收支估算给出基线阻力 68.75 / 70.44 µN（10 / 5 mm）。该估算使用截面平均压力与轴向动量输运，在此滑移、周期、近稳态案例中忽略储存项和截面积分后趋零的轴向黏性项。窗口平均速度平方也近似了平均平方。壁面处理、尖角处压力采样、表面力积分仍有优化空间。

首先把近壁黏性通量与剪切载荷的实现对齐，再在其他缝宽、不同朝向和倾斜壁上验证，把缝流、压降和总力同时纳入验收。这次 A/B 只改变展向黏性项，其余方向、拉伸网格、高 Re 稳定性和性能收益均需另测。默认求解器继续使用基线。

## 25° Ahmed 体风洞

对原生 96 × 40 × 64 拉伸网格从静止推进至 0.8 s。对 (0.4, 0.6]、(0.6, 0.8] s 各取 50 帧。按车尾 x = 3.132 m、展向中心 0.935 m、地面为零对齐测量坐标，三线性插值到每个激光测速点。试验的 (轴向、横向、向上) 对应本求解器的 (u, w, v)。选取车后 80、200、500 mm 三个完整矩形，覆盖横向 ±400 mm、离地 28–538 mm，每面 840 点、0.408 m²。面均值用非均匀测点的梯形面积权重。回流面积按测点的时间平均轴向速度是否为负加权估算，未测矩形外的区域不参与统计。[ERCOFTAC 实验说明](https://www.ercoftac.org/downloads/sig15/report_9th_sig15_workshop_darmstadt_ercoftac_bulletin_no55_2002.pdf) · [作者署名原始测量表的固定版本镜像](https://github.com/yalcinkayaefe0/ahmed-body-cfd/tree/ad8d92ef223d9284567f7887bff44e2b78bdec87/data/ercoftac)

| 车尾后距离 | 轴向 / 横向 / 垂向 RMS 误差 (m/s) | 平均轴向速度亏损，风洞 / MAC (m/s) | 回流面积占比，风洞 / MAC |
|---|---|---|---|
| 80 mm | 8.76 / 2.58 / 4.04 | 6.13 / 9.55 | 8.04% / 10.00% |
| 200 mm | 8.46 / 2.02 / 4.50 | 4.21 / 8.22 | 0.00% / 4.85% |
| 500 mm | 6.15 / 1.89 / 2.53 | 2.59 / 5.51 | 0.00% / 0.00% |

来流 40 m/s。80 mm 测面上，风洞最低平均轴向速度为 −13.50 m/s，MAC 为 −4.89 m/s。200 mm 处，实验最小值已恢复至 +1.87 m/s，MAC 仍有回流。三个测面的两半窗轴向 RMS 差仅为 0.80、0.85、0.63 m/s，远小于与风洞的差异。较长时间平均对湍流统计仍有意义。[各面逐分量、半窗口及数据校验值](ahmed-comparison.json)

![三个横截面的风洞、MAC 和差场，白线为平均轴向零速线](ahmed-wake.png)

纵向中心面给出了可复查的位置。距车尾 −1442 mm（车头前 398 mm）的轴向剖面 RMS 差为 1.11 m/s。车尾后 38 mm、离地 28 mm 处实测 +42.75 m/s，MAC 仅 +10.14 m/s。后方 188 mm 同高度实测 +29.42 m/s，MAC 为 −0.30 m/s。优先复现车底流出速度、斜背和后缘分离，再看尾迹恢复。建议按相同单元预算逐项试验车底/后缘局部网格分配、壁面几何和近壁/湍流处理，每次比较上述剖面和三个独立测面；现有证据无法分离各因素的贡献。试验支撑杆、开放试验段与当前无支撑杆、滑移顶面、周期展向的设置也有差异。[风洞与数值域的配置](https://www.sciencedirect.com/science/article/pii/S0045793011001885)

整车力用同一时间窗采样，参考面积 0.389 × 0.288 m²，给出 Cd = 0.489。Guilmineau 等对 25° 体的 IDDES 结果为 0.382，并单列了两项不同实验的 Cd。该文几何包含安装支撑，这个数值仅作独立 CFD 量级对照。此次 LDV 数据表提供速度和湍动统计，Ahmed 体的压力场和同装置阻力仍待独立验证。[Guilmineau 等，表 2](https://www.eccomas2016.org/proceedings/pdf/10023.pdf)

## 复算

在 `.agents/skills/lightweight-cfd` 下执行。Python 环境使用 `ngsolve==6.2.2608`、NumPy、SciPy 和 Matplotlib。MAC 三个网格分别用对应的 Cargo feature 构建；A/B 在临时源码副本中应用补丁。以下示例将输出写入新目录。两份比较 JSON 和图片由同一分析脚本生成。

```sh
out=$(mktemp -d)
node scripts/field-feedback/cases.mjs "$out/cases"
cargo run --release --example validation_windows -- "$out/cases/block_unseen.json" "$out/block-10mm" 4800 6 100 .00004
cargo run --release --example validation_windows --features refined-volume -- "$out/cases/block_unseen-fine.json" "$out/block-5mm" 19200 6 400 .00004
python3 scripts/ahmed_case.py --legacy-analytic "$out/ahmed-historical.json"
cargo run --release --example validation_windows --features wide-span -- "$out/ahmed-historical.json" "$out/ahmed" 8000 50 80

python scripts/external-accuracy/block_fem.py "$out/fem-1" .060 .017
python scripts/external-accuracy/block_fem.py "$out/fem-2" .042 .010
python scripts/external-accuracy/block_fem.py "$out/fem-3" .032 .0065
python scripts/external-accuracy/block_fem.py "$out/fem-4" .026 .0048
python scripts/external-accuracy/block_fem.py "$out/fem-5" .022 .0034

mkdir -p "$out/wall/examples"
cp -R src vof Cargo.toml Cargo.lock build.rs "$out/wall/"
cp examples/validation_windows.rs "$out/wall/examples/"
patch -d "$out/wall" -p1 < scripts/external-accuracy/span-wall.patch
cargo run --release --manifest-path "$out/wall/Cargo.toml" --example validation_windows -- "$out/cases/block_unseen.json" "$out/block-wall-10mm" 4800 6 100 .00004
cargo run --release --manifest-path "$out/wall/Cargo.toml" --features refined-volume --example validation_windows -- "$out/cases/block_unseen-fine.json" "$out/block-wall-5mm" 19200 6 400 .00004

data_url=https://raw.githubusercontent.com/yalcinkayaefe0/ahmed-body-cfd/ad8d92ef223d9284567f7887bff44e2b78bdec87/data/ercoftac
mkdir -p "$out/ldv"
for name in xp080-yz xp200-yz xp500-yz y000-whole; do
  curl -fLsS "$data_url/ahmed-25-$name.dat" -o "$out/ldv/ahmed-25-$name.dat" || exit 1
done
python scripts/external-accuracy/compare.py "$out" "$out/ldv"
```

原生采样复用 `Solver::from_case`、`advance_batch` 和 `volume_frame`。新训练检查点应在隔离的几何上分别比较校正前误差、相同验收标准下的推理加校正总耗时，以及校正后与独立参考场和后处理量的差异。把本页的风洞和留出方块保留为验证数据，可以区分预测器更接近 MAC 与物理误差减小这两种进展。

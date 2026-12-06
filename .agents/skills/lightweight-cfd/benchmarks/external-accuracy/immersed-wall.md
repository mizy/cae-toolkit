# Ahmed 25° 曲面壁面与风洞对照

默认原生和 WebGPU 工况都使用同一份已定位的 Ahmed STL。圆鼻、斜背、车底和四根支撑参与动量计算。切换查看实体掩码只改变显示。当前粗网格改善了斜背与圆鼻处的壁面速度约束，但三个下游测面的风洞误差均增大。[标准几何与工况](ahmed-source.md)

## 一个时间步怎样使用真实表面

1. 建立工况时，用拉伸网格切分 STL 三角面。每个单元内按表面朝向分组，累加面积，并把代表点放回该组的真实三角面。28,626 个三角面产生 4,161 个求解点，总面积 1.542498 m²。四根支撑与地面重合的底面共 0.002822 m²，由风洞地面边界处理。
2. 每步先算动量预测速度，再把周围 MAC 面速度按真实位置插值到壁面点。按该点的代表面积、网格尺度和邻点覆盖程度计算减速冲量，按同一插值权重和各面控制体积传回面速度。圆鼻或斜背在一个单元内移动时，权重也随之变化。
3. 在全计算域做压力投影并检查最大单元散度。车身内部保留计算用的虚拟流体，物理流场只解读外侧。阻力和升力取实际施加于流体的冲量的反作用。该正则化方法在相邻网格面上分布边界作用，一次投影前施力仍允许有限滑移和穿透。瞬态反作用包含对虚拟流体的影响；当前没有独立的车身表面压力或同装置测力验证。

时间推进复用 `Solver::from_case` 与 `advance_batch`。旧工况不含 `immersed_wall` 时沿用体素壁面。此实现面向有注册 STL 和物理网格坐标的静止等温单相工况。[面积求积](../../scripts/stl_wall_quadrature.py) · [MAC 插值与反向分配](../../src/immersed_boundary.rs) · [共享 GPU 施力内核](../../src/immersed_boundary.wgsl)

## 壁面误差和质量守恒

入口 40 m/s，网格 96 × 40 × 64，时间步 50 µs。分别从静止运行至第 1,536 步，在 0.0768 s 的快照上，用独立于施力点的 STL 三角面积分和原始交错面速度测量残余。表中为面积加权 RMS，单位为入口速度的百分比。理想静止无滑移壁面的两列均为零。[独立审计脚本](../../scripts/external-accuracy/immersed_wall_audit.py)

| STL 区域 | 法向 · 体素 | 法向 · 曲面 | 切向 · 体素 | 切向 · 曲面 |
|---|---:|---:|---:|---:|
| 全部暴露表面 | 2.39% | 1.67% | 16.66% | 1.90% |
| 圆鼻 | 5.14% | 4.01% | 18.08% | 3.41% |
| 车顶 | 0.09% | 0.97% | 25.43% | 1.43% |
| 25° 斜背 | 2.98% | 0.63% | 7.47% | 1.58% |

全部暴露表面的绝对法向通量积分占入口流量的比例从 0.464% 升至 0.638%，带符号净通量占比从 0.075% 降至 0.037%。整车 RMS、绝对通量积分、带符号通量对局部穿透的权重不同。旧工况约 84.2% 的 STL 面积所处单元被体素掩码标为实体，整片车顶都在其中。

曲面算例的进出口流量相对差为 1.41 × 10⁻⁸。计入车内虚拟流体的最大单元散度为 1.223 s⁻¹，低于同一验收限值 1.5 s⁻¹。全域离散质量守恒与真实 STL 表面的穿透量分别检查。

另用一个低速斜壁棱柱稳态算例检验亚网格敏感性。沿斜面的法向位移分量为 1.789 mm，两次体素掩码完全相同，均含 192 个实体单元。两次均在 1,760 步通过稳态判据，MAC 面速度最大差为 0.0530 m/s，阻力差 −1.83 µN，升力差 +13.47 µN，超过两次稳态窗口内的波动。独立的离散冲量测试还检查了 GPU 报告载荷与流体实际获得的动量变化。[亚网格移动复验](../../scripts/external-accuracy/immersed_wall_control.py)

## 风洞中的尾流

在相同网格、STL、入口、外边界、时间步和散度限值下，从静止推进至第 16,000 步。在 (0.4, 0.8] s 取 100 个速度场求平均。车尾后每个测面有 840 个 LDV 测点。下表为流向速度的面积加权 RMS 误差。Cd 按车身迎风面积 0.389 × 0.288 m² 归一化，列出求解值供复算。[ERCOFTAC 工况与原始测点](README.md#25-ahmed-体风洞)

| 壁面与湍流选项 | 80 mm (m/s) | 200 mm (m/s) | 500 mm (m/s) | 平均 Cd |
|---|---:|---:|---:|---:|
| 体素 | 10.07 | 9.60 | 7.38 | 0.530 |
| STL 曲面 | 12.56 | 11.90 | 9.12 | 0.753 |
| 体素 + 静态 Smagorinsky 0.12¹ | 9.78 | 10.34 | 8.08 | 0.501 |
| STL 曲面 + 静态 Smagorinsky 0.12 | 17.15 | 16.89 | 16.05 | 0.843 |

¹ 体素 Smagorinsky 行沿用同一注册 STL 的[历史复算](ahmed-source.md)。其余三行在本次审查中重跑。原生长时间窗使用源指纹 `fnv1a64-fc5a38b46107c4b4`。补入 GPU 冲量单测后，发布预览的源指纹为 `fnv1a64-9dbd1889dd939e44`，默认算例第 1,536 步的原始交错速度、压力、散度及坐标数组逐字节一致。

车尾前 562 mm、车顶正上方 25 mm 处，实验轴向速度为 +43.24 m/s。无 SGS 的体素结果为 −10.59 m/s，曲面结果为 −6.60 m/s，仍给出相反流向。车尾后 200 mm 处，实验测区回流面积为 0%，两种方法分别给出 2.33% 和 6.86%。下一轮可固定工况和湍流选项，比较圆鼻至车顶的近壁分辨率与施力带宽，看分离位置、车顶速度符号及下游三面误差能否同时改善。

## 复算

在技能目录中运行，Python 需带 NumPy、VTK、SciPy 和 Matplotlib。`LDV_DIR` 指向[固定版本测量数据](https://github.com/yalcinkayaefe0/ahmed-body-cfd/tree/ad8d92ef223d9284567f7887bff44e2b78bdec87/data/ercoftac)的本地目录。

```sh
out=$(mktemp -d)
python3 scripts/ahmed_case.py "$out/curved.json"
python3 scripts/ahmed_case.py "$out/voxel.json" --voxel-wall
cargo build --release --features wide-span --bin lightweight-cfd --example validation_windows
for wall in curved voxel; do
    target/release/lightweight-cfd --case "$out/$wall.json" --steps 1536 --vtr > "$out/$wall.vtr"
    target/release/examples/validation_windows "$out/$wall.json" "$out/$wall/ahmed" 8000 50 80
    python3 scripts/external-accuracy/compare.py "$out/$wall" "$LDV_DIR" --case ahmed
done
python3 scripts/external-accuracy/immersed_wall_audit.py "$out/curved.vtr" --voxel "$out/voxel.vtr"
```

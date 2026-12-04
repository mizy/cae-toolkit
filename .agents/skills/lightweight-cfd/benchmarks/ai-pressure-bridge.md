# 轻量 CFD 和 AI 场模型的数据交换

轻量 CFD 给训练器提供带单位、工况和守恒检查的瞬态场。AI 在新工况下只读取几何、物性、边界、初始帧和指定的预测时刻。AI 模型在 Python/PyTorch 中运行。生成的速度初场可以直接交给原生或浏览器的 Rust 稳态求解器。

## 数据与适用范围

首批训练数据来自同一个分流风道。计算域在展向恒定，横截面有 96 × 40 个单元，介质为等温不可压单相流，两端定压，壁面无滑移。训练压差为 0.12、0.20、0.28 Pa，各有 6 帧，物理时刻为 0、0.2、1、3、8、12 s。模型用三个完整工况训练，另外三个完整工况用于测试。每份 NPZ 的 `cfd_manifest` 保存实际 CFD 工况、求解器版本、时间步、源 VTI 摘要、压差参考和散度检查信息。输入参考量为 L = 0.96 m、U = 0.25 m/s。

每个流体位置都有速度三分量和相对出口压力的标签。平面模型的展向速度为零，8 个重复展向层只取一个代表面。压力使用运动学表压换算成 Cp，保留大出口参考压力下的小压差。每个 NPZ 还含壁面位置、面积、法向、边界类型与控制历程。壁面剪切和载荷标签缺省。训练数据反映当前网格与物理模型的离散解。跨几何、三维外流、多相和传热预测初场需要另行验证。AI 项目对全三维定速入口轨迹另有 VTI 导入入口。[AI 数据契约](../../ai-cfd-solver/references/case-format.md)

## 从工况生成训练样本

从轻量 CFD 技能目录执行。Python 环境需要 NumPy、SciPy、VTK 和 PyTorch，两个技能保持相邻目录。先用 `cargo build --release` 构建命令行。对每个训练工况运行以下命令，替换输入路径和输出目录。

```sh
mkdir -p /tmp/cfd-series
for step in 0 40 200 600 1600 2400; do
  target/release/lightweight-cfd --case train-case.json --steps "$step" --vti > "/tmp/cfd-series/$step.vti"
done
python scripts/ai_pressure_bridge.py export /tmp/cfd-series/{0,40,200,600,1600,2400}.vti \
  --length-m .96 --speed-m-s .25 --output train-case.npz
```

交付的训练包可以直接用于以下命令。训练包包括三份样本和一份带 SHA-256 的清单。训练器使用体场监督，按已有标签训练。[AI 训练入口](../../ai-cfd-solver/scripts/ai_cfd.py)

```sh
unzip /path/to/pressure-training.zip -d /tmp/pressure-training
python ../ai-cfd-solver/scripts/ai_cfd.py train /tmp/pressure-training/train-*.npz \
  --width 32 --side 6 --samples 256 --epochs 240 --lr .001 --checkpoint /tmp/pressure.pt
```

## 从预测场得到经过 CFD 检查的解

```sh
python scripts/ai_pressure_bridge.py solve target-case.json /tmp/pressure.pt \
  --steps 0 40 200 600 1600 2400 --length-m .96 --speed-m-s .25 --output ai-run.json
target/release/lightweight-cfd --steady target-case.json > cold-run.json
python scripts/check_ai_bridge.py cold-run.json ai-run.json --reference-steps 6000
```

`solve` 自动生成零步查询场。它用体场预测的两个面内速度拟合流函数，固体与上下壁各自满足零法向通量约束。离散旋度给出 MAC 面速度。压力由 CFD 的定压边界和压力投影求解。Rust 检查目标工况、格距、掩码、散度和输运稳定性，物理步计数从零开始。随后逐步检查局部质量失衡，并用与冷启动相同的场量及工程量漂移判据停止。预测失败或热启动未达到稳态时，`solve` 使用原工况和原策略从静止重算并记录原因。如果重算也失败，命令返回失败。预测初场用于求稳态，研究从静止启动的真实瞬态时使用原始初值。

`predict` 子命令接受零步 VTI 和模型，按相同参数输出可复算的初场 JSON。无需在浏览器安装 PyTorch，选择稳态页的工况导入按钮即可读入该文件。最终记录包含模型和预测场摘要、实际初场、逐窗诊断及步进历史。[浏览器稳态页](http://127.0.0.1:8741/steady.html)

## 验证结果

在 Apple M2 Pro 的原生 Metal 后端，三个留出压差均通过同网格 FP64 稀疏直接压力求解器从静止推进 6000 步所得参考场的检验。表中速度和压力误差分别取所有面速度分量和所有流体单元的最大绝对差。出口流量误差为相对误差的绝对值。

| 留出压差 | 冷启动步数 | AI 初场步数 | AI 最终速度误差 | AI 最终压力误差 | AI 最终出口流量误差 |
|---|---:|---:|---:|---:|---:|
| 0.145 Pa | 2000 | 3400 | 0.000163 m/s | 0.00000284 Pa | 0.000046% |
| 0.175 Pa | 2000 | 2200 | 0.000353 m/s | 0.00000835 Pa | 0.000312% |
| 0.245 Pa | 2000 | 2000 | 0.000219 m/s | 0.00000715 Pa | 0.000724% |

在 0.175 Pa，核对速度的允许误差为 0.000395 m/s。AI 的最终速度误差约为冷启动误差的 3.2 倍，两者均通过此门槛。两个 GPU 运行期间的每步最大散度均低于工况上限 0.000400 s⁻¹。Chrome WebGPU 从同一可移植初场算到 2200 步，冷启动算到 2000 步，与原生一致。将浏览器的两个记录在原生重放，报告的出口流量差均为零。这些检查覆盖离散解，实验误差和网格无关性另需验证。

| 0.175 Pa 原生端启动方式 | 步数 | 从本地输入到稳态报告的中位耗时 |
|---|---:|---:|
| 从静止启动 | 2000 | 0.657 s |
| 链接的 AI 场模型 | 2200 | 2.284 s |
| 同几何样本的高斯径向基插值 | 900 | 0.350 s |
| 同几何样本的局部三次插值 | 700 | 0.303 s |

耗时为一次预热后，按轮换顺序运行三轮的中位数。外部模型计入 Python 进程启动、零步 VTI、读模型、推理、守恒映射和 CFD 求解。两种插值均计入本地样本读取、权重计算、映射和求解，使用五个预先收敛的稳态样本。外部模型用了三个瞬态轨迹，离线拟合耗时约 21 s。各方法的离线训练或样本生成耗时独立于表中单次运行时间。默认启动策略保持原样，外部模型按需选择。[逐项误差、原始计时和模型指纹](ai-pressure-bridge.json)

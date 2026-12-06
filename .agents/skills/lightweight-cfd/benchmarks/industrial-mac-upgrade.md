# 粗网格 MAC 精度改进与封闭风洞

## 功能

- `Solver::from_case` 在轴向风道用同一面开口面积构造动量通量、压力方程和质量验收。每个保留单元以实际流体体积换算散度。默认关闭体积分数小于 5% 的单元，导出保留和移除的体积，以及被关闭的共享面。切割单元的输运沿用显式时间推进并检查实际稳定数。贴壁剪应力用与流体体积和开口面积一致的等效平面，以及近壁采样距离估算。[切割几何格式与复算](external-accuracy/cut-geometry.md)
- `Solver::advance_batch` 继续使用原有散度门限和事务式批次回滚。有难收敛的轴向风道或封闭风洞时，用共享 MAC 压力系数做 FP32 PCG 回退。沿展向解三对角线，加上按实际开口计算的轴向截面校正。JSON 的 `projection_acceptance.fallback_steps` 记录实际通过回退接受的步数。
- `turbulent_wall.roughness_m` 开启平衡壁面应力。它用近壁切向速度与物理粗糙度计算壁面剪应力。当前主要验证用例为附着流直管，分离流仍需单独验证。
- `wind_tunnel` 用于固定壁面的三维试验段。地板、顶壁、侧壁可以分别指定 `slip` 或 `no_slip`，侧面法向通量恒为零。支持空试验段和带 Ahmed 原始 STL 的模型。当前风洞用等温速度入口和压力出口。浏览器工作台保留独立稳态与非稳态运行。

## 实测结果

| 对照 | 结果 | 适用范围 |
| --- | --- | --- |
| HVAC 直管，等流量，严格投影门限 | 体素壁面摩擦梯度 **0.288 Pa/m**，加入粗糙壁面应力后 **1.354 Pa/m**，实验 **2.100 Pa/m**。误差从约 86% 降到约 36%。 | 两个算例各接受 12,288 步。仍高于此前设定的 10% 工程误差门槛。 |
| HVAC 12.40D 双弯头，按实验直管去皮 | 二值体素 **2.289**，仅切割几何 **0.094–0.095**，同一切割几何加粗糙壁面 **0.594**，实验 **0.294**。 | 切割几何把原有严重高估改为低估。增加平衡壁面应力后又高估。相同几何的结果仍未达 15% 压损门槛。 |
| HVAC 两种双弯头间距，统一 Colebrook 去皮 | 切割几何短间距 **0.0166**、长间距 **0.0447**。实验拟合为 **0.257**、**0.222**。 | 两个预测的排序仍与实验相反。短间距时间步减半后接受 24,576 步，比较时刻与长间距相同，均为 5.418 s。 |
| FDA Re 500 切割喷嘴 | 0.655 s 时五组中心线速度误差约 **4.1%–9.4%**，近壁取压代理压差 **260.0 Pa**。二值体素基线为 **300.7 Pa**，四份公开压力记录为 **205.5–523.2 Pa**。 | 突扩压力精度仍未验证。切割版测试使用 0.04 ms 时间步，体素基线为 0.25 ms。 |
| 原先启动失败的 ASHRAE 严格和轴向加密网格 | 原生和 Chrome WebGPU 分别接受 **256、128 步**。严格工况峰值散度 **0.451 s⁻¹**，原门限 **0.567 s⁻¹**。 | 证明能通过原来的压力收敛门槛，压损实验比较另行验收。 |
| 封闭 Ahmed 数值风洞 | 原生和 Chrome WebGPU 同输入推进 **128 步**，实际触发 **2 步** PCG。浏览器核对了壁面切换、流场推进、压力和载荷显示，以及独立稳态模式启动。 | 有模型和空试验段的原生检查已覆盖。风洞阻力仍待同装置风洞测量验证。 |

高速风道直管和弯头试验源为 [ASHRAE RP-1682](https://doi.org/10.1080/23744731.2016.1268904)。喷嘴源为 [FDA 基准](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/benchmark-dataset-validating-computational-fluid-dynamic-cfd-simulation-blood-flow-through)。风洞算例参考已有 [Ahmed STL 来源](external-accuracy/ahmed-source.md)。这些结果使用各导出清单记录的源码版本。原生运行包含 GPU 初始化和字段导出，GPU 有共享负载，因此未确定整场提速或峰值显存差。

## 复算

从求解器目录运行。先构建对应格数的原生程序和浏览器包，再从现有 Ahmed 工况生成封闭试验段。

```sh
cargo build --release --features wide-span
wasm-pack build --release --target web --out-dir web/pkg-tunnel -- --features wide-span
jq '.wind_tunnel={floor:"no_slip",ceiling:"slip",sides:"no_slip"}' \
  web/samples/ahmed-25.json > /tmp/ahmed-closed-tunnel.json
target/release/lightweight-cfd --case /tmp/ahmed-closed-tunnel.json --steps 128 --vtr \
  > /tmp/ahmed-closed-tunnel.vtr
python3 scripts/check_field_export.py /tmp/ahmed-closed-tunnel.vtr
python3 -m http.server 8741 --bind 127.0.0.1 --directory web
```

浏览器入口为 `/volume-preview.html?case=wind-tunnel`。本地验证的原始 VTR、风洞输入和结果 JSON 在仓库根 `outputs/lightweight-cfd/industrial-benchmarks/improvements/`。压力双端回放和原始回归日志在同目录下的 `projection-fallback/`。

当前切割模型覆盖单入口单出口的轴向等温风道。单弯头的侧向出口、冷板的同侧进出口、冷热混合三通的独立侧向热入口，仍需要通用端口和能量方程耦合。DrivAer 与实验之间还存在测试装置和冷却几何差异。

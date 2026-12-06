# 三维轴向风道的切割单元几何

`cut_geometry` 在三维非均匀笛卡尔网格上提供流体体积分数和共享面开口面积分数。每个正向面只保存一份数据，两侧单元使用同一个几何面积。`voxel_body.solid_runs` 保存输入几何中体积为零的单元。Rust 在 GPU 初始化前验证索引、分数、端面开口和流体连通性。沿 −X 施加面积归一化的入口速度分布，沿 +X 施加出口参考压力。

| 字段 | 含义 |
| --- | --- |
| `minimum_fluid_fraction` | 小单元保留阈值，默认 `0.05`。低于阈值的单元在工作几何中关闭。 |
| `fluid_volume_fractions` | `[cell, fraction]`，`cell` 以 x、y、z 顺序递增。未列出的流体单元为 `1`。 |
| `positive_face_open_fractions` | `[cell, axis, fraction]`，`axis` 为 `0`、`1`、`2`。面由其负向单元持有。最后一列的 +X 面对应出口。 |
| `inlet_face_open_fractions` | `[row, fraction]`，`row` 以 y、z 顺序递增。 |

未列出的共享面在相邻两单元为流体时全开。±Y 外壁和相邻全固单元的面关闭。轴向风道由固体隔断计算域的周期 Z 接缝。关闭小单元时同步关闭其所有相邻面，保留区继续使用同一套离散通量。导出记录过滤前后体积、移除体积、关闭面数量和面积，以及端面有效面积。改变阈值会改变工作几何。复算写有这些稀疏字段的算例时会重新执行相同过滤。

## 几何和导出核对

从 `.agents/skills/lightweight-cfd` 运行。对非均匀笛卡尔网格使用原生 `--vtr` 导出。

```sh
python3 scripts/external-accuracy/cut_geometry_test.py
cargo test --lib cut_geometry

python3 scripts/external-accuracy/cut_pipe.py fda /tmp/cut-fda.json \
  --mesh uniform --dt 0.00004 --setup /tmp/cut-fda.setup.json
cargo run --release --features wide-span -- --case /tmp/cut-fda.json \
  --steps 8192 --vtr > /tmp/cut-fda.vtr
python3 scripts/external-accuracy/cut_field.py /tmp/cut-fda.vtr

python3 scripts/external-accuracy/cut_pipe.py hvac /tmp/cut-hvac.json \
  --spacing 12.40 --roughness-m 0.0001524 --setup /tmp/cut-hvac.setup.json
```

FDA 原型在直圆管段使用解析圆形面积。收缩段按半径积分，每个单元在刚开始打开和完全打开的半径处分段。突扩平面两侧共享喉部开口，外侧压力面对应台阶。`--mesh throat` 复用既有喉部加密网格。FDA 实验误差使用 `cut_field.py SNAPSHOT --fda-experiments EXPERIMENT_DIR`，已有实验输入出处见[工业验证](../industrial-accuracy.md)。

RP-1682 保留原模型的圆管接头和斜切平面。几何生成器将各管段在固定 Z 高度的交集裁成凸多边形，再沿高度做一维高斯积分。给出 `--roughness-m` 启用带指定等效砂粒粗糙度的平衡壁面模型。`cut_field.py SNAPSHOT --hvac-setup SETUP` 校核工作分数 SHA-256 后，输出静压测点代理、Colebrook 扣除和试验点比较。[原模型](hvac-rp1682.md)

导出检查以原始 MAC 面速度乘开口面积重算截面流量，并用实际流体体积计算单元散度。验证分别记录整体体积收支和局部压力投影容差。压力测点来自近壁单元压力插值或壳层近似，需结合各实验台原有误差和工况解释。网格轮廓几何精度还需与网格分辨率、壁面模型和实验流场的误差分别核对。

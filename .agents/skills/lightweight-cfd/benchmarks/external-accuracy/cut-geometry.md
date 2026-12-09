# 三维轴向风道的切割单元几何

`cut_geometry` 在三维非均匀笛卡尔网格上提供流体体积分数和共享面开口面积分数。每个正向面只保存一份数据，两侧单元使用同一个几何面积。`voxel_body.solid_runs` 保存输入几何中体积为零的单元。Rust 在 GPU 初始化前验证索引、分数、端面开口和流体连通性。沿 −X 施加面积归一化的入口速度分布，沿 +X 施加出口参考压力。

| 字段 | 含义 |
| --- | --- |
| `minimum_fluid_fraction` | 小单元保留阈值，默认 `0.05`。低于阈值的单元在工作几何中关闭。 |
| `fluid_volume_fractions` | `[cell, fraction]`，`cell` 以 x、y、z 顺序递增。未列出的流体单元为 `1`。 |
| `positive_face_open_fractions` | `[cell, axis, fraction]`，`axis` 为 `0`、`1`、`2`。面由其负向单元持有。最后一列的 +X 面对应出口。 |
| `inlet_face_open_fractions` | `[row, fraction]`，`row` 以 y、z 顺序递增。 |

未列出的共享面在相邻两单元为流体时全开。±Y 外壁和相邻全固单元的面关闭。轴向风道由固体隔断计算域的周期 Z 接缝。关闭小单元时同步关闭其所有相邻面，保留区继续使用同一套离散通量。导出记录过滤前后体积、移除体积、关闭面数量和面积，以及端面有效面积。改变阈值会改变工作几何。复算写有这些稀疏字段的算例时会重新执行相同过滤。

## 从闭合 STL 生成切割几何

从 `.agents/skills/lightweight-cfd` 运行。几何导出的网格输入是三轴格线数组 `[x_edges, y_edges, z_edges]` 或含有 `cell_edges_m` 的工况 JSON。坐标以米为单位。STL 按 `--scale-to-m` 转换单位，沿用网格的物理坐标。输入需为闭合、定向一致、无自相交的三角壳。几何裁剪逐边检查拓扑和体积一致性，自相交仍由上游网格审查负责。

```sh
cargo run --release -- --stl-cut-geometry BODY.stl GRID.json --scale-to-m 0.001 > cuts.json
cargo run --release --features wide-span -- --stl BODY.stl --cut-cells \
  --settings DUCT.json --scale-to-m 0.001 --case-only > cut-case.json
cargo run --release --features wide-span -- --case cut-case.json --steps 512 --vtr > cut-field.vtr
```

几何导出通过三角片裁剪和有向面积积分生成整固体格、流体体积分数和共享面开口，外部 X 平面另记录端口开口。诊断包含 STL 指纹、积分体积、切割格数和待核对格子的坐标。同一格里出现分离的壁面片时，当前单压力求解器需要确认这些壁面片周围的流体是否相通。完全藏在格子里、没有改变任何格面开口的实体也会被标出。

`--cut-cells --settings` 以已验证的整格轴向风道为底，保留它的格线、分层入口权重和封闭 Z 接缝，叠加 STL 障碍物。STL 放在有效风道内并为两端端口留出间距。遇到上述未解析的切割格，工况生成会报告坐标。WebAssembly 对应入口为 `stl_cut_geometry_json` 和 `stl_cut_case_json`，生成的工况沿用正常的 `Solver::from_case`。整车风洞可以先生成独立几何数据，配套的切割壁面和 SST 求解属于后续接入。

## 静态局部加密

`--local-grid` 和 `--local-mac` 同用 `LocalMacCase`。输入预先配准的 STL、父网格的三轴物理边线、`max_cells`、物理时间步、入口匀速、出口静压、介质属性和试验段壁面条件。支持低速单相和分子黏性，可分别指定地板、顶壁和侧壁为滑移或无滑移。程序在车身和邻近地板处选择细块，再按剩余预算向预估尾迹延伸。每个细分父格换成八个子格。预算等于父格数时会生成单层对照网格。

```sh
lightweight-cfd --local-grid MESH.stl CASE.json --leaves > local-grid.json
lightweight-cfd --local-mac MESH.stl CASE.json --steps 512 > local-field.json
python3 scripts/external-accuracy/local_mac_compare.py BIN MESH.stl COARSE.json LOCAL.json FINE.json RUN_DIR
```

同一接口上的四个细子面分别存有一个法向速度。粗格散度和细格散度读同一组流量。压力投影按面开口和法向中心距积分，粗细单元中心切向错位引起的压力修正以前一接受步计算。每步校核实际散度、输运数和有限性。切割拓扑仍有歧义时，几何入口返回格子坐标，求解入口在设备初始化前报告错误。

WebAssembly 的 `solve_local_mac_json` 调用同一 Rust/wgpu 求解器。`volume-preview.html?local-preview=MANIFEST` 读取 `lightweight-cfd-local-field-v1` 或几何预检文件，按实际粗细格边线绘制。基准脚本用同一可执行文件和物理时间比较三个网格。场误差只在三个工况共用的全流体测点上统计，显存列统计显式分配的缓冲区字节数。

低速气体工况可指定 `sound_speed_m_s`。每步用压力投影后的最大面法向速度检查马赫数是否不超过 0.3。超限时保留上一步的场，并报告实际面速和马赫数。此检查与散度、CFL 和有限性共同生效。

### Ahmed 高斯压力对照

生成一个本地工作台，包含标准 Ahmed STL、目标入口速度 40 m/s 的前 256 步启动快照和相同源码版本的 WebAssembly。在工作台的「求解方式」面板切换压力初值。生成目录包含可选案例注册和复算资产。这个窗口用于重放压力初值对照。更晚的解在支撑杆窄开口出现异常高的面速，当前粗网格配置会因此中止。

```sh
out=$(mktemp -d)
python3 scripts/prepare_ahmed_pressure.py "$out/preview"
python3 -m http.server 8742 --bind 127.0.0.1 --directory "$out/preview"
```

打开 [Ahmed 压力对照](http://127.0.0.1:8742/?case=ahmed-gaussian)。原生端使用同一工况和可选的 `--gaussian-pressure` 参数。

```sh
target/release/lightweight-cfd --local-mac web/samples/ahmed-standard-25.stl \
  examples/ahmed-local-pressure.json --steps 256 --gaussian-pressure
```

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

# DrivAer Fastback 固定地板风洞

## 实验基准

Varney 等在 Loughborough 大风洞测量 1:4 DrivAer Fastback。工况为固定地板、固定五辐轮、带后视镜、详细底盘、开放格栅与多孔散热器，标称来流 40 m/s，按车长计 Re = 2.94 × 10⁶。工作段长 3.6 m，最大截面宽 1.92 m、高 1.30 m，四角倒角。基准迎风面积为 0.136 m²，数据未作堵塞修正。公开压强、PIV 和载荷分开采样。[实验论文与表 3](https://www.mdpi.com/2311-5521/5/4/236) · [原始数据](https://repository.lboro.ac.uk/articles/dataset/DrivAer_Experimental_Aerodynamic_Dataset/12881213)

| 量 | 论文均值 ± 各次试验均值的标准差 | 由八组公开 CSV 重算 |
|---|---:|---:|
| Cd | 0.311 ± 0.002 | 0.311063 ± 0.001527 |
| Cl | 0.106 ± 0.004 | 0.106363 ± 0.004208 |
| 前轴 Cl | 0.007 ± 0.002 | 0.007219 ± 0.002333 |
| 后轴 Cl | 0.099 ± 0.002 | 0.099144 ± 0.002124 |

中线尾迹的对应测试为 39.89 m/s、1.227 kg/m³，实测阻力 40.88 N、升力 13.44 N，Cd = 0.3088、Cl = 0.1015。原档有七个尾迹 PIV 平面、一个车头滞止 PIV 平面和 62 个测压点。中线尾迹 115,275 行中有 69,093 行有效。PIV 坐标以地板处轴距中心为原点，x 指向下游，z 朝上，速度分量为 u 和 w。公开风洞 CAD 包含转台、测力安装件、收缩段和扩散段。[数据说明](https://repository.lboro.ac.uk/articles/dataset/DrivAer_Experimental_Aerodynamic_Dataset/12881213)

## 几何与求解限制

从 TUM 网站取得实验所需开放发动机舱基础部件需要注册。本次未认证访问 STL 原档返回 HTTP 401。实验另有专用前悬架、后刚性轴、轮下凹槽、地板测力支撑及多孔散热器。公开试验配置表记录散热器压降曲线未测量。[TUM 几何登记与下载](https://www.epc.ed.tum.de/en/aer/research-groups/automotive/drivaer/download/) · [Fastback 实验配置表](https://www.ecara.org/fileadmin/media/dateien/DrivAer/LboroUni/LboroUni_LWT_OCDA-F_EB_wM_wW_woL_oG.pdf)

ECARA 公开了含开放冷却 Fastback 的基础几何。远程 ZIP 目录确认该档只含一个 `OC_DrivAer_200106.ansa` 成员，当前工作机没有 ANSA 导出工具。该档为获取开放发动机舱基础几何提供了另一条路径，实验专用安装件和散热器仍须按测试装置处理。[ECARA 原档](https://www.ecara.org/drivaer) · [ANSA 部件说明](https://www.ecara.org/fileadmin/media/dateien/DrivAer/OCDA_Info_201010.pdf)

原生试跑使用公开 LS-DYNA `F_D_wM_wW` Fastback 示例，保留其自带的详细底盘、后视镜和轮胎。对 715,316 个三角面合并全等顶点后检查闭合，按轮胎轴距与地板定位并缩放至 1:4。体素化后有 15,390 个实体单元，体素迎风面积约 0.13163 m²。用 96 × 40 × 64 拉伸网格、固定无滑移地板、滑移顶壁、跨距周期、均匀来流、静态 Smagorinsky `Cs=0.12` 推进。计算盒取实验工作段长宽高，省略倒角、侧壁边界层、转台凹槽、收缩段和扩散段。此几何也缺少实验专用安装件及散热器。以下差异用于诊断，实验同构型精度仍待验证。[LS-DYNA 几何来源](https://lsdyna.ansys.com/drivaer/)

## 原生探索性结果

Apple M2 Pro Metal 使用同一已记录输入和求解器指纹 `fnv1a64-8c3236b0239a9f7a` 进行两次 8,400 步计算。场平均每隔 40 步采样一次，每个时间窗 40 帧，耗时 112.06 s。常规 CLI 保留每步载荷，耗时 59.55 s，接受步的最大散度为 1.499783 s⁻¹，限值 1.5 s⁻¹。表中的替代算例载荷取每步均值，Cd 和 Cl 使用对应风洞测试的动压及 0.136 m² 基准面积。PIV 比较覆盖车尾下游的 46,996 个中线测点。

| 量 | 风洞中线测试 | 替代算例 0.288–0.377 s | 替代算例 0.377–0.465 s |
|---|---:|---:|---:|
| 平均阻力 | 40.88 N | 52.75 N | 52.70 N |
| 平均升力 | +13.44 N | −26.84 N | −25.21 N |
| Cd | 0.3088 | 0.3973 | 0.3970 |
| Cl | +0.1015 | −0.2021 | −0.1899 |
| u 的逐点 RMS 差异 | — | 23.89 m/s | 24.82 m/s |
| w 的逐点 RMS 差异 | — | 8.29 m/s | 7.53 m/s |
| u < 0 的测点比例 | 6.0% | 31.3% | 36.5% |

后两个时间窗的平均阻力接近，升力和尾迹仍在变化。替代算例升力方向与实验相反，尾迹回流区域偏大。当前数据无法把差异归因到网格、亚格子模型、车体差异或风洞边界中的单项。未做网格收敛及浏览器复跑。

## 复算

在仓库根目录执行。Python 需要 NumPy、SciPy 和 VTK，原生 Rust 编译需要可用的 wgpu 适配器。Loughborough 原始数据按 CC BY-NC 4.0 发布，下载文件保存在本地 `outputs/`。

```sh
out=outputs/lightweight-cfd/industrial-benchmarks/drivaer
skill=.agents/skills/lightweight-cfd
mkdir -p "$out/source" "$out/paired"
curl -fL https://ndownloader.figshare.com/files/24605960 -o "$out/source/mean-results.zip"
curl -fL https://api.figshare.com/v2/file/download/24600737 -o "$out/source/tunnel-cad.zip"
curl -fL https://lsdyna.ansys.com/wp-content/uploads/2022/12/ICFD_example_drivaer.zip -o "$out/source/lsdyna-drivaer.zip"
python "$skill/scripts/external-accuracy/drivaer_preflight.py" "$out/source" "$out" \
  --geometry "$out/source/lsdyna-drivaer.zip"
cargo build --manifest-path "$skill/Cargo.toml" --release --features wide-span \
  --bin lightweight-cfd --example validation_windows
cp "$skill/target/release/lightweight-cfd" "$out/paired/lightweight-cfd-native"
cp "$skill/target/release/examples/validation_windows" "$out/paired/validation-windows-native"
"$out/paired/lightweight-cfd-native" --case "$out/surrogate-case.json" --steps 1 --json \
  > "$out/paired/native-identity.json"
"$out/paired/validation-windows-native" "$out/surrogate-case.json" "$out/paired/windows" 5200 40 40
"$out/paired/lightweight-cfd-native" --case "$out/surrogate-case.json" --steps 8400 \
  > "$out/paired/native-load-history.csv"
python "$skill/scripts/external-accuracy/drivaer_preflight.py" "$out/source" "$out/paired" \
  --windows "$out/paired/windows" --native-history "$out/paired/native-load-history.csv"
```

`reference-preflight.json` 保存源档校验值、实验各次载荷和 PIV 有效点。 `surrogate-preflight.json` 保存车型配准、体素面积和边界差异。 `paired/exploratory-native-comparison.json` 保存两个平均窗口及 PIV 对照，坐标逐点差异另有 CSV。比较在测量坐标 x = 0.650–0.943 m 的中线尾迹上进行，该区域在替代车尾之后。把计算场三线性插值到有效测点，再分别计算 u 和 w 的均方根差异。

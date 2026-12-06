# 25° Ahmed 体源几何

当前浏览器与原生风洞算例使用 Nathan Rooy 的公开 CFD 验证仓库中的米制 STL。该仓库同时提供 FreeCAD 文档和 OpenFOAM 工况。模型属于公开的标准尺寸复现，作者为验证算例提供几何。文件源自这个发布版本，风洞实验用来独立对照流场。[固定版本](https://github.com/nathanrooy/ahmed-bluff-body-cfd/tree/25677d638b1ae6f1289cb6b70fce666f898ce560/geometry) · [基准尺寸与工况](https://doc.comsol.com/6.3/doc/com.comsol.help.models.cfd.ahmed_body/ahmed_body.html)

| 源文件 | SHA-256 |
|---|---|
| ahmed_25deg_m.stl | c89ec3e3f4d1e51485e1313e456385a8595cf39f0dbd395cd952887fe8b034b7 |
| ahmed_body_25deg.FCStd | e803eab2c0b1a57d6612ffb06f77dd4842272df451bd57da52ae805d3c6fac91 |
| 算例内已定位的二进制 STL | 34adf9f35c1ff1d8f12d21f034e09fc696ad94adae2a3b97b0ac9a3f8695e7f0 |

原始坐标 x 指向车尾，z 向上。求解器使用 (x + 2.188, z, 0.935 − y)，单位为米。车尾位于 x = 3.132 m。全模型长 1,044 mm，宽 389 mm，从地面到车顶 338 mm，其中车底间隙 50 mm，车身高 288 mm。三角面法向给出的斜背角为 25.00°。离地 25 mm 的截面穿过四根直径约 30 mm 的支撑杆。[算例内三角面](../../web/samples/ahmed-standard-25.stl)

定位过程保留 28,626 个三角面，共享重合顶点，无重建或平滑。二进制文件使用单精度坐标，合并共享顶点后 VTK 闭合检查通过，封闭体积约 0.110897 m³。默认预览展示这份表面，可切换查看单元中心实体掩码。在已有 96 × 40 × 64 拉伸网格的物理单元中心做内外判定，得到 13,888 个实心单元，底层保留四个独立支撑脚印。离散体积约 0.112128 m³，比三角面体积大 1.11%。用独立的三角面有符号距离逐格复核，内外分类完全一致。与历史解析外形对比，改动的 50 个实体单元全部位于最下面 5 层的支撑杆处，每个支撑脚印占 2 或 3 个地面单元。现有分辨率下，车身主体的布尔掩码相同。体积差只描述几何离散，对载荷或尾迹的误差需另行测量。

### 从原始 STL 生成算例

在 lightweight-cfd 技能目录执行。首次导入用 Python、NumPy 和 trimesh，工况采样用 NumPy 和 VTK。仓库内的算例和三角面可直接离线使用。

```sh
curl -fLO https://raw.githubusercontent.com/nathanrooy/ahmed-bluff-body-cfd/25677d638b1ae6f1289cb6b70fce666f898ce560/geometry/ahmed_25deg_m.stl
python3 scripts/import_ahmed_surface.py ahmed_25deg_m.stl
python3 scripts/ahmed_case.py web/samples/ahmed-25.json
python3 scripts/ahmed_case.py /tmp/ahmed-les.json --smagorinsky .12
```

工况把已定位 STL 的 FNV 校验值、三角面数、物理边界框、闭合体积和实心单元掩码校验值写入 `source_mesh`。原生快照记录同一工况，浏览器的继续求解与稳态模式均从该工况创建求解器。默认 Ahmed 工况还保存 4,161 个有面积权重的 STL 壁面点，速度推进直接使用这些点。带支撑杆的体素壁面对照通过 `--voxel-wall` 复算。[曲面壁面方法与风洞结果](immersed-wall.md)。历史无支撑杆的试验可通过 `--legacy-analytic` 复算。

## 体素壁面对照的三个风洞测面

Apple M2 Pro 原生端从静止推进 16,000 步，入口 40 m/s，每步最大单元散度限值 1.5 s⁻¹。两个算例均在 (0.4, 0.8] s 取 100 个速度场，插值至同一批风洞测点，各截面 840 点。表中为流向速度的面积加权 RMS 误差，单位 m/s。Cd 缺少同装置的独立测力校验。[测量来源和坐标](README.md)

| STL 体素壁面配置 | 车后 80 mm | 200 mm | 500 mm | 平均 Cd |
|---|---:|---:|---:|---:|
| 基线 | 10.07 | 9.60 | 7.38 | 0.530 |
| 静态 Smagorinsky 0.12 | 9.78 | 10.34 | 8.08 | 0.501 |

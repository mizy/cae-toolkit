# 密度驱动的高维场

默认工作台的稳态和非稳态共用 `32×32×24` 变形格点求解器。坐标变形在案例绑定阶段执行。初态采样、时间推进和读出使用同一张映射。

## 入口

1. 准备 `train-*.npz` 和留出文件。使用原来的 `latent_loop.data` 或 `latent_loop.foundation_data`。
2. 执行 `latent_loop.fit_density BASE DATA DENSITY.pt --device cuda`。密度读取基础检查点的共享几何与工况编码。训练监督由训练案例的 CFD 场梯度构造。可用 `--holdout` 比较留出案例的密度分布。
3. 执行 `latent_loop.train train DATA WARPED.pt --init-checkpoint DENSITY.pt --device cuda`。几何、工况和密度编码冻结，使场训练期间坐标绑定保持一致。训练按原有编解码、预测、扩散、候选闭环阶段运行。
4. 本机使用 `latent_loop.train evaluate` 评分。对已有查询点，案例载入会预计算邻域和局部特征。需要查询新坐标时，用 `warp_cases.query_coordinates(case, xyz)` 生成输入，`xyz` 是当前案例包围盒内归一化的物理坐标，随后交给 `model.query`。
5. `latent_loop.export` 导出推进与读出图和独立反解图，`latent_loop.export_workbench` 绑定显示场和每案例 CDF 表。激活新束时更新 `current.json` 的 `live.directory` 与 SHA-256，再启动默认工作台。所有实时案例都必须引用同一组 `step.onnx` 和 `query.onnx`。

## 接口与精度边界

无变形配置的已有检查点仍可读取。新检查点在配置中记录背景网格和坐标顺序。主推进图新增每格位置及密度特征、逆雅可比和体积，读出图继续接收查询特征、八邻点索引和权重。浏览器反解图输入 `xyz` 和三组条件 CDF，输出 `uvw`。按任意坐标查询的本地接口还会计算完整局部几何特征。

原生几何有符号距离时使用粗细网格的距离插值，开放几何按输入案例的规则流体掩码补足符号。薄层几何的分辨能力受已准备几何数据限制。格点的 CFD 监督从现有归档查询点做近邻插值。查询有近壁同侧筛选和后备近邻。当前实现采用分阶段训练，CDF 反解及邻点索引在训练束绑定阶段预计算。它们没有加入梯度回传路径。

背景分辨率、轴顺序与壁面取样仍需多几何验证。两相接口保留体积分数通道，现有训练轮次以速度和压力评分。

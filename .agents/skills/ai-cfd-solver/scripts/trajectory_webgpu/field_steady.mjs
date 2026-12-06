// @entry Bind a direct steady AI predictor to a 3D viewer case.
import {loadPredictor} from '../mac/browser.mjs';

export async function openSteady(ort, {caseUrl, modelUrl, correctorUrl}) {
  const response = await fetch(caseUrl);
  if (!response.ok) throw new Error('无法加载稳态几何与工况');
  const input = await response.json();
  const cfg = input.sourceCase ?? input;
  const dims = cfg.grid_cells;
  const spacing = cfg.cell_size_m;
  const speed = cfg.inlet_speed_m_s;
  if (!Array.isArray(dims) || dims.length !== 3 ||
      dims.some(size => !Number.isInteger(size) || size < 2) ||
      !Number.isFinite(spacing) || spacing <= 0 ||
      !Number.isFinite(speed) || speed <= 0) {
    throw new Error('稳态工况的网格或参考速度无效');
  }
  const model = await loadPredictor(ort, modelUrl.replace(/\/$/, ''), {
    executionProviders: ['webgpu'],
    correctorBase: correctorUrl?.replace(/\/$/, ''),
    sessionOptions: {logSeverityLevel: 3},
  });
  return {
    meta: {
      dims,
      origin_m: [0, 0, 0],
      spacing_m: [spacing, spacing, spacing],
      times_s: [0],
      velocity_scale_m_s: speed,
      pressure_label: 'Cp',
    },
    async predict() {
      const {g, values, timings} = await model.field(cfg, {correct: Boolean(correctorUrl)});
      if (!values.every(Number.isFinite)) throw new Error('稳态 AI 场包含非有限值');
      return {field: values, indices: g.wet, timings};
    },
    dispose: () => model.close(),
  };
}

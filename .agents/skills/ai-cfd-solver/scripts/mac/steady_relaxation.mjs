import {macSeed} from './geometry.mjs';

// @entry Warm-start the existing fixed-inlet MAC solver with a decoded AI field.
export async function relaxSteady(Solver, cfg, geometry, values, steps) {
  if (!Number.isInteger(steps) || steps < 1) throw Error('MAC 校正步数无效');
  const speed = cfg.inlet_speed_m_s;
  const q0 = .5 * cfg.density_kg_m3 * speed * speed;
  const start = performance.now();
  const seed = macSeed(cfg, geometry, values);
  const solver = await Solver.from_case_json(JSON.stringify(cfg));
  const device = solver.gpu_device();
  try {
    solver.seed_faces(seed);
    let step = 0;
    while (step < steps) {
      // Reassess the pressure iteration budget after each startup step.
      const count = step < 4 ? 1 : Math.min(steps - step, 32);
      await solver.frames(speed, cfg.grid_cells[2] / 2, true, count);
      step += count;
    }
    const dense = await solver.volume_frame();
    const maxDivergence = dense.at(-1);
    if (dense.length !== 4 * geometry.solid.length + 1 || !Number.isFinite(maxDivergence)) {
      throw Error('MAC 校正返回了无效流场');
    }
    const field = new Float32Array(values.length);
    for (const [i, cell] of geometry.wet.entries()) {
      for (let c = 0; c < 3; c++) field[4 * i + c] = dense[4 * cell + c] / speed;
      field[4 * i + 3] = (dense[4 * cell + 3] - cfg.outlet_pressure_pa) / q0;
    }
    if (!field.every(Number.isFinite)) throw Error('MAC 校正流场包含非有限值');
    return {field, ms: performance.now() - start, steps, maxDivergence};
  } finally {
    solver.free();
    device.destroy();
  }
}

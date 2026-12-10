const referenceMethod = 'https://docu.ngsolve.org/latest/i-tutorials/unit-3.2-navierstokes/navierstokes.html';

// @entry Match body-fitted FEM and MAC on the archived set of complete fluid cells.
export function obstacleComparison(archive, input, unpack) {
  const [[x0, y0], [x1, y1]] = input.geometry.bounds_m;
  const [nx, ny] = input.grid.cells;
  const [x, y] = archive.cell_edges_m;
  const {layout, reference_support: support} = archive;
  const count = layout.filter(index => index !== null).length;
  const validIndex = index => Number.isInteger(index) && index >= 0 && index < count;
  if (layout.length !== nx * ny || x.length !== nx + 1 || y.length !== ny + 1 ||
      new Set(layout.filter(validIndex)).size !== count || !support.length ||
      !support.every(index => validIndex(index)) || new Set(support).size !== support.length) {
    throw new Error('参考存档的流体格与当前网格不匹配');
  }
  const area = new Float64Array(count);
  const downstream = new Uint8Array(count);
  layout.forEach((index, cell) => {
    if (index === null) return;
    const i = cell % nx, j = Math.floor(cell / nx);
    area[index] = (x[i + 1] - x[i]) * (y[j + 1] - y[j]);
    downstream[index] = (x[i + 1] + x[i]) / 2 >= archive.backflow_start_x_m;
  });
  const velocity = input.boundary_conditions.inlet_speed_m_s;
  const pressure = .5 * input.fluid.density_kg_m3 * velocity ** 2;
  const threshold = archive.backflow_threshold_u_over_inlet * velocity;
  const scale = [velocity, velocity, pressure];

  function decode(encoded) {
    const raw = unpack(encoded);
    if (raw.length !== 3 * support.length || !raw.every(Number.isFinite)) {
      throw new Error('完整流体格缺少参考值');
    }
    const data = new Float32Array(3 * count).fill(NaN);
    support.forEach((index, n) => data.set(raw.subarray(3 * n, 3 * n + 3), 3 * index));
    return data;
  }

  function compare(frame, exact, sensitivity, settled) {
    if (frame.field.length !== count * 3 || !frame.field.every(Number.isFinite)) {
      throw new Error('WebGPU 或原生场的活动格与参考不匹配');
    }
    const metrics = {
      peak_divergence_s_inv:frame.peak.max_abs_divergence_s_inv,
      inlet_flux_m2_s:frame.inlet_flux_m2_s,
      outlet_flux_m2_s:frame.outlet_flux_m2_s,
      support_cells:support.length,
    };
    if (!exact || !settled) return {exact, metrics};
    const sum = [0, 0, 0];
    let total = 0, backflowMac = 0, backflowRef = 0, intersection = 0, union = 0;
    for (const index of support) {
      const weight = area[index];
      const k = 3 * index;
      for (let c = 0; c < 3; c++) sum[c] += weight * (frame.field[k + c] - exact[k + c]) ** 2;
      total += weight;
      if (!downstream[index]) continue;
      const a = frame.field[k] < threshold, b = exact[k] < threshold;
      if (a) backflowMac += weight;
      if (b) backflowRef += weight;
      if (a || b) union += weight;
      if (a && b) intersection += weight;
    }
    const rmse = sum.map(value => Math.sqrt(value / total));
    Object.assign(metrics, {
      rmse, normalized_rmse_pct:rmse.map((value,i) => 100 * value / scale[i]),
      fem_coarse_fine_rmse_pct:sensitivity.normalized_rmse_pct,
      backflow_mac_m2:backflowMac, backflow_fem_m2:backflowRef, backflow_iou:union ? intersection / union : null,
    });
    return {exact, metrics};
  }

  return {nx, ny, count, x, y, x0, y0, x1, y1, layout, decode, compare, referenceMethod, threshold};
}

export function readSurface(bytes, {origin_m: origin, spacing_m: spacing, dims}) {
  const data = new DataView(bytes);
  const count = data.byteLength >= 84 ? data.getUint32(80, true) : 0;
  if (!count || data.byteLength !== 84 + 50 * count) throw new Error('原始 STL 三角面数据无效');
  const positions = new Float32Array(count * 9);
  for (let tri = 0; tri < count; tri++) {
    for (let j = 0; j < 9; j++) {
      const axis = j % 3;
      const value = data.getFloat32(96 + 50 * tri + 4 * j, true) - origin[axis];
      if (!Number.isFinite(value) || value < -1e-7 || value > dims[axis] * spacing[axis] + 1e-7) {
        throw new Error('原始 STL 与流场域坐标不一致');
      }
      positions[9 * tri + j] = value;
    }
  }
  return positions;
}

export function bindVolume(meta, indices) {
  if (
    !Array.isArray(meta.dims) || meta.dims.length !== 3 ||
    !meta.dims.every(size => Number.isInteger(size) && size > 0) || !indices.length ||
    meta.origin_m?.length !== 3 || !meta.origin_m.every(Number.isFinite)
  ) throw new Error('AI 预测场的尺寸或数值异常');
  const dim = meta.dims;
  const size = dim.reduce((a, b) => a * b, 1);
  const mask = new Uint8Array(size).fill(1);
  for (const cell of indices) {
    if (!Number.isInteger(cell) || cell < 0 || cell >= size || !mask[cell]) {
      throw new Error('预测场包含无效体素');
    }
    mask[cell] = 0;
  }
  return {meta, dim, mask, indices, frames: new Map(), times: [], latest: -1};
}

export function unpackFrame(run, field, timeS) {
  const {meta, dim, mask, indices} = run;
  const phase = meta.phase_model === 'water-air';
  const channels = phase ? 5 : 4;
  if (field.length !== indices.length * channels || !field.every(Number.isFinite)) {
    throw new Error('预测场无效，已停止推进');
  }
  const u = new Float32Array(mask.length * 3), p = new Float32Array(mask.length);
  const alpha = phase ? new Float32Array(mask.length) : undefined;
  let max = 0;
  for (let i = 0; i < indices.length; i++) {
    const cell = indices[i], source = i * channels, target = cell * 3;
    const vx = field[source] * meta.velocity_scale_m_s;
    const vy = field[source + 1] * meta.velocity_scale_m_s;
    const vz = field[source + 2] * meta.velocity_scale_m_s;
    u[target] = vx; u[target + 1] = vy; u[target + 2] = vz;
    p[cell] = field[source + 3];
    if (alpha) alpha[cell] = field[source + 4];
    max = Math.max(max, Math.hypot(vx, vy, vz));
  }
  return {meta, dim, mask, u, p, alpha, max, timeS};
}

export function commitFrame(run, snapshot, index, {historySize = Infinity} = {}) {
  run.frames.set(index, snapshot);
  run.times[index] = snapshot.timeS;
  run.latest = index;
  if (run.history && run.frames.size > historySize) run.frames.delete(index - historySize);
  return snapshot;
}

export function materializeResult(meta, indices, read, options) {
  const run = bindVolume(meta, indices);
  run.recorded = true;
  for (const [index, time] of meta.times_s.entries()) {
    commitFrame(run, unpackFrame(run, read(index), time), index, options);
  }
  return run;
}

export function firstHotFrame(run) {
  return run.frames.keys().next().value;
}

export function firstAvailableFrame(run) {
  return run.history?.failed ? firstHotFrame(run) : 0;
}

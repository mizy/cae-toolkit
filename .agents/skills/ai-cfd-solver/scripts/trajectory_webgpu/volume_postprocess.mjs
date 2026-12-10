// @entry Sample the center value of the display cell containing this physical point.
export function sampleVolumeCell(field, point) {
  const {dim, meta, mask, u, p} = field;
  const origin = meta.origin_m, spacing = meta.spacing_m;
  if (point.length !== 3 || !point.every(Number.isFinite)) return {state: 'empty'};
  if (point.some((value, axis) => value < origin[axis] || value >= origin[axis] + dim[axis] * spacing[axis])) {
    return {state: 'outside'};
  }
  const indices = point.map((value, axis) =>
    Math.min(dim[axis] - 1, Math.floor((value - origin[axis]) / spacing[axis])));
  const [x, y, z] = indices;
  const cell = x + dim[0] * (y + dim[1] * z);
  if (mask[cell]) return {state: 'solid'};
  const center = indices.map((value, axis) => origin[axis] + (value + 0.5) * spacing[axis]);
  return {state: 'fluid', center, velocity: [u[cell * 3], u[cell * 3 + 1], u[cell * 3 + 2]], cp: p[cell],
    ...(field.alpha ? {alpha: field.alpha[cell]} : {})};
}

// @entry Estimate section flux drift from cell-centered axial velocities on a uniform grid.
export function streamwiseFluxDeviation(values, indices, {dims, inlet_axis: axis = 0, inlet_sign: sign = 1}) {
  const stride = [1, dims[0], dims[0] * dims[1]][axis];
  const flux = new Float64Array(dims[axis]);
  for (let i = 0; i < indices.length; i++) {
    flux[Math.floor(indices[i] / stride) % flux.length] += sign * values[4 * i + axis];
  }
  const inlet = flux[sign > 0 ? 0 : flux.length - 1];
  if (Math.abs(inlet) < 1e-12) return undefined;
  return flux.reduce((max, value) => Math.max(max, Math.abs(value / inlet - 1)), 0);
}

// @entry Use the solver's trapezoidal time weights on the retained display frames.
export function averageVolumeThrough(frames, lastFrame) {
  const firstFrame = frames.keys().next().value;
  const first = frames.get(firstFrame), last = frames.get(lastFrame);
  const window = {firstFrame, lastFrame, startS: first.timeS, endS: last.timeS};
  if (first === last) return {field: first, window};

  const uSum = new Float64Array(last.u.length), pSum = new Float64Array(last.p.length);
  const alphaSum = last.alpha && new Float64Array(last.alpha.length);
  const duration = last.timeS - first.timeS;
  for (let i = firstFrame; i <= lastFrame; i++) {
    const current = frames.get(i);
    const before = frames.get(Math.max(firstFrame, i - 1));
    const after = frames.get(Math.min(lastFrame, i + 1));
    const weight = (after.timeS - before.timeS) / (2 * duration);
    for (let j = 0; j < uSum.length; j++) uSum[j] += weight * current.u[j];
    for (let j = 0; j < pSum.length; j++) pSum[j] += weight * current.p[j];
    if (alphaSum) for (let j = 0; j < alphaSum.length; j++) alphaSum[j] += weight * current.alpha[j];
  }
  const u = new Float32Array(uSum), p = new Float32Array(pSum);
  let max = 0;
  for (let cell = 0; cell < p.length; cell++) {
    if (last.mask[cell]) continue;
    max = Math.max(max, Math.hypot(u[cell * 3], u[cell * 3 + 1], u[cell * 3 + 2]));
  }
  return {field: {...last, u, p, max, alpha: alphaSum ? new Float32Array(alphaSum) : undefined}, window};
}

// Field values, color scales and finite differences shared by the workbench views.
export const SPEED_COLORS = [[65, 76, 159], [52, 127, 185], [54, 175, 199], [85, 214, 175], [255, 202, 107]];
export const PRESSURE_COLORS = [[70, 112, 226], [96, 178, 222], [218, 229, 216], [245, 177, 103], [231, 92, 76]];

export function colorRgb(value, range, palette) {
  const position = range[1] > range[0] ? (value - range[0]) / (range[1] - range[0]) : 0.5;
  const step = Math.max(0, Math.min(1, position)) * (palette.length - 1);
  const index = Math.min(palette.length - 2, Math.floor(step));
  const blend = step - index;
  return palette[index].map((value, channel) =>
    Math.round(value * (1 - blend) + palette[index + 1][channel] * blend)
  );
}

export function scalar(field, index, quantity) {
  if (quantity === 'alpha' || quantity === 'interface') return field.alpha[index];
  if (quantity === 'cp') return field.p[index];
  if (quantity === 'u') return field.u[index * 3];
  if (quantity === 'v') return field.u[index * 3 + 1];
  if (quantity === 'w') return field.u[index * 3 + 2];
  if (quantity === 'omega_z' || quantity === 'swirl') {
    const {dim: [nx, ny], mask, u, meta} = field;
    const x = index % nx, y = Math.floor(index / nx) % ny;
    function gradient(lo, hi, component, spacing) {
      const hasLo = lo >= 0 && !mask[lo], hasHi = hi >= 0 && !mask[hi];
      const count = Number(hasLo) + Number(hasHi);
      return count ? (u[(hasHi ? hi : index) * 3 + component] -
        u[(hasLo ? lo : index) * 3 + component]) / (spacing * count) : 0;
    }
    const fromX = component => gradient(x ? index - 1 : -1, x + 1 < nx ? index + 1 : -1, component, meta.spacing_m[0]);
    const fromY = component => gradient(y ? index - nx : -1, y + 1 < ny ? index + nx : -1, component, meta.spacing_m[1]);
    const vx = fromX(1), uy = fromY(0), omega = vx - uy;
    if (quantity === 'omega_z') return omega;
    const normal = (fromX(0) - fromY(1)) / 2;
    return Math.sign(omega) * Math.sqrt(Math.max(0, -normal * normal - vx * uy));
  }
  return Math.hypot(field.u[index * 3], field.u[index * 3 + 1], field.u[index * 3 + 2]);
}

export function fieldRange(field, quantity) {
  const scale = field.meta.display_ranges?.[quantity];
  if (scale?.length === 2) return scale;
  if (quantity === 'alpha' || quantity === 'interface') return [0, 1];
  if (quantity === 'omega_z') return [-20, 20];
  if (quantity === 'swirl') return [-10, 10];
  if (quantity === 'u' || quantity === 'v' || quantity === 'w') {
    const speed = field.meta.velocity_scale_m_s * (quantity === 'u' ? 1 : .3);
    return [-speed, speed];
  }
  if (quantity === 'speed') return [0, field.max || 1];
  let min = Infinity, max = -Infinity;
  for (let index = 0; index < field.mask.length; index++) {
    if (field.mask[index]) continue;
    const value = field.p[index];
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  return Number.isFinite(min) && Number.isFinite(max) ? [min, max] : [0, 1];
}

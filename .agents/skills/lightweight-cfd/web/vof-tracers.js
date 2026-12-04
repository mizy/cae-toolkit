// @entry Advance passive water markers between two accepted MAC fields in physical time.
// Positions are metres. Each value in velocity channel a lives on the positive face of axis a.
export function createWaterTracers(cfg, initial, count = 700) {
  const dims = cfg.grid, h = cfg.size_m.map((size, a) => size / dims[a]);
  const n = dims[0] * dims[1] * dims[2];
  const positions = new Float32Array(3 * count), previous = positions.slice(), tails = positions.slice();
  const speed = new Float32Array(count);
  let seed = 48373, active = 0;
  function random() {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + .5) / 4294967296;
  }
  const periodic = a => cfg.periodic_xz && a !== 1;
  function index(i, j, k) { return i + dims[0] * (j + dims[1] * k); }
  function cell(p) {
    const coords = p.map((v, a) => Math.floor(v / h[a]));
    if (coords.some((v, a) => v < 0 || v >= dims[a])) return -1;
    return index(...coords);
  }
  function waterAt(p, old, next, t) {
    const id = cell(p);
    if (id < 0 || next[4 * (n + id) + 1]) return false;
    const at = 4 * id + 3;
    return old[at] + t * (next[at] - old[at]) >= .5;
  }
  function normalize(p) {
    for (let a = 0; a < 3; a++) if (periodic(a)) {
      const size = cfg.size_m[a];
      if (p[a] < 0 || p[a] >= size) p[a] -= Math.floor(p[a] / size) * size;
    }
    return p;
  }
  function sample(p, old, next, time, axis) {
    const q = p.map((v, a) => v / h[a] - (axis === a ? 1 : .5));
    const low = q.map(Math.floor), frac = q.map((v, a) => v - low[a]);
    let value = 0;
    for (let k = 0; k < 8; k++) {
      let weight = 1;
      const corner = low.map((l, a) => {
        const upper = (k >> a) & 1;
        weight *= upper ? frac[a] : 1 - frac[a];
        const v = l + upper;
        if (periodic(a)) return (v + dims[a]) % dims[a];
        // At the negative normal domain face the prescribed normal flux is zero.
        if (axis === a && v < 0) return -1;
        return Math.max(0, Math.min(dims[a] - 1, v));
      });
      if (corner.includes(-1)) continue;
      const at = 4 * index(...corner) + axis;
      value += weight * (old[at] + time * (next[at] - old[at]));
    }
    return value;
  }
  function seedCells(data) {
    const ids = [];
    for (let id = 0; id < n; id++) if (!data[4 * (n + id) + 1] && data[4 * id + 3] >= .5) ids.push(id);
    return ids;
  }
  function place(i, ids) {
    const id = ids[Math.floor(random() * ids.length)];
    const ijk = [id % dims[0], Math.floor(id / dims[0]) % dims[1], Math.floor(id / (dims[0] * dims[1]))];
    for (let a = 0; a < 3; a++) {
      const off = 3 * i + a;
      tails[off] = previous[off] = positions[off] = (ijk[a] + .02 + .96 * random()) * h[a];
    }
    speed[i] = 0;
  }
  const seeds = seedCells(initial);
  if (seeds.length) {
    active = count;
    for (let i = 0; i < count; i++) place(i, seeds);
  }
  function advance(old, next, seconds, maxSpeed) {
    if (!(seconds > 0)) return;
    const steps = Math.max(1, Math.ceil(seconds * maxSpeed / (.35 * Math.min(...h))));
    const dt = seconds / steps;
    let ids;
    tails.set(previous); previous.set(positions);
    for (let i = 0; i < count; i++) {
      const off = 3 * i;
      let p = Array.from(positions.subarray(off, off + 3)), valid = i < active, wrapped = false;
      for (let s = 0; valid && s < steps; s++) {
        const mid = normalize(p.map((v, a) => v + .5 * dt * sample(p, old, next, s / steps, a)));
        if (!waterAt(mid, old, next, (s + .5) / steps)) { valid = false; break; }
        const velocity = p.map((_, a) => sample(mid, old, next, (s + .5) / steps, a));
        const raw = p.map((v, a) => v + dt * velocity[a]);
        wrapped ||= raw.some((v, a) => periodic(a) && (v < 0 || v >= cfg.size_m[a]));
        p = normalize(raw);
        valid = waterAt(p, old, next, (s + 1) / steps);
        speed[i] = Math.hypot(...velocity);
      }
      if (!valid) {
        ids ??= seedCells(next);
        if (!ids.length) { active = 0; return; }
        place(i, ids);
      } else {
        positions.set(p, off);
        if (wrapped) { previous.set(p, off); tails.set(p, off); }
      }
    }
    active = count;
  }
  return {count, positions, previous, tails, speed, advance, get active() { return active; }};
}

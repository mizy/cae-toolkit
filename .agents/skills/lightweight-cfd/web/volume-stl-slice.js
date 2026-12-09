const tolerance = 1e-10; // metres, well below the precision of the STL

export function readBinaryStl(bytes, scaleToM = 1) {
  if (bytes.byteLength < 84) throw Error('STL 长度异常');
  const data = new DataView(bytes);
  const triangles = data.getUint32(80, true);
  if (!triangles || bytes.byteLength !== 84 + 50 * triangles) throw Error('STL 三角面数据异常');
  const positions = new Float32Array(triangles * 9);
  for (let i = 0; i < triangles; i++) for (let j = 0; j < 9; j++) {
    const value = data.getFloat32(84 + 50*i + 12 + 4*j, true) * scaleToM;
    if (!Number.isFinite(value)) throw Error('STL 坐标异常');
    positions[9*i + j] = value;
  }
  let hash = 14695981039346656037n;
  for (const byte of new Uint8Array(bytes)) hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * 1099511628211n);
  return {positions, hash:'fnv1a64-' + hash.toString(16).padStart(16, '0')};
}

function sectionSegments(positions, axis, level) {
  const u = (axis + 1) % 3, v = (axis + 2) % 3;
  const segments = [];
  for (let base = 0; base < positions.length; base += 9) {
    const first = positions[base + axis] > level;
    if (first === (positions[base + axis + 3] > level) &&
        first === (positions[base + axis + 6] > level)) continue;
    const points = [];
    for (let edge = 0; edge < 3; edge++) {
      let a = base + edge * 3, b = base + ((edge + 1) % 3) * 3;
      if (positions[a + axis] > positions[b + axis]) [a, b] = [b, a];
      const low = positions[a + axis], high = positions[b + axis];
      // Half-open at vertices. Compute shared-edge hits in the same direction.
      if (level < low || level >= high) continue;
      const t = (level - low) / (high - low);
      points.push([positions[a + u] + t * (positions[b + u] - positions[a + u]),
        positions[a + v] + t * (positions[b + v] - positions[a + v])]);
    }
    points.sort((a, b) => a[1] - b[1]);
    if (Math.abs(points[0][0] - points[1][0]) > tolerance ||
        points[1][1] - points[0][1] > tolerance) segments.push(points);
  }
  return segments;
}

function xAt([[x0, y0], [x1, y1]], y) {
  return x0 + (x1 - x0) * (y - y0) / (y1 - y0);
}

function crossings(segments, y) {
  return segments.filter(([[, low], [, high]]) => y >= low && y < high)
    .map(segment => ({segment, x: xAt(segment, y)})).sort((a, b) => a.x - b.x);
}

function clipX(points, edge, direction) {
  const out = [];
  let previous = points.at(-1);
  for (const point of points) {
    const inside = (point[0] - edge) * direction >= 0;
    if (inside !== ((previous[0] - edge) * direction >= 0)) {
      const t = (edge - previous[0]) / (point[0] - previous[0]);
      if (t > 0 && t < 1) out.push([edge, previous[1] + t * (point[1] - previous[1])]);
    }
    if (inside) out.push(point);
    previous = point;
  }
  return out;
}

function cellCoordinate(edges, value) {
  let low = 0, high = edges.length - 1;
  while (high - low > 1) {
    const middle = (high + low) >> 1;
    if (value < edges[middle]) high = middle;
    else low = middle;
  }
  return low + (value - edges[low]) / (edges[high] - edges[low]);
}

// Mark discrete intersections, including a contour vertex on a grid line.
// When the contour lies along one grid line, mark crossings of the other family.
function gridIntersections(section, axes, point) {
  const unique = new Map();
  for (const [start, end] of section) {
    for (let axis = 0; axis < 2; axis++) {
      const delta = end[axis] - start[axis];
      if (Math.abs(delta) <= tolerance) continue;
      const lines = axes[axis], other = 1 - axis, lo = Math.min(start[axis], end[axis]);
      const hi = Math.max(start[axis], end[axis]);
      const first = Math.max(0, Math.ceil(cellCoordinate(lines, lo - tolerance)));
      const last = Math.min(lines.length - 1, Math.floor(cellCoordinate(lines, hi + tolerance)));
      for (let i = first; i <= last; i++) {
        const t = Math.max(0, Math.min(1, (lines[i] - start[axis]) / delta));
        const hit = [0, 0];
        hit[axis] = i;
        hit[other] = cellCoordinate(axes[other], start[other] + t * (end[other] - start[other]));
        const key = hit.map(value => Math.round(value * 1e8)).join('/');
        unique.set(key, point(...hit));
      }
    }
  }
  return [...unique.values()];
}

// Reconstruct a value for the visible exterior part of a cell whose centre is
// in the STL. Use live field values at exterior centres, with physical distances.
export function exteriorSamplingWeights(parts, cell, axis, edges, mask) {
  const u = (axis + 1) % 3, v = (axis + 2) % 3;
  let twiceArea = 0, momentU = 0, momentV = 0;
  for (const {pts} of parts) {
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      const au = a[u] - cell[u], av = a[v] - cell[v];
      const bu = b[u] - cell[u], bv = b[v] - cell[v];
      const cross = au * bv - av * bu;
      twiceArea += cross;
      momentU += (au + bu) * cross;
      momentV += (av + bv) * cross;
    }
  }
  if (twiceArea <= 0) return [];
  const toMetres = (axis, fraction) => {
    const start = edges[axis][cell[axis]];
    return start + fraction * (edges[axis][cell[axis] + 1] - start);
  };
  const targetU = toMetres(u, momentU / (3 * twiceArea));
  const targetV = toMetres(v, momentV / (3 * twiceArea));
  const dim = edges.map(line => line.length - 1);
  const stride = [1, dim[0], dim[0] * dim[1]];
  const offset = cell[axis] * stride[axis];
  const samples = [];
  let total = 0;
  for (let radius = 1; radius < Math.max(dim[u], dim[v]) && !samples.length; radius++) {
    for (let j = Math.max(0, cell[v] - radius); j <= Math.min(dim[v] - 1, cell[v] + radius); j++) {
      for (let i = Math.max(0, cell[u] - radius); i <= Math.min(dim[u] - 1, cell[u] + radius); i++) {
        const index = offset + i * stride[u] + j * stride[v];
        if (mask[index]) continue;
        const du = (edges[u][i] + edges[u][i + 1]) / 2 - targetU;
        const dv = (edges[v][j] + edges[v][j + 1]) / 2 - targetV;
        const weight = 1 / Math.max(du * du + dv * dv, tolerance * tolerance);
        samples.push([index, weight]);
        total += weight;
      }
    }
  }
  return samples.map(([index, weight]) => [index, weight / total]);
}

// @entry Clip a rectilinear cell-centre slice against the registered closed STL.
export function createStlSlices(positions, edges, wallMarkers = []) {
  const cache = new Map();
  return function slice(axis, index) {
    const key = `${axis}/${index}`;
    if (cache.has(key)) {
      const recent = cache.get(key);
      cache.delete(key);
      cache.set(key, recent);
      return recent;
    }
    const u = (axis + 1) % 3, v = (axis + 2) % 3;
    const columns = edges[u], rows = edges[v];
    const plane = index + .5;
    const point = (x, y) => {
      const p = [0, 0, 0]; p[axis] = plane; p[u] = x; p[v] = y;
      return p;
    };
    const section = sectionSegments(positions, axis, (edges[axis][index] + edges[axis][index + 1]) / 2);
    const contour = section.map(segment => segment.map(([x, y]) =>
      point(cellCoordinate(columns, x), cellCoordinate(rows, y))));
    // Most cells retain their full rectangles. Store only the solid cells and
    // clipped exterior pieces, so sweeping through all planes stays inexpensive.
    const cells = new Map(), width = columns.length - 1;
    for (let row = 0; row < rows.length - 1; row++) {
      const bottom = rows[row], top = rows[row + 1];
      const segments = section.filter(([[, low], [, high]]) => high >= bottom && low <= top);
      if (!segments.length) continue;
      const breaks = [bottom, top];
      const clippedColumns = new Set();
      for (const segment of segments) {
        const low = Math.max(segment[0][1], bottom), high = Math.min(segment[1][1], top);
        const horizontal = segment[0][1] === segment[1][1];
        const x0 = horizontal ? segment[0][0] : xAt(segment, low);
        const x1 = horizontal ? segment[1][0] : xAt(segment, high);
        const left = Math.max(0, Math.floor(cellCoordinate(columns, Math.min(x0, x1))));
        const right = Math.min(width - 1, Math.floor(cellCoordinate(columns, Math.max(x0, x1))));
        for (let col = left; col <= right; col++) clippedColumns.add(col);
        breaks.push(low, high);
      }
      const hits = crossings(segments, (bottom + top) / 2);
      if (hits.length % 2) return null;
      let hit = 0;
      for (let col = 0; col < width; col++) {
        while (hits[hit]?.x < (columns[col] + columns[col + 1]) / 2) hit++;
        if (clippedColumns.has(col)) cells.set(row * width + col, []);
        else if (hit % 2) cells.set(row * width + col, null);
      }
      // Between consecutive contour vertices, the exterior is bounded by
      // straight segments. Intersect each exterior trapezoid with its cells.
      breaks.sort((a, b) => a - b);
      for (let i = 1; i < breaks.length; i++) {
        const low = breaks[i - 1], high = breaks[i];
        if (high - low <= tolerance) continue;
        const hits = crossings(segments, (low + high) / 2);
        if (hits.length % 2) return null;
        for (let gap = 0; gap <= hits.length; gap += 2) {
          const left = hits[gap - 1], right = hits[gap];
          const l0 = left ? xAt(left.segment, low) : columns[0];
          const l1 = left ? xAt(left.segment, high) : columns[0];
          const r0 = right ? xAt(right.segment, low) : columns.at(-1);
          const r1 = right ? xAt(right.segment, high) : columns.at(-1);
          const minX = Math.min(l0, l1), maxX = Math.max(r0, r1);
          if (maxX - minX <= tolerance) continue;
          const polygon = [[l0, low], [r0, low], [r1, high], [l1, high]];
          for (const col of clippedColumns) {
            const lo = columns[col], hi = columns[col + 1];
            if (minX >= hi || maxX <= lo) continue;
            const vertices = clipX(clipX(polygon, lo, 1), hi, -1);
            if (vertices.length < 3) continue;
            const local = vertices.map(([x, y]) => [(x - lo) / (hi - lo), (y - bottom) / (top - bottom)]);
            const area = local.reduce((sum, [x, y], k) => {
              const [nextX, nextY] = local[(k + 1) % local.length];
              return sum + x * nextY - y * nextX;
            }, 0);
            if (area <= 1e-10) continue;
            const gridSides = local.map(([x, y], k) => {
              const [nextX, nextY] = local[(k + 1) % local.length];
              return (x === nextX && y !== nextY && (x === 0 || x === 1)) ||
                (y === nextY && x !== nextX && (y === 0 || y === 1));
            });
            cells.get(row * width + col).push({pts:local.map(([x, y]) => point(col + x, row + y)), gridSides});
          }
        }
      }
    }
    // The solver points keep their actual 3D coordinates. Show the markers
    // in the current cell layer, so they are visible even between slice planes.
    const lo = edges[axis][index], hi = edges[axis][index + 1];
    const markers = wallMarkers.filter(marker =>
      marker[axis] >= lo && (marker[axis] < hi || (hi === edges[axis].at(-1) && marker[axis] === hi)));
    const plan = {cells, contour, intersections:gridIntersections(section, [columns, rows], point), markers};
    // A full animated sweep on the widest grid spans at most 37 planes.
    if (cache.size >= 40) cache.delete(cache.keys().next().value);
    cache.set(key, plan);
    return plan;
  };
}

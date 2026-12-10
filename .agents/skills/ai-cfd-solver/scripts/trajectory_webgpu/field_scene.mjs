// @entry Render AI-predicted CFD volumes with the lightweight CFD 3D viewer.
import {createVolumeScene} from '/lightweight/vendor/mz-3d-viewer/scene.js';
import {createVolumeTracers, volumeStreamlines} from '/lightweight/volume-tracers.js';
import {volumeMesh} from '/lightweight/vof-surface.js';
import {createStlSlices, exteriorSamplingWeights} from '/lightweight/volume-stl-slice.js';

const SPEED_COLORS = [[65, 76, 159], [52, 127, 185], [54, 175, 199], [85, 214, 175], [255, 202, 107]];
const PRESSURE_COLORS = [[70, 112, 226], [96, 178, 222], [218, 229, 216], [245, 177, 103], [231, 92, 76]];
const FACE_COLORS = [
  ['#a07856', '#f4c18c'], ['#a47a5b', '#d8a474'], ['#94745a', '#ffe3b9'],
];

function colorRamp(value, range, palette) {
  const position = range[1] > range[0] ? (value - range[0]) / (range[1] - range[0]) : 0.5;
  const step = Math.max(0, Math.min(1, position)) * (palette.length - 1);
  const index = Math.min(palette.length - 2, Math.floor(step));
  const blend = step - index;
  return 'rgb(' + palette[index].map((value, channel) =>
    Math.round(value * (1 - blend) + palette[index + 1][channel] * blend)
  ).join(',') + ')';
}

function cellIndex(dim, x, y, z) {
  return x + dim[0] * (y + dim[1] * z);
}

function face(axis, plane, a, b) {
  const j = (axis + 1) % 3;
  const k = (axis + 2) % 3;
  return [[0, 0], [1, 0], [1, 1], [0, 1]].map(([v, w]) => {
    const point = [0, 0, 0];
    point[axis] = plane;
    point[j] = a + v;
    point[k] = b + w;
    return point;
  });
}

function bodyFaces(field) {
  const {dim, mask} = field;
  const result = [];
  for (let z = 0; z < dim[2]; z++) {
    for (let y = 0; y < dim[1]; y++) {
      for (let x = 0; x < dim[0]; x++) {
        const point = [x, y, z];
        if (!mask[cellIndex(dim, ...point)]) continue;
        for (let axis = 0; axis < 3; axis++) {
          for (let side = 0; side < 2; side++) {
            const neighbor = point.slice();
            neighbor[axis] += side ? 1 : -1;
            if (neighbor.every((v, i) => v >= 0 && v < dim[i]) &&
              mask[cellIndex(dim, ...neighbor)]) continue;
            result.push({
              pts: face(axis, point[axis] + side, point[(axis + 1) % 3], point[(axis + 2) % 3]),
              fill: FACE_COLORS[axis][side],
            });
          }
        }
      }
    }
  }
  return result;
}

function scalar(field, index, quantity) {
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

function fieldRange(field, quantity) {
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

// Interpolate the displayed field from its wet samples, including at the STL cut.
function sliceFaces(field, axis, index, color, read, edges, clip) {
  const {dim, mask} = field;
  const j = (axis + 1) % 3, k = (axis + 2) % 3;
  const across = dim[j], along = dim[k], pitch = across + 1;
  const sums = new Float32Array(pitch * (along + 1));
  const counts = new Uint8Array(sums.length);
  const point = [0, 0, 0];
  point[axis] = index;
  for (let b = 0; b < along; b++) {
    point[k] = b;
    for (let a = 0; a < across; a++) {
      point[j] = a;
      const cell = cellIndex(dim, ...point);
      if (mask[cell]) continue;
      const value = read(cell);
      const first = a + b * pitch;
      const vertices = [first, first + 1, first + pitch + 1, first + pitch];
      for (const v of vertices) {
        sums[v] += value;
        counts[v]++;
      }
    }
  }
  const vertexColors = Array.from(sums, (sum, i) => counts[i] ? color(sum / counts[i]) : null);
  const cut = [];
  for (let b = 0; b < along; b++) {
    point[k] = b;
    for (let a = 0; a < across; a++) {
      point[j] = a;
      const parts = clip?.cells.get(b * across + a);
      if (parts === null || parts?.length === 0 ||
        ((!clip || field.meta.planar) && mask[cellIndex(dim, ...point)])) continue;
      const first = a + b * pitch;
      const vertices = [first, first + 1, first + pitch + 1, first + pitch];
      const pts = parts ? null : face(axis, index + .5, a, b);
      if (!parts && vertices.every(i => counts[i])) {
        cut.push({pts, fills: vertices.map(i => vertexColors[i])});
        continue;
      }
      const polygons = parts ?? [{pts}];
      let fallback;
      for (const part of polygons) {
        const fills = part.pts.map(p => {
          const u = p[j] - a, v = p[k] - b;
          const weights = [(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v];
          let sum = 0, total = 0;
          for (const [i, vertex] of vertices.entries()) {
            if (!counts[vertex]) continue;
            total += weights[i];
            sum += (sums[vertex] / counts[vertex]) * weights[i];
          }
          if (total > 1e-8) return color(sum / total);
          fallback ??= exteriorSamplingWeights(polygons, point, axis, edges, mask);
          if (fallback.length) return color(fallback.reduce((acc, [cell, weight]) =>
            acc + weight * read(cell), 0));
          return null;
        });
        if (fills.every(Boolean)) cut.push({...part, fills});
      }
    }
  }
  return cut;
}

function sameMask(left, right) {
  if (!left || left.length !== right.length) return false;
  if (left === right) return true;
  for (let i = 0; i < left.length; i++) if (left[i] !== right[i]) return false;
  return true;
}

export async function createFieldScene(canvas, navCube) {
  const scene = await createVolumeScene(canvas, {navCube});
  let mask, dimensions, spacing, edges, body = [], cloud, current, currentColor, showParticles = false;
  let surface, stlSlices, geometryVersion = 0;
  let tracerSubsteps;
  let lineField, lineDensity, lineData;
  let surfaceField, phaseMesh;

  function draw(field, options) {
    const {dim, meta, mask: nextMask, u, p} = field;
    if (
      dim?.length !== 3 || !dim.every(v => Number.isInteger(v) && v > 0) ||
      meta?.spacing_m?.length !== 3 || !meta.spacing_m.every(v => Number.isFinite(v) && v > 0) ||
      nextMask?.length !== dim[0] * dim[1] * dim[2] ||
      u?.length !== nextMask.length * 3 || p?.length !== nextMask.length
    ) throw new Error('Invalid 3D flow field');
    const axis = Number(options.axis), index = Number(options.index);
    if (![0, 1, 2].includes(axis) || !Number.isInteger(index) || index < 0 || index >= dim[axis]) {
      throw new Error('Invalid slice position');
    }
    const isInterface = options.quantity === 'interface';
    const showPhase = isInterface || options.quantity === 'alpha';
    if (!['speed', 'u', 'v', 'w', 'cp', 'omega_z', 'swirl', 'alpha', 'interface'].includes(options.quantity) ||
        (showPhase && field.alpha?.length !== nextMask.length)) throw new Error('Invalid field quantity');

    const geometryChanged = !dimensions || !dim.every((value, i) =>
      dimensions[i] === value && spacing[i] === meta.spacing_m[i]
    ) || surface !== meta.surface || !sameMask(mask, nextMask);
    if (geometryChanged) {
      geometryVersion++;
      dimensions = dim.slice();
      spacing = meta.spacing_m.slice();
      mask = nextMask.slice();
      edges = dim.map((size, axis) => Array.from({length: size + 1}, (_, i) => i * spacing[axis]));
      surface = meta.surface;
      stlSlices = surface ? createStlSlices(surface, edges) : undefined;
      body = surface ? [] : bodyFaces(field);
      if (surface) scene.setSurface(surface);
      cloud = createVolumeTracers(field, canvas.clientWidth < 600 ? 480 : 960);
      lineField = null;
    }

    current = field;
    showParticles = Boolean(options.particles);
    tracerSubsteps = options.tracerSubsteps;
    const reference = isInterface ? null : options.reference;
    const read = index => scalar(field, index, options.quantity) -
      (reference ? scalar(reference, index, options.quantity) : 0);
    let range = fieldRange(options.scaleField ?? field, options.quantity);
    if (reference) {
      let limit = 0;
      for (let i = 0; i < nextMask.length; i++) {
        if (!nextMask[i]) limit = Math.max(limit, Math.abs(read(i)));
      }
      range = [-limit, limit];
    }
    const palette = options.quantity === 'speed' && !reference ? SPEED_COLORS : PRESSURE_COLORS;
    const color = value => colorRamp(value, range, palette);
    currentColor = index => color(read(index));
    const clip = isInterface ? null : stlSlices?.(axis, index);
    const cut = isInterface ? [] : sliceFaces(field, axis, index, color, read, edges, clip);
    const sliceOpacity = options.sliceOpacity ?? .91;
    const density = options.lineDensity ?? 1;
    if (isInterface) {
      if (surfaceField !== field) {
        const count = nextMask.length;
        const packed = new Float32Array(count * 8);
        for (let i = 0; i < count; i++) {
          packed[i * 4 + 3] = field.alpha[i];
          packed[(count + i) * 4 + 1] = nextMask[i];
        }
        phaseMesh = volumeMesh({grid: dim, size_m: dim.map((size, j) => size * spacing[j]),
          entrainment: meta.show_gas_pockets}, packed, 'surface', 0);
        surfaceField = field;
      }
      scene.display(phaseMesh);
    } else {
      scene.display({
        dim, edges, body, cut, sliceOpacity, sliceKey: [geometryVersion, axis, index].join('/'),
        sliceContour: clip?.contour,
        visible: {
          body: Boolean(options.body && !surface), slice: Boolean(options.slice), mesh: Boolean(options.grid),
          surface: Boolean(options.body && surface),
        },
      });
    }
    if (geometryChanged) {
      scene.fit();
      if (meta.planar) scene.focusSlice(axis, index + .5);
      else scene.setViewDirection([0.32, -0.74, 1.12]);
    }
    if (options.lines && (lineField !== field || lineDensity !== density)) {
      lineData = volumeStreamlines(field, density);
      lineField = field;
      lineDensity = density;
    }
    scene.streamlines(options.lines ? lineData : null, currentColor,
      [options.quantity, Boolean(reference), ...range].join('/'));
    scene.updateParticles(cloud, currentColor, showParticles);
    return {
      range, axis, index, cutCells: cut.length, sliceOpacity, lineDensity: density,
      streamlineSegments: options.lines ? lineData.length : 0,
      particleCount: showParticles ? cloud.count : 0,
      dimensions: dim.slice(), spacing: spacing.slice(),
      solidRepresentation: surface ? 'stl' : body.length ? 'voxel' : 'none',
      solidTriangles: surface ? surface.length / 9 : 0,
      sliceContourSegments: clip?.contour.length ?? 0,
      ...(isInterface ? {interfacePolygons: phaseMesh.body.length + phaseMesh.cut.length} : {}),
    };
  }

  function advanceParticles(seconds) {
    if (!current || !showParticles || !Number.isFinite(seconds) || seconds <= 0) return false;
    if (!cloud.advance(current, Math.min(seconds, 0.05), tracerSubsteps)) return false;
    scene.updateParticles(cloud, currentColor, true);
    return true;
  }

  return {
    onFrame: scene.onFrame, captureCameraView: scene.captureCameraView, restoreCameraView: scene.restoreCameraView,
    draw, advanceParticles, reset: () => {
      if (current?.meta.planar) scene.focusSlice(2, .5);
      else {scene.fit(); scene.setViewDirection([0.32, -0.74, 1.12]);}
    },
    clear() {
      if (!current) return;
      scene.display({dim: dimensions, edges, body, cut: [], visible: {}});
      scene.streamlines(null, currentColor, '');
      scene.updateParticles(cloud, currentColor, false);
      current = null;
      showParticles = false;
    },
    faceSlice(axis, index) {
      if (!current) return;
      scene.focusSlice(axis, index + .5);
    },
    fit: scene.fit, setProjection: scene.setProjection,
    setStandardView: scene.setStandardView, setViewDirection: scene.setViewDirection,
  };
}

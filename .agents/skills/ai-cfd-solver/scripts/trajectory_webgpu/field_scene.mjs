// @entry Render AI-predicted CFD volumes with the lightweight CFD 3D viewer.
import {createVolumeScene} from '/lightweight/vendor/mz-3d-viewer/scene.js';
import {createVolumeTracers, volumeStreamlines} from '/lightweight/volume-tracers.js';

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
  if (quantity === 'cp') return field.p[index];
  if (quantity === 'u') return field.u[index * 3];
  if (quantity === 'v') return field.u[index * 3 + 1];
  return Math.hypot(field.u[index * 3], field.u[index * 3 + 1], field.u[index * 3 + 2]);
}

function fieldRange(field, quantity) {
  if (quantity === 'u' || quantity === 'v') {
    const speed = field.meta.velocity_scale_m_s * (quantity === 'v' ? .3 : 1);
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

function sameMask(left, right) {
  if (!left || left.length !== right.length) return false;
  if (left === right) return true;
  for (let i = 0; i < left.length; i++) if (left[i] !== right[i]) return false;
  return true;
}

export async function createFieldScene(canvas, navCube) {
  const scene = await createVolumeScene(canvas, {navCube});
  let mask, dimensions, spacing, edges, body = [], cloud, current, currentColor, showParticles = false;
  let tracerSubsteps;
  let lineField, lineData;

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
    if (!['speed', 'u', 'v', 'cp'].includes(options.quantity)) throw new Error('Invalid field quantity');

    const geometryChanged = !dimensions || !dim.every((value, i) =>
      dimensions[i] === value && spacing[i] === meta.spacing_m[i]
    ) || !sameMask(mask, nextMask);
    if (geometryChanged) {
      dimensions = dim.slice();
      spacing = meta.spacing_m.slice();
      mask = nextMask.slice();
      edges = dim.map((size, axis) => Array.from({length: size + 1}, (_, i) => i * spacing[axis]));
      body = bodyFaces(field);
      cloud = createVolumeTracers(field, canvas.clientWidth < 600 ? 480 : 960);
      lineField = null;
    }

    current = field;
    showParticles = Boolean(options.particles);
    tracerSubsteps = options.tracerSubsteps;
    const range = fieldRange(field, options.quantity);
    const palette = options.quantity === 'speed' ? SPEED_COLORS : PRESSURE_COLORS;
    currentColor = index => colorRamp(scalar(field, index, options.quantity), range, palette);
    const j = (axis + 1) % 3, k = (axis + 2) % 3;
    const cut = [];
    for (let b = 0; b < dim[k]; b++) {
      for (let a = 0; a < dim[j]; a++) {
        const point = [0, 0, 0];
        point[axis] = index;
        point[j] = a;
        point[k] = b;
        const cell = cellIndex(dim, ...point);
        if (nextMask[cell]) continue;
        cut.push({pts: face(axis, index + 0.5, a, b), fill: currentColor(cell)});
      }
    }
    scene.display({
      dim, edges, body, cut, sliceKey: [axis, index, ...dim, ...spacing].join('/'),
      visible: {
        body: Boolean(options.body), slice: Boolean(options.slice), mesh: Boolean(options.grid),
        surface: false,
      },
    });
    if (geometryChanged) {
      scene.fit();
      scene.setViewDirection([0.32, -0.74, 1.12]);
    }
    if (options.lines && lineField !== field) {
      lineData = volumeStreamlines(field);
      lineField = field;
    }
    scene.streamlines(options.lines ? lineData : null, currentColor,
      options.quantity + '/' + range.join('/'));
    scene.updateParticles(cloud, currentColor, showParticles);
    return {
      range, axis, index, cutCells: cut.length,
      streamlineSegments: options.lines ? lineData.length : 0,
      particleCount: showParticles ? cloud.count : 0,
      dimensions: dim.slice(), spacing: spacing.slice(),
    };
  }

  function advanceParticles(seconds) {
    if (!current || !showParticles || !Number.isFinite(seconds) || seconds <= 0) return false;
    if (!cloud.advance(current, Math.min(seconds, 0.05), tracerSubsteps)) return false;
    scene.updateParticles(cloud, currentColor, true);
    return true;
  }

  return {
    draw, advanceParticles, reset: () => {scene.fit(); scene.setViewDirection([0.32, -0.74, 1.12]);},
    clear() {
      if (!current) return;
      scene.display({dim: dimensions, edges, body, cut: [], visible: {}});
      scene.streamlines(null, currentColor, '');
      scene.updateParticles(cloud, currentColor, false);
      current = null;
      showParticles = false;
    },
    faceSlice(axis) {
      if (!current) return;
      scene.setProjection('orthographic');
      scene.setViewDirection([[1, 0, 0], [0, 1, 0], [0, 0, 1]][axis]);
    },
    fit: scene.fit, setProjection: scene.setProjection,
    setStandardView: scene.setStandardView, setViewDirection: scene.setViewDirection,
  };
}

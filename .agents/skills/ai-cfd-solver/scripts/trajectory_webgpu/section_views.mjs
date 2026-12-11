// @entry Display one-dimensional profiles and physical XY planes in the shared workbench.
import {colorRgb, fieldRange, PRESSURE_COLORS, scalar, SPEED_COLORS} from './field_values.mjs';
import {createVolumeTracers, volumeStreamlines} from '/lightweight/volume-tracers.js';
import {createStlSlices} from '/lightweight/volume-stl-slice.js';

const CYAN = '#83e9ff';
const VIOLET = '#cbb5ff';
const ROSE = '#f5a7bf';
const INK = '#b8c8e1';
const GRID = '#324462';
const VORTEX = [[80, 115, 237], [102, 197, 244], [23, 37, 58], [232, 143, 141], [250, 98, 111]];
const format = value => Number.isFinite(value) ? String(Number(value.toPrecision(4))) : '—';
const clamp = (value, low, high) => Math.max(low, Math.min(value, high));
const rgb = color => 'rgb(' + color.join(',') + ')';

export function workbenchDimension(view) {
  if (!view?.planar) return 3;
  return view.dims.filter(size => size > 1).length <= 1 ? 1 : 2;
}

function prepareCanvas(canvas) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const ratio = Math.min(2, devicePixelRatio || 1);
  if (!width || !height) return null;
  const pixels = [Math.round(width * ratio), Math.round(height * ratio)];
  if (canvas.width !== pixels[0] || canvas.height !== pixels[1]) {
    [canvas.width, canvas.height] = pixels;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = '11px system-ui';
  ctx.textBaseline = 'middle';
  return {ctx, width, height};
}

function text(ctx, label, x, y, align = 'left', color = INK) {
  ctx.fillStyle = color;
  ctx.textAlign = align;
  ctx.fillText(label, x, y);
}

function line(ctx, x0, y0, x1, y1, color = GRID) {
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();
}

function marker(ctx, x, y, color) {
  ctx.fillStyle = '#172941';
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, 4, 0, 2 * Math.PI);
  ctx.fill();
  ctx.stroke();
}

function displayRange(field, options) {
  const {quantity, reference, scaleField} = options;
  if (reference) {
    let limit = 0;
    for (let i = 0; i < field.mask.length; i++) {
      if (!field.mask[i]) limit = Math.max(limit, Math.abs(scalar(field, i, quantity) - scalar(reference, i, quantity)));
    }
    return [-limit, limit];
  }
  return quantity === 'omega_z' && !scaleField?.meta.display_ranges?.omega_z ?
    [-25, 25] : fieldRange(scaleField ?? field, quantity);
}

function raster(field, options, range, palette, solidPath) {
  const [nx, ny] = field.dim;
  const image = document.createElement('canvas');
  image.width = nx;
  image.height = ny;
  const ctx = image.getContext('2d');
  const pixels = ctx.createImageData(nx, ny);
  for (let i = 0; i < nx * ny; i++) {
    const offset = (i % nx + (ny - 1 - Math.floor(i / nx)) * nx) * 4;
    const wet = !field.mask[i];
    if (wet && !options.slice || !wet && (!options.body || solidPath || field.meta.section_outline_m)) continue;
    const value = wet ? scalar(field, i, options.quantity) -
      (options.reference ? scalar(options.reference, i, options.quantity) : 0) : 0;
    pixels.data.set(wet ? colorRgb(value, range, palette) : [203, 216, 229], offset);
    pixels.data[offset + 3] = wet ? Math.round(255 * options.sliceOpacity) : 255;
  }
  ctx.putImageData(pixels, 0, 0);
  return image;
}

function surfacePath(field) {
  const {section_outline_m: outline, origin_m: origin, spacing_m: spacing} = field.meta;
  if (outline) {
    const points = outline.map(([x, y]) => [(x - origin[0]) / spacing[0], (y - origin[1]) / spacing[1]]);
    const path = new Path2D();
    path.moveTo(...points[0]);
    for (const point of points.slice(1)) path.lineTo(...point);
    path.closePath();
    return path;
  }
  if (!field.meta.surface) return null;
  const edges = field.dim.map((size, j) => Array.from({length: size + 1}, (_, i) => i * field.meta.spacing_m[j]));
  const contour = createStlSlices(field.meta.surface, edges)(2, 0).contour;
  if (!contour.length) return null;
  // The triangulated surface section can start on any edge. Join matching ends before filling.
  const key = point => point.slice(0, 2).map(value => value.toFixed(6)).join('/');
  const adjacency = new Map();
  for (const [a, b] of contour) {
    for (const [from, to] of [[a, b], [b, a]]) {
      const k = key(from);
      if (!adjacency.has(k)) adjacency.set(k, {point: from, next: new Set()});
      adjacency.get(k).next.add(key(to));
    }
  }
  if ([...adjacency.values()].some(node => node.next.size !== 2)) return null;
  const visited = new Set();
  const path = new Path2D();
  for (const [start, node] of adjacency) {
    if (visited.has(start)) continue;
    path.moveTo(node.point[0], node.point[1]);
    let current = start;
    do {
      visited.add(current);
      const next = [...adjacency.get(current).next].find(candidate => !visited.has(candidate));
      if (!next) break;
      const {point} = adjacency.get(next);
      path.lineTo(point[0], point[1]);
      current = next;
    } while (current !== start);
    path.closePath();
  }
  return path;
}

function readout(values, items) {
  values.replaceChildren(...items.map(([label, value, color]) => {
    const row = document.createElement('div');
    const title = document.createElement('dt');
    const number = document.createElement('dd');
    title.textContent = label;
    number.textContent = value;
    if (color) number.style.color = color;
    row.append(title, number);
    return row;
  }));
}

export function createSectionView(canvas, chart, pointLabel, values, update) {
  let display, probe, boxes = [], surfaces = new WeakMap(), clouds = new Map();
  const camera = {zoom: 1, x: .5, y: .5};

  function selectPoint(event) {
    if (!display) return;
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left, y = event.clientY - bounds.top;
    const box = boxes.find(box => x >= box.left && x <= box.left + box.w &&
      y >= box.top && y <= box.top + box.h);
    if (!box) return;
    if (display.dimension === 1) probe[1] = (box.top + box.h - y) / box.h;
    else {
      probe[0] = box.x0 + (x - box.left) / box.w * box.span;
      probe[1] = box.y0 + (box.top + box.h - y) / box.h * box.span;
    }
    update();
  }
  canvas.onpointerdown = event => {
    if (event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    selectPoint(event);
  };
  canvas.onpointermove = event => {
    if (canvas.hasPointerCapture(event.pointerId)) selectPoint(event);
  };
  canvas.onwheel = event => {
    if (display?.dimension !== 2) return;
    const bounds = canvas.getBoundingClientRect();
    const x = event.clientX - bounds.left, y = event.clientY - bounds.top;
    const box = boxes.find(box => x >= box.left && x <= box.left + box.w &&
      y >= box.top && y <= box.top + box.h);
    if (!box) return;
    event.preventDefault();
    const ux = (x - box.left) / box.w, uy = (box.top + box.h - y) / box.h;
    camera.zoom = clamp(camera.zoom * Math.exp(-Math.sign(event.deltaY) * .24), 1, 8);
    const span = 1 / camera.zoom;
    camera.x = clamp(box.x0 + ux * (box.span - span), 0, 1 - span) + span / 2;
    camera.y = clamp(box.y0 + uy * (box.span - span), 0, 1 - span) + span / 2;
    update();
  };
  canvas.onkeydown = event => {
    if (!display) return;
    const delta = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowDown: [0, -1], ArrowUp: [0, 1]}[event.key];
    if (!delta || (display.dimension === 1 && delta[0])) return;
    event.preventDefault();
    const {current, dimension} = display;
    const count = current.dim.find(size => size > 1) ?? 1;
    probe[0] = clamp(probe[0] + delta[0] / current.dim[0], 0, 1);
    probe[1] = clamp(probe[1] + delta[1] / (dimension === 1 ? count : current.dim[1]), 0, 1);
    update();
  };

  function profile(state, {ctx, width, height}) {
    const {current, steadyProfile, pair, options, quantityLabel} = state;
    const direction = Math.max(0, current.dim.findIndex(size => size > 1));
    const count = current.dim[direction];
    const origin = current.meta.origin_m[direction];
    const depth = count * current.meta.spacing_m[direction];
    const datasets = [
      {data: current, label: steadyProfile ? '启动解析解' : state.primaryName, color: CYAN},
      ...(steadyProfile ? [{data: steadyProfile, label: '稳态解析解', color: VIOLET}] :
        pair ? [{data: pair, label: state.referenceName, color: VIOLET}] : []),
    ];
    const samples = datasets.map(({data}) => Array.from({length: count}, (_, i) => scalar(data, i, options.quantity) -
      (options.reference ? scalar(options.reference, i, options.quantity) : 0)));
    const sharedRange = options.quantity === 'u' ?
      current.meta.display_ranges?.u ?? current.meta.display_ranges?.speed ?? [] : [];
    const all = [...samples.flat(), ...sharedRange];
    const min = Math.min(0, ...all), max = Math.max(0, ...all);
    const step = 10 ** Math.floor(Math.log10((max - min || .1) / 5));
    const low = Math.floor(min / step) * step, high = Math.ceil(max / step) * step || step;
    const span = high - low;
    const left = width < 460 ? 69 : 96, right = width - 22, top = 37, bottom = height - 42;
    const x = value => left + (value - low) / span * (right - left);
    const y = frac => bottom - frac * (bottom - top);
    boxes = [{left, top, w: right - left, h: bottom - top}];
    for (let i = 0; i <= 4; i++) {
      const f = i / 4;
      line(ctx, left, y(f), right, y(f));
      text(ctx, format(origin + f * depth), left - 7, y(f), 'right');
      const value = low + f * span;
      line(ctx, x(value), top, x(value), bottom);
      text(ctx, format(value), x(value), bottom + 13, 'center');
    }
    text(ctx, 'XYZ'[direction] + ' (m)', left, top - 12);
    text(ctx, quantityLabel, right, bottom + 31, 'right');
    const colorSize = (bottom - top) / count;
    for (let i = 0; i < count; i++) {
      ctx.fillStyle = rgb(colorRgb(samples[0][i], [low, high], SPEED_COLORS));
      ctx.fillRect(12, y((i + 1) / count), 16, colorSize + .5);
    }
    function atProbe(points) {
      const cell = clamp(probe[1] * count - .5, 0, count - 1);
      const lo = Math.floor(cell), hi = Math.ceil(cell);
      return points[lo] + (points[hi] - points[lo]) * (cell - lo);
    }
    const baseline = x(0);
    ctx.fillStyle = '#16365378';
    ctx.beginPath();
    ctx.moveTo(baseline, y(.5 / count));
    samples[0].forEach((value, i) => ctx.lineTo(x(value), y((i + .5) / count)));
    ctx.lineTo(baseline, y(1 - .5 / count));
    ctx.closePath();
    ctx.fill();
    ctx.setLineDash([4, 4]);
    line(ctx, left, y(probe[1]), right, y(probe[1]), '#7188a9');
    line(ctx, 9, y(probe[1]), 30, y(probe[1]), '#ecf8ff');
    ctx.setLineDash([]);
    for (const [i, series] of datasets.entries()) {
      const points = samples[i];
      ctx.strokeStyle = series.color;
      ctx.lineWidth = i === 0 ? 2.5 : 1.5;
      ctx.setLineDash(i ? [7, 5] : []);
      ctx.beginPath();
      points.forEach((value, j) => {
        const point = [x(value), y((j + .5) / count)];
        if (j) ctx.lineTo(...point);
        else ctx.moveTo(...point);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      line(ctx, left + 120 * i, 13, left + 17 + 120 * i, 13, series.color);
      text(ctx, series.label, left + 22 + 120 * i, 13);
      marker(ctx, x(atProbe(points)), y(probe[1]), series.color);
    }
    pointLabel.textContent = 'XYZ'[direction] + ' = ' + format(origin + probe[1] * depth) + ' m';
    readout(values, datasets.map((series, i) => [series.label,
      format(atProbe(samples[i])) + ' ' + state.unit, series.color]));
    return {range: [low, high], cutCells: count, streamlineSegments: 0, particleCount: 0};
  }

  function projectedProbe(field, x, y) {
    const ix = clamp(Math.floor(x * field.dim[0]), 0, field.dim[0] - 1);
    const iy = clamp(Math.floor(y * field.dim[1]), 0, field.dim[1] - 1);
    return ix + iy * field.dim[0];
  }

  function paintProbe(state) {
    const {current, run, referenceName} = state;
    const point = projectedProbe(current, ...probe);
    const [ox, oy] = current.meta.origin_m;
    const [dx, dy] = current.meta.spacing_m;
    pointLabel.textContent = 'X = ' + format(ox + (point % current.dim[0] + .5) * dx) +
      ' m   Y = ' + format(oy + (Math.floor(point / current.dim[0]) + .5) * dy) + ' m';
    const sample = field => field && !field.mask[point] ? field.u[point * 3 + 1] : NaN;
    const series = run.reference ?
      [{run: run.reference, name: referenceName, color: CYAN}, {run, name: 'AI 预测', color: ROSE}] :
      [{run, name: state.primaryName, color: CYAN}];
    readout(values, series.map(source => {
      const field = source.run.frames.get(state.frame);
      const value = sample(field ?? (source.run === run && state.primary !== 'reference' ? current : undefined));
      return [source.name, Number.isFinite(value) ? format(value) + ' m/s' : '—', source.color];
    }));
    if (chart.hidden) return;
    const canvasState = prepareCanvas(chart);
    if (!canvasState) return;
    const {ctx, width, height} = canvasState;
    const left = 40, right = width - 12, top = 15, bottom = height - 25;
    const start = run.times[0], stop = Math.max(run.times[run.latest], run.reference?.times.at(-1) ?? start);
    const timespan = Math.max(1e-6, stop - start);
    for (const source of series) source.points =
      [...source.run.frames.values()].map(field => [field.timeS, sample(field)]);
    const amplitude = Math.max(.05, ...series.flatMap(source =>
      source.points.map(([, v]) => Math.abs(v)).filter(Number.isFinite)));
    const increment = 10 ** Math.floor(Math.log10(amplitude));
    const peak = Math.ceil(amplitude / increment) * increment;
    const x = time => left + (time - start) / timespan * (right - left);
    const y = value => (bottom + top) / 2 - value / peak * (bottom - top) / 2;
    for (const value of [-peak, 0, peak]) {
      line(ctx, left, y(value), right, y(value));
      text(ctx, format(value), left - 4, y(value), 'right');
    }
    text(ctx, format(start), left, bottom + 13);
    text(ctx, format(stop) + ' s', right, bottom + 13, 'right');
    line(ctx, x(current.timeS), top, x(current.timeS), bottom, '#6981a5');
    for (const source of series) {
      ctx.strokeStyle = source.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      let contiguous = false;
      for (const [time, value] of source.points) {
        if (!Number.isFinite(value)) { contiguous = false; continue; }
        if (contiguous) ctx.lineTo(x(time), y(value));
        else ctx.moveTo(x(time), y(value));
        contiguous = true;
      }
      ctx.stroke();
      const value = sample(source.run.frames.get(state.frame));
      if (Number.isFinite(value)) marker(ctx, x(current.timeS), y(value), source.color);
    }
  }

  function drawPlane(view, box, ctx, particles = true) {
    const {field, image, lines, cloud, body, options} = view;
    const {left, top, w, h, span, x0, y0} = box;
    const [nx, ny] = field.dim;
    const x = cell => left + (cell / nx - x0) * w / span;
    const y = cell => top + h - (cell / ny - y0) * h / span;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, w, h);
    ctx.clip();
    ctx.fillStyle = '#111b2f';
    ctx.fillRect(left, top, w, h);
    ctx.drawImage(image, x(0), y(ny), w / span, h / span);
    if (body) {
      ctx.save();
      ctx.translate(x(0), y(0));
      ctx.scale(w / (nx * span), -h / (ny * span));
      ctx.fillStyle = '#cbd9e6';
      ctx.fill(body, 'evenodd');
      ctx.restore();
    }
    if (options.grid) {
      for (let i = 1; i < nx; i++) line(ctx, x(i), top, x(i), top + h, '#bed7ff35');
      for (let i = 1; i < ny; i++) line(ctx, left, y(i), left + w, y(i), '#bed7ff35');
    }
    ctx.strokeStyle = '#e0f8ff8f';
    ctx.beginPath();
    for (const {pts: [a, b]} of lines) {
      ctx.moveTo(x(a[0]), y(a[1]));
      ctx.lineTo(x(b[0]), y(b[1]));
    }
    ctx.stroke();
    if (particles && cloud) {
      ctx.fillStyle = '#edffffc0';
      for (let offset = 0; offset < cloud.positions.length; offset += 3) {
        ctx.fillRect(x(cloud.positions[offset]), y(cloud.positions[offset + 1]), 1.6, 1.6);
      }
    }
    marker(ctx, x(probe[0] * nx), y(probe[1] * ny), '#edffff');
    ctx.restore();
    ctx.strokeStyle = '#6480a6';
    ctx.strokeRect(left, top, w, h);
  }

  const frameLayer = document.createElement('canvas');
  function planar(state, size) {
    const {current, pair, options, unavailable} = state;
    const [nx, ny] = current.dim, [dx, dy] = current.meta.spacing_m;
    const range = displayRange(current, options);
    const palette = options.reference || ['omega_z', 'swirl'].includes(options.quantity) ? VORTEX :
      options.quantity === 'speed' ? SPEED_COLORS : PRESSURE_COLORS;
    const rows = pair ?
      [{field: pair, name: state.referenceName, options: {...options, reference: undefined}},
        {field: current, name: state.primaryName, options}] :
      [{field: unavailable ? null : current, name: state.primaryName, options}];
    if (state.missingPair) rows.unshift({field: null, name: '标准参考 · 当前时刻无可对齐的参考场', options});
    const {ctx, width, height} = size;
    const pitch = (height - 38) / rows.length;
    const span = 1 / camera.zoom;
    const fieldWidth = nx * dx, fieldHeight = ny * dy;
    const scale = Math.min((width - 66) / fieldWidth, Math.max(15, pitch - 22) / fieldHeight);
    boxes = [];
    let streamlineSegments = 0, particleCount = 0;
    for (const [row, view] of rows.entries()) {
      const top = row * pitch + 24, left = 48;
      const w = fieldWidth * scale, h = fieldHeight * scale;
      ctx.font = '600 13px system-ui';
      text(ctx, view.name, left, top - 12, 'left', '#edf4ff');
      ctx.font = '11px system-ui';
      if (!view.field) continue;
      const box = {left, top, w, h, span, x0: camera.x - span / 2, y0: camera.y - span / 2};
      const meta = view.field.meta;
      const geometry = meta.surface ?? meta.section_outline_m;
      if (geometry && !surfaces.has(geometry)) surfaces.set(geometry, surfacePath(view.field));
      const body = options.body && geometry ? surfaces.get(geometry) : null;
      const image = raster(view.field, view.options, range, palette, body);
      const lines = options.lines ? volumeStreamlines(view.field, options.lineDensity) : [];
      if (options.particles && !clouds.has(row)) clouds.set(row, createVolumeTracers(view.field, 260));
      const cloud = options.particles ? clouds.get(row) : null;
      streamlineSegments += lines.length;
      particleCount += cloud?.count ?? 0;
      const drawn = {field: view.field, body, options, image, lines, cloud};
      boxes.push({...box, drawn});
      drawPlane(drawn, box, ctx, false);
      const [ox, oy] = meta.origin_m;
      for (let tick = 0; tick <= 4; tick++) {
        const f = tick / 4;
        text(ctx, format(oy + (box.y0 + f * span) * fieldHeight), left - 6, top + h * (1 - f), 'right');
        if (row === rows.length - 1) {
          text(ctx, format(ox + (box.x0 + f * span) * fieldWidth), left + f * w, top + h + 13, 'center');
        }
      }
      if (row === rows.length - 1) text(ctx, 'X (m)', left + w, top + h + 28, 'right');
      text(ctx, 'Y (m)', left - 7, top + h + 13, 'right');
    }
    if (particleCount) {
      frameLayer.width = canvas.width;
      frameLayer.height = canvas.height;
      frameLayer.getContext('2d').drawImage(canvas, 0, 0);
    }
    paintProbe(state);
    return {
      range, cutCells: nx * ny - current.mask.reduce((sum, solid) => sum + solid, 0),
      streamlineSegments, particleCount, palette,
    };
  }

  function draw(state) {
    display = state;
    if (!probe) {
      probe = [.5, .5];
      if (state.dimension === 2) {
        const [nx, ny] = state.current.dim;
        let last = -1;
        for (let i = 0; i < nx * ny; i++) if (state.current.mask[i]) last = Math.max(last, i % nx);
        if (last > 0 && last < nx - 1) probe[0] = clamp((last + 1) / nx + .15, .2, .85);
      }
    }
    const size = prepareCanvas(canvas);
    const {dimension, current, options} = state;
    const receipt = size ? dimension === 1 ? profile(state, size) : planar(state, size) :
      {range: displayRange(current, options)};
    return {dimensions: current.dim, spacing: current.meta.spacing_m, axis: options.axis, index: options.index,
      ...receipt};
  }

  return {
    draw,
    resetZoom() { Object.assign(camera, {zoom: 1, x: .5, y: .5}); update(); },
    clear() {
      display = probe = undefined;
      boxes = [];
      surfaces = new WeakMap();
      clouds = new Map();
      Object.assign(camera, {zoom: 1, x: .5, y: .5});
      prepareCanvas(canvas);
      prepareCanvas(chart);
      readout(values, []);
      pointLabel.textContent = '';
    },
    advanceParticles(seconds) {
      if (display?.dimension !== 2 || seconds <= 0) return false;
      let advanced = false;
      for (const {drawn} of boxes) {
        if (drawn.cloud?.advance(drawn.field, seconds, 4)) advanced = true;
      }
      if (!advanced) return false;
      const size = prepareCanvas(canvas);
      if (!size) return false;
      const {ctx, width, height} = size;
      ctx.drawImage(frameLayer, 0, 0, width, height);
      for (const {left, top, w, h, x0, y0, span, drawn} of boxes) {
        if (!drawn.cloud) continue;
        const [nx, ny] = drawn.field.dim;
        const {positions} = drawn.cloud;
        ctx.save();
        ctx.beginPath();
        ctx.rect(left, top, w, h);
        ctx.clip();
        ctx.fillStyle = '#edffffc0';
        for (let i = 0; i < positions.length; i += 3) {
          ctx.fillRect(left + (positions[i] / nx - x0) * w / span,
            top + h - (positions[i + 1] / ny - y0) * h / span, 1.6, 1.6);
        }
        ctx.restore();
      }
      return true;
    },
  };
}

import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {gunzipSync} from 'node:zlib';
import {createStlSlices, exteriorSamplingWeights} from '../web/volume-stl-slice.js';

function boxTriangles(min, max) {
  const vertices = Array.from({length: 8}, (_, i) => min.map((v, axis) => i & (1 << axis) ? max[axis] : v));
  const faces = [[0,2,3,1], [4,5,7,6], [0,1,5,4], [2,6,7,3], [0,4,6,2], [1,3,7,5]];
  return Float32Array.from(faces.flatMap(([a,b,c,d]) => [a,b,c,a,c,d].flatMap(i => vertices[i])));
}

function exteriorFraction(plan, axis, width, col, row) {
  const pieces = plan.cells.get(row * width + col);
  if (pieces === undefined) return 1;
  const u = (axis + 1) % 3, v = (axis + 2) % 3;
  let area = 0;
  for (const {pts, gridSides} of pieces ?? []) {
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      area += (a[u] - col) * (b[v] - row) - (a[v] - row) * (b[u] - col);
      if (gridSides[i]) assert.ok((a[u] === b[u] && [col, col + 1].includes(a[u])) ||
        (a[v] === b[v] && [row, row + 1].includes(a[v])));
    }
  }
  return area / 2;
}

test('all three slice axes preserve the exact exterior of a box on a graded grid', () => {
  const edges = [[0,.5,1.5,2,3.5,4.5], [0,.25,1,1.75,3,4.5], [0,.75,1.5,2.75,3.5,4.5]];
  const min = [1,.8125,.625], max = [2.75,3.1875,3.25];
  const slices = createStlSlices(boxTriangles(min, max), edges);
  const occupied = (axis, i) => {
    const a = edges[axis][i], b = edges[axis][i+1];
    return Math.max(0, Math.min(b, max[axis]) - Math.max(a, min[axis])) / (b - a);
  };
  for (let axis = 0; axis < 3; axis++) {
    const u = (axis + 1) % 3, v = (axis + 2) % 3, width = edges[u].length - 1;
    for (let layer = 0; layer < edges[axis].length - 1; layer++) {
      const plan = slices(axis, layer);
      assert.ok(plan);
      assert.equal(slices(axis, layer), plan);
      const level = (edges[axis][layer] + edges[axis][layer+1]) / 2;
      const intersects = level >= min[axis] && level < max[axis];
      for (let row = 0; row < edges[v].length - 1; row++) for (let col = 0; col < width; col++) {
        const expected = intersects ? 1 - occupied(u, col) * occupied(v, row) : 1;
        const exterior = exteriorFraction(plan, axis, width, col, row);
        assert.ok(Math.abs(exterior - expected) < 1e-10, `${axis}/${layer}/${col}/${row} = ${exterior}, expected ${expected}`);
      }
    }
  }
});

test('slice intersections hit physical grid edges and retain unprojected solver points', () => {
  const edges = [[0,1,3,5], [0,1,2,4], [0,1,2,3]];
  const markers = [[.5,.5,.2,1], [2.5,1.25,1,1], [.5,.5,2.8,1]];
  const slice = createStlSlices(boxTriangles([.5,.5,.1], [2.5,1.5,2.9]), edges, markers)(2, 0);
  const points = slice.intersections.map(p => p.join('/')).sort();
  assert.deepEqual(points, ['0.5/1/0.5', '1.75/1/0.5', '1/0.5/0.5', '1/1.5/0.5'].sort());
  assert.deepEqual(slice.markers, [markers[0]]);
});

test('the Ahmed rear corner retains exterior geometry even where the field mask has no sample', () => {
  const file = name => new URL(`../web/samples/${name}`, import.meta.url);
  const stl = readFileSync(file('ahmed-standard-25.stl'));
  const triangles = stl.readUInt32LE(80), positions = new Float32Array(triangles * 9);
  for (let i = 0; i < triangles; i++) for (let j = 0; j < 9; j++) {
    positions[9*i+j] = stl.readFloatLE(96+50*i+4*j);
  }
  const xml = gunzipSync(readFileSync(file('ahmed-25.vtr.gz'))).toString();
  const data = name => Buffer.from(xml.match(new RegExp(`Name="${name}"[^>]*>([^<]+)`))[1], 'base64').subarray(4);
  const {cell_edges_m:edges, grid_cells:dim, run} = JSON.parse(data('manifest_utf8'));
  const mask = data('solid_mask'), [nx, ny] = dim;
  const markers = run.case.immersed_wall.markers;
  const slices = createStlSlices(positions, edges, markers);
  for (const [axis, depth] of dim.entries()) for (let i = 0; i < depth; i++) assert.ok(slices(axis, i), `${axis}/${i}`);
  // Independently integrate the vtkCutter contours in square metres.
  for (const [axis, layer, expected] of [[0,38,.102535567], [1,19,.352415178], [2,32,.286917599]]) {
    const u = (axis + 1) % 3, v = (axis + 2) % 3, plan = slices(axis, layer);
    let area = 0;
    for (const cell of plan.cells.keys()) {
      const col = cell % dim[u], row = Math.floor(cell / dim[u]);
      area += (1 - exteriorFraction(plan, axis, dim[u], col, row)) *
        (edges[u][col + 1] - edges[u][col]) * (edges[v][row + 1] - edges[v][row]);
    }
    assert.ok(Math.abs(area - expected) < 1e-8, `${axis}/${layer} solid area = ${area}`);
  }
  const plan = slices(2, 32);
  assert.ok(plan.intersections.some(([x, y, z]) => x >= 40 && x <= 41 && y >= 19 && y <= 20 && z === 32.5));
  assert.ok(plan.markers.some(([x,y]) => x > 2.9 && y > .28));
  assert.ok(plan.markers.every(marker => markers.includes(marker) && marker[2] >= edges[2][32] && marker[2] < edges[2][33]));
  // STL section integrated independently on the registered Z midplane.
  for (const [x, y, solid, expected] of [[40,19,1,.437], [41,19,0,.941], [41,18,1,.086]]) {
    assert.equal(mask[x+nx*(y+ny*32)], solid);
    assert.ok(Math.abs(exteriorFraction(plan, 2, nx, x, y) - expected) < .0005);
  }
  const stencil = exteriorSamplingWeights(plan.cells.get(19 * nx + 40), [40,19,32], 2, edges, mask);
  assert.ok(stencil.length > 0);
  assert.ok(stencil.every(([index, weight]) => !mask[index] && weight > 0 && Math.floor(index/(nx*ny)) === 32));
  assert.ok(Math.abs(stencil.reduce((sum, [,weight]) => sum + weight, 0) - 1) < 1e-12);
  const pressure = data('pressure_pa');
  const reconstructed = stencil.reduce((sum, [index, weight]) => sum + weight * pressure.readFloatLE(index*4), 0);
  assert.ok(Number.isFinite(reconstructed) && reconstructed < -100);
});

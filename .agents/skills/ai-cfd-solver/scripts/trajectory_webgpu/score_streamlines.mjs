// @entry Match instantaneous CFD and AI streamlines at equal physical arclength.
import {createHash} from 'node:crypto';
import {readFile, writeFile} from 'node:fs/promises';
import {join, relative, resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {volumeStreamlines} from '../../../lightweight-cfd/web/volume-tracers.js';

const INLET_Y_COUNT = 14;
const INLET_Z_FRACTIONS = [0.22, 0.52, 0.78];

function triplet(values, valid) {
  return Array.isArray(values) && values.length === 3 && values.every(valid);
}

function readWords(bytes, word) {
  if (bytes.length % 4 !== 0) throw new Error('Invalid 32-bit binary field length');
  return Array.from({length: bytes.length / 4}, (_, i) => bytes[word](i * 4));
}

function fieldAt(view, mask, wet, values, frame) {
  const velocity = new Float32Array(mask.length * 3);
  const scale = view.velocity_scale_m_s;
  const offset = frame * wet.length * 4;
  let max = 0;
  for (let point = 0; point < wet.length; point++) {
    const index = offset + point * 4;
    const dst = wet[point] * 3;
    for (let axis = 0; axis < 3; axis++) {
      const value = values[index + axis] * scale;
      if (!Number.isFinite(value)) throw new Error('Nonfinite velocity in a wet cell');
      velocity[dst + axis] = value;
    }
    max = Math.max(max, Math.hypot(velocity[dst], velocity[dst + 1], velocity[dst + 2]));
  }
  return {dim: view.dims, meta: {spacing_m: view.spacing_m}, u: velocity, mask, max};
}

function inletSeeds([, ny, nz]) {
  const seeds = [];
  for (const fraction of INLET_Z_FRACTIONS) {
    for (let j = 0; j < INLET_Y_COUNT; j++) {
      seeds.push([0.5, ny * (j + 0.5) / INLET_Y_COUNT, nz * fraction]);
    }
  }
  return seeds;
}

function inletPaths(segments, seeds) {
  const next = new Map();
  const tails = new Set();
  for (const {pts: [from, to]} of segments) {
    next.set(from, [...(next.get(from) ?? []), to]);
    tails.add(to);
  }
  const startingPoints = new Map();
  for (const point of next.keys()) {
    if (!tails.has(point) && point[0] === 0.5) {
      const key = point.join(',');
      if (startingPoints.has(key)) throw new Error('Ambiguous inlet streamline seed');
      startingPoints.set(key, point);
    }
  }
  return seeds.map(seed => {
    let point = startingPoints.get(seed.join(','));
    if (!point) return [];
    const path = [point];
    while (next.has(point)) {
      const targets = next.get(point);
      if (targets.length !== 1 || path.length > segments.length) {
        throw new Error('Inlet integration returned a fork or cycle');
      }
      point = targets[0];
      path.push(point);
    }
    return path;
  });
}

function pointAtArclength(path, lengthM, spacing) {
  let remaining = lengthM;
  for (let i = 1; i < path.length; i++) {
    const from = path[i - 1], to = path[i];
    const delta = to.map((value, axis) => (value - from[axis]) * spacing[axis]);
    const segmentM = Math.hypot(...delta);
    if (remaining <= segmentM && segmentM > 0) {
      return from.map((value, axis) => value * spacing[axis] + delta[axis] * remaining / segmentM);
    }
    remaining -= segmentM;
  }
  return null;
}

function compareAtArc(predicted, truth, lengthM, spacing, seeds, threshold) {
  let matched = 0, bothShort = 0, predictionOnly = 0, truthOnly = 0;
  const distanceBySeed = Array(seeds.length).fill(null);
  const failed = [];
  for (const [i, seed] of seeds.entries()) {
    const actual = pointAtArclength(predicted[i], lengthM, spacing);
    const expected = pointAtArclength(truth[i], lengthM, spacing);
    if (actual && expected) {
      matched++;
      distanceBySeed[i] = Math.hypot(...actual.map((value, axis) => value - expected[axis]));
    } else {
      if (actual) predictionOnly++;
      else if (expected) truthOnly++;
      else bothShort++;
      failed.push({seed_cell: seed, predicted_reached: !!actual, cfd_reached: !!expected});
    }
  }
  return {
    arc_length_m: lengthM, seeds: seeds.length, matched, coverage: matched / seeds.length,
    cfd_reached: matched + truthOnly, predicted_reached: matched + predictionOnly,
    prediction_only: predictionOnly, cfd_only: truthOnly, both_short: bothShort,
    sufficient_coverage: matched / seeds.length >= threshold,
    ...distanceSummary(distanceBySeed.filter(value => value !== null)),
    distance_by_seed_m: distanceBySeed,
    failed_seeds: failed,
  };
}

function distanceSummary(distances) {
  distances.sort((a, b) => a - b);
  const n = distances.length;
  return {
    mean_distance_m: n ? distances.reduce((sum, value) => sum + value, 0) / n : null,
    p95_distance_m: n ? distances[Math.ceil(0.95 * n) - 1] : null,
    max_distance_m: n ? distances.at(-1) : null,
  };
}

export async function scoreBundle(directory, frames, arcCells, coverageThreshold) {
  const paths = ['view.json', 'wet-indices.u32', 'truth.f32', 'reference.f32'];
  const [header, wetBytes, truthBytes, predictedBytes] = await Promise.all(
    paths.map(name => readFile(join(directory, name))),
  );
  const view = JSON.parse(header);
  const {dims, spacing_m: spacing, times_s: times, velocity_scale_m_s: scale} = view;
  if (!triplet(dims, v => Number.isInteger(v) && v >= 2) ||
      !triplet(spacing, v => Number.isFinite(v) && v > 0) ||
      !Array.isArray(times) || !times.every((t, i) => Number.isFinite(t) && (i === 0 || t > times[i - 1])) ||
      !Number.isFinite(scale) || scale <= 0) {
    throw new Error('Invalid physical viewing grid or frame times');
  }
  const count = dims.reduce((a, b) => a * b, 1);
  const wet = readWords(wetBytes, 'readUInt32LE');
  if (wet.length === 0 || new Set(wet).size !== wet.length || wet.some(cell => cell >= count)) {
    throw new Error('Invalid fluid cell mapping');
  }
  if ([truthBytes, predictedBytes].some(bytes => bytes.length !== times.length * wet.length * 16)) {
    throw new Error('Expected four FP32 channels per wet point per frame');
  }
  const mask = new Uint8Array(count).fill(1);
  for (const index of wet) mask[index] = 0;
  const actual = readWords(predictedBytes, 'readFloatLE');
  const expected = readWords(truthBytes, 'readFloatLE');
  const seeds = inletSeeds(dims);
  const truthGrid = createHash('sha256')
    .update(JSON.stringify([dims, view.origin_m, spacing, times, scale]))
    .update(wetBytes).update(truthBytes).digest('hex');
  return {
    bundle: relative(process.cwd(), directory) || '.', source: paths,
    truth_grid_sha256: truthGrid,
    grid_cells_xyz: dims, valid_fluid_cells: wet.length,
    inlet_seed_count: seeds.length, inlet_seeds_cell_xyz: seeds, coverage_threshold: coverageThreshold,
    frames: frames.map(frame => {
      if (frame < 0 || frame >= times.length) {
        throw new Error('Frame ' + frame + ' is absent from ' + directory);
      }
      const ai = inletPaths(volumeStreamlines(fieldAt(view, mask, wet, actual, frame)), seeds);
      const cfd = inletPaths(volumeStreamlines(fieldAt(view, mask, wet, expected, frame)), seeds);
      return {
        frame, time_s: times[frame], ai_paths_started: ai.filter(path => path.length).length,
        cfd_paths_started: cfd.filter(path => path.length).length,
        comparisons: arcCells.map(cells => ({
          arc_streamwise_cells: cells, ...compareAtArc(ai, cfd, cells * spacing[0], spacing, seeds, coverageThreshold),
        })),
      };
    }),
  };
}

function commonComparisons(bundles) {
  const groups = new Map();
  for (const bundle of bundles) {
    const current = groups.get(bundle.truth_grid_sha256) ?? [];
    current.push(bundle);
    groups.set(bundle.truth_grid_sha256, current);
  }
  const reports = [];
  for (const [truthGrid, models] of groups) {
    if (models.length < 2) continue;
    const [first] = models;
    reports.push({
      truth_grid_sha256: truthGrid,
      frames: first.frames.map((item, frameIndex) => ({
        frame: item.frame, time_s: item.time_s,
        comparisons: item.comparisons.map((arc, arcIndex) => {
          const rows = models.map(model => model.frames[frameIndex].comparisons[arcIndex]);
          const common = arc.distance_by_seed_m
            .map((_, seed) => seed)
            .filter(seed => rows.every(row => row.distance_by_seed_m[seed] !== null));
          return {
            arc_length_m: arc.arc_length_m, arc_streamwise_cells: arc.arc_streamwise_cells,
            common_seed_count: common.length, common_coverage: common.length / first.inlet_seed_count,
            sufficient_coverage: common.length / first.inlet_seed_count >= first.coverage_threshold,
            models: models.map((model, i) => ({
              bundle: model.bundle,
              ...distanceSummary(common.map(seed => rows[i].distance_by_seed_m[seed])),
            })),
          };
        }),
      })),
    });
  }
  return reports;
}

function numberList(input, valid) {
  const values = (input ?? '').split(',').map(part => Number(part.trim() || NaN));
  if (!values.every(valid) || new Set(values).size !== values.length) throw new Error('Invalid numeric list');
  return values;
}

async function main(argv) {
  const bundles = [];
  let frames = [8, 12, 20], arcs = [10, 20, 30], output;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === '--frames') frames = numberList(argv[++i], v => Number.isInteger(v) && v >= 0);
    else if (arg === '--arc-cells') arcs = numberList(argv[++i], v => Number.isFinite(v) && v > 0);
    else if (arg === '--output') {
      output = argv[++i];
      if (!output) throw new Error('Expected a JSON output path');
    } else if (arg.startsWith('-')) throw new Error('Unknown argument ' + arg);
    else bundles.push(arg);
  }
  if (!bundles.length) {
    throw new Error('Usage: node score_streamlines.mjs BUNDLE [BUNDLE ...] [--frames 8,12,20] [--arc-cells 10,20,30] [--output metrics.json]');
  }
  const result = {
    format: 'ai-cfd-inlet-streamline-score-v1',
    metric: 'Same inlet seed and physical arclength in matched instantaneous velocity fields. Distances use only seeds reaching the requested arclength in both fields.',
    bundles: [],
  };
  for (const directory of bundles) result.bundles.push(await scoreBundle(directory, frames, arcs, 0.8));
  result.common_seed_comparisons = commonComparisons(result.bundles);
  const data = JSON.stringify(result, null, 2) + '\n';
  if (output) await writeFile(output, data);
  else process.stdout.write(data);
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  await main(process.argv.slice(2));
}

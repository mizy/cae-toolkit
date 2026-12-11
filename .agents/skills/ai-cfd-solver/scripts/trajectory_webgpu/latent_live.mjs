// @entry Open the shared latent model once and bind a workbench scene.
export async function loadLatentModel(ort, config, response) {
  const graphs = await Promise.all([config.stepUrl, config.queryUrl].map(async url =>
    (await response(url)).arrayBuffer()));
  const options = {executionProviders: ['webgpu']};
  const preferredOutputLocation = {next_state: 'gpu-buffer', query_state: 'gpu-buffer'};
  if (config.correctionGate) preferredOutputLocation.confidence = 'gpu-buffer';
  const step = await ort.InferenceSession.create(graphs[0], {
    ...options, preferredOutputLocation,
  });
  try {
    const query = await ort.InferenceSession.create(graphs[1], options);
    return {step, query};
  } catch (error) {
    await step.release();
    throw error;
  }
}

export async function openLatentCase(ort, {step, query}, config, response, readSurface) {
  const {view, latent, surfaceUrl} = config;
  const {root, inputs, points, steady, seconds, velocity_frame: axes} = latent;
  const [entries, indexBytes, surfaceBytes] = await Promise.all([
    Promise.all(Object.entries(inputs).map(async ([name, {file, shape, type}]) => {
      const constructors = {float32: Float32Array, int32: Int32Array, bool: Uint8Array};
      return [name, new ort.Tensor(type, new constructors[type](await (await response(root + file)).arrayBuffer()), shape)];
    })),
    response(root + 'wet-indices.u32').then(r => r.arrayBuffer()),
    surfaceUrl && response(surfaceUrl).then(r => r.arrayBuffer()),
  ]);
  const indices = new Uint32Array(indexBytes);
  const meta = {...view};
  if (surfaceBytes) meta.surface = readSurface(surfaceBytes, meta);
  if (points !== indices.length || (!steady && !(seconds > 0))) throw Error('共享模型的显示坐标或时间步无效');
  const {state: initial, static: geometry, ids, weights, ...conditions} = Object.fromEntries(entries);
  const chunks = [];
  for (let start = 0; start < points; start += 8192) {
    const end = Math.min(start + 8192, points);
    const slice = tensor => {
      const width = tensor.dims[1];
      return new ort.Tensor(tensor.type, tensor.data.subarray(start * width, end * width), [end - start, width]);
    };
    chunks.push({start, static: slice(geometry), ids: slice(ids), weights: slice(weights)});
  }
  const velocity = [0, 1, 2].map(axis => {
    const row = axes.findIndex(vector => vector[axis] !== 0);
    return {component: row, sign: axes[row][axis]};
  });
  let state = initial;

  async function readField(queryState) {
    const values = new Float32Array(points * 4);
    for (const {start, ...inputs} of chunks) {
      const {field} = await query.run({...inputs, state: queryState});
      try {
        const data = field.data;
        for (let i = 0; i < data.length / 5; i++) {
          const source = 5 * i, target = 4 * (start + i);
          for (let axis = 0; axis < 3; axis++) {
            const {component, sign} = velocity[axis];
            if (!meta.planar || axis < 2) values[target + axis] = sign * data[source + component];
          }
          if (meta.pressure_available !== false) values[target + 3] = data[source + 3];
        }
      } finally {
        field.dispose();
      }
    }
    return values;
  }

  async function advance() {
    const begin = performance.now();
    const {
      next_state: candidate, query_state: refined, confidence,
    } = await step.run({...conditions, state});
    const decodeStart = performance.now();
    try {
      const field = await readField(refined);
      if (state !== initial) state.dispose();
      state = candidate;
      return {field, fieldDecodeMs: performance.now() - decodeStart, total_ms: performance.now() - begin};
    } finally {
      if (state !== candidate) candidate.dispose();
      refined.dispose();
      confidence?.dispose();
    }
  }

  return {
    meta,
    async predict() {
      if (state !== initial) state.dispose();
      state = initial;
      if (steady) return {...await advance(), indices};
      const start = performance.now();
      const field = await readField(initial);
      return {field, indices, fieldDecodeMs: performance.now() - start};
    },
    advance: steady ? undefined : advance,
    time: step => meta.times_s[0] + step * seconds,
    dispose() {
      if (state !== initial) state.dispose();
      for (const [, tensor] of entries) tensor.dispose();
      for (const {static: features, ids, weights} of chunks) {
        features.dispose();
        ids.dispose();
        weights.dispose();
      }
    },
  };
}

// @entry Read a registered result independently of the inference runtime.
export async function openResultArchive(config, response, readSurface) {
  const meta = {...config.view};
  const times = meta.times_s;
  if (!times?.length || times.some((time, i) => !Number.isFinite(time) || i && time <= times[i - 1])) {
    throw Error('结果时间轴无效');
  }
  const [indexBytes, surfaceBytes] = await Promise.all([
    response(config.root + 'wet-indices.u32').then(r => r.arrayBuffer()),
    config.surfaceUrl && response(config.surfaceUrl).then(r => r.arrayBuffer()),
  ]);
  const indices = new Uint32Array(indexBytes);
  if (indices.length !== config.points) throw Error('结果索引与场大小不一致');
  if (surfaceBytes) meta.surface = readSurface(surfaceBytes, meta);
  const stride = config.points * (meta.phase_model === 'water-air' ? 5 : 4);
  const cache = new Map();

  function load(id) {
    if (!config.variants.some(item => item.id === id)) throw Error('找不到所选结果');
    if (!cache.has(id)) {
      const request = response(config.root + id + '.f32').then(r => r.arrayBuffer()).then(bytes => {
        const frames = new Float32Array(bytes);
        if (frames.length !== times.length * stride) throw Error('流场数据与时间轴不匹配');
        return index => frames.subarray(index * stride, (index + 1) * stride);
      }).catch(error => {
        cache.delete(id);
        throw error;
      });
      cache.set(id, request);
    }
    return cache.get(id);
  }

  return {
    meta, indices, load,
    dispose() {cache.clear();},
  };
}

// @entry Recover the last completed run on the model's display grid.
export async function loadPrediction(config, response, readSurface) {
  const stored = await response(config.predictionUrl);
  if (stored.status === 204) return null;
  const {root, points} = config.latent;
  const archive = await openResultArchive({...config, root, points, variants: [{id: 'ai'}]}, path =>
    path === root + 'ai.f32' ? Promise.resolve(stored) : response(path), readSurface);
  return {...archive, read: await archive.load('ai')};
}

// @entry Load a live reference only when its case, geometry and sampling lattice match.
export async function loadLiveReference(config, live, response, readSurface) {
  const matched = live.caseSha256 ? config.view.case_sha256 === live.caseSha256 :
    live.referenceId && config.id === live.referenceId;
  if (!matched) {
    throw Error('CFD 参考的几何或工况与当前预测不同');
  }
  const {meta, indices, load} = await openResultArchive(config, response, readSurface);
  const keys = ['dims', 'origin_m', 'spacing_m'];
  if (!live.referenceAverage) keys.push('times_s');
  for (const key of keys) {
    if (meta[key]?.length !== live.meta[key]?.length ||
        !meta[key]?.every((value, i) => value === live.meta[key][i])) {
      throw Error('CFD 参考的流场采样与当前预测不同');
    }
  }
  if (meta.velocity_scale_m_s !== live.meta.velocity_scale_m_s || meta.pressure_label !== live.meta.pressure_label ||
      meta.phase_model !== live.meta.phase_model || indices.length !== live.indices.length ||
      !indices.every((value, i) => value === live.indices[i])) {
    throw Error('CFD 参考的流场采样与当前预测不同');
  }
  if (!live.caseSha256 && (meta.surface || live.meta.surface) && (!meta.surface || !live.meta.surface ||
      meta.surface.length !== live.meta.surface.length ||
      !meta.surface.every((value, i) => value === live.meta.surface[i]))) {
    throw Error('CFD 参考的实体轮廓与当前预测不同');
  }
  const read = await load(config.reference);
  if (!live.referenceAverage) return {meta, read};
  if (live.meta.times_s.length !== 1 || meta.times_s.length < 2) throw Error('平均参考场需要完整时序');
  const first = read(0);
  const sum = new Float64Array(first.length);
  for (let frame = 1; frame < meta.times_s.length; frame++) {
    const next = read(frame), previous = read(frame - 1);
    const halfDt = (meta.times_s[frame] - meta.times_s[frame - 1]) / 2;
    for (let i = 0; i < sum.length; i++) sum[i] += (previous[i] + next[i]) * halfDt;
  }
  const duration = meta.times_s.at(-1) - meta.times_s[0];
  const mean = Float32Array.from(sum, value => value / duration);
  return {meta: {...meta, times_s: live.meta.times_s}, read: () => mean};
}

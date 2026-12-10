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

// @entry Load a live reference only when its case, geometry and sampling lattice match.
export async function loadLiveReference(config, live, response, readSurface) {
  const matched = live.caseSha256 ? config.view.case_sha256 === live.caseSha256 :
    live.referenceId && config.id === live.referenceId && config.view.planar && live.meta.planar;
  if (!matched) {
    throw Error('CFD 参考的几何或工况与当前预测不同');
  }
  const {meta, indices, load} = await openResultArchive(config, response, readSurface);
  for (const key of ['dims', 'origin_m', 'spacing_m', 'times_s']) {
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
  if (!live.caseSha256 && (!meta.surface || !live.meta.surface ||
      meta.surface.length !== live.meta.surface.length ||
      !meta.surface.every((value, i) => value === live.meta.surface[i]))) {
    throw Error('CFD 参考的圆柱轮廓与当前预测不同');
  }
  return {meta, read: await load(config.reference)};
}

// @entry Select an inspection case and resolve its same-origin assets.
export async function inspectionAssets(query, parameter) {
  const url = new URL(query.get(parameter), location.href);
  if (url.origin !== location.origin) throw Error('检查清单须与工作台来自同一站点');
  function assetUrl(path) {
    const target = new URL(path, url);
    if (target.origin !== url.origin) throw Error('算例数据须与检查清单来自同一站点');
    return target;
  }
  async function asset(path) {
    const response = await fetch(assetUrl(path));
    if (!response.ok) throw Error('读取算例数据失败 · HTTP '+response.status);
    return response;
  }
  const manifest = await (await asset(url)).json();
  const examples = manifest.cases;
  if (!Array.isArray(examples) || !examples.length) throw Error('检查清单缺少算例');
  const selected = examples.find(item => item.id === query.get('case')) ?? examples[0];
  return {asset, assetUrl, examples, selected};
}

// @entry Load a local cut-geometry inspection or a matching accepted CFD field.
export async function loadCutPreview(query, readVti) {
  const {asset, examples, selected} = await inspectionAssets(query,'cut-preview');
  const [geometry, surfaceBytes, rawEdges, fieldText] = await Promise.all([
    asset(selected.geometry).then(response => response.json()),
    asset(selected.surface).then(response => response.arrayBuffer()),
    asset(selected.grid).then(response => response.json()),
    selected.field && asset(selected.field).then(response =>
      new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).text()),
  ]);
  const diagnostics = geometry.diagnostics;
  const dim = diagnostics.grid_cells;
  // The native cut-geometry builder consumes f32 edges.
  const edges = rawEdges.map(axis => axis.map(Math.fround));
  if (edges.length !== 3 || dim.length !== 3 || edges.some((e, a) => e.length !== dim[a] + 1 ||
      e.some((x, i) => !Number.isFinite(x) || (i > 0 && x <= e[i-1])))) {
    throw Error('切割数据与三轴格线不匹配');
  }
  const n = dim.reduce((p, d) => p * d, 1);
  const geometryFraction = new Float32Array(n).fill(1);
  const mask = new Uint8Array(n);
  for (const [start, length] of geometry.geometry.solid_runs) {
    mask.fill(1, start, start + length);
    geometryFraction.fill(0, start, start + length);
  }
  for (const [i, value] of geometry.cut_geometry.fluid_volume_fractions) geometryFraction[i] = value;

  if (!selected.field) {
    const field = {dim, mask, geometryFraction, geometryOnly:true, meta:{
      cell_edges_m:edges, spacing_m:edges.map(e => e[1] - e[0]),
    }};
    return {...selected, examples, field, diagnostics, surfaceBytes};
  }

  const field = readVti(fieldText);
  const sameF32Rows = (reference, actual) => reference.length === actual?.length &&
    reference.every((row, i) => row.length === actual[i].length &&
      row.every((x, j) => Math.fround(x) === Math.fround(actual[i][j])));
  const cut = field.meta.run?.case.cut_geometry;
  if (field.meta.body_wall_method !== 'cut_cells' || !field.fraction ||
      !sameF32Rows(edges, field.meta.cell_edges_m) ||
      !sameF32Rows(geometry.cut_geometry.fluid_volume_fractions, cut?.fluid_volume_fractions) ||
      !sameF32Rows(geometry.cut_geometry.positive_face_open_fractions, cut?.positive_face_open_fractions)) {
    throw Error('几何与切割求解场不匹配');
  }
  field.geometryFraction = geometryFraction;
  return {...selected, examples, field, diagnostics, surfaceBytes};
}

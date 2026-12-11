import {CASES, STATUS} from './cases.js';

const volume = 'volume-preview.html';
const flow = 'flow.html';
const vof = 'vof.html';
const gridCases = ['local', 'coarse', 'fine'];

function presets(group, page, entries) {
  return entries.map(([id, example, title, description, configRevision]) => ({
    id, group, page, query: example ? {example} : {}, title, description, configRevision,
  }));
}

// @entry The case library reuses the existing 3D registry and solver URLs.
export function catalogue({local, cut, localPressure} = {}) {
  const inspections = [];
  if (localPressure) inspections.push({
    id:'ahmed-gaussian', group:'汽车外流', page:volume,
    query:{'local-preview':localPressure, case:'ahmed-gaussian'},
    title:'Ahmed 25° · 压力修正对照',
    description:'在同一切割网格上切换压力初值，复算目标入口 40 m/s 的爬升阶段。',
    status:STATUS.diagnostic,
  });
  if (local) inspections.push({
    id:'local-refinement', group:'网格验证', page:volume,
    query:{'local-preview':local, case:'local'}, variants:gridCases,
    title:'斜顶风道 · 自动局部加密', description:'对比粗网格、自动局部加密和全域细网格的速度与压力场。', status:'数值对照',
  });
  if (cut) inspections.push({
    id:'stl-cut', group:'网格验证', page:volume, query:{'cut-preview':cut, case:'wedge'},
    title:'斜顶风道 · STL 切割验证', description:'查看三角片的切割交点、格内流体占比和原生 CFD 快照。', status:'求解快照',
  });
  if (local || cut) inspections.push({
    id:'windsor-grid', group:'网格验证', page:volume,
    query:{[local ? 'local-preview' : 'cut-preview']:local || cut, case:'windsor'},
    title:'Windsor · 车身切割网格', description:'检查车身 STL、切割格线和实际流体占比。', status:'几何预检',
  });
  return [
    ...inspections,
    {id:'ahmed-cut-mac', group:'汽车外流', page:volume, title:'Ahmed 25° · 切割 MAC',
      description:'同工况切换快速与精细预设，独立调整尾迹网格与 CFL。',
      query:{'local-preview':'./samples/ahmed-local-mac-manifest.json',case:'ahmed-cut-mac'}},
    ...CASES.map(c => ({
      id:c.id, group:c.group, title:c.label, description:c.subtitle, page:volume, query:{case:c.id},
      status:c.status === 'failed' ? STATUS.failed : undefined,
    })),
    ...presets('一维流动', 'cfd-accuracy.html', [
      ['poiseuille-1d','poiseuille','一维平板 Poiseuille','在同一双平板工况下切换稳态和非稳态，逐格对照解析解。'],
    ]),
    ...presets('二维流动', 'planar-benchmark.html', [
      ['planar-channel',null,'二维 MAC · 平板 Poiseuille','与一维同工况，分别对照非稳态和稳态的二维全场与流量。'],
      ['planar-ramp','ramp','二维 MAC · 35° 折角扩张','播放折角分离流，对照贴体 FEM 的速度、表压和回流区。'],
      ['planar-square','square','二维 MAC · 方柱绕流','播放方柱尾迹，对照贴体 FEM 的速度、表压和回流区。','square-projection-002'],
    ]),
    ...presets('二维流动', 'planar-experiment.html', [
      ['armaly-step','armaly','Armaly · 层流后向台阶','播放二维 MAC 流场，查看激光测速剖面与回流再附着。'],
      ['driver-seegmiller','driver','Driver–Seegmiller · 湍流后向台阶','查看风洞壁压、壁面摩擦、速度剖面和 NASA CFD 对照。'],
      ['mit-square-piv','mit-square','MIT 水槽实验 · 方柱绕流','对照实测平均尾迹与 DNS，播放 24 个 PIV 相位。'],
    ]),
    ...presets('二维流动', 'planar.html', [
      ['planar-editor',null,'二维 MAC · 网格与工况','检查切割格和开放面，编辑二维几何与边界条件。'],
    ]),
    ...presets('单相与风道', flow, [
      ['square',null,'方柱绕流','基础 MAC 求解，支持编辑边界条件和导入工况。'],
      ['pressure-splitter','pressure-splitter','压差驱动分流风道','查看流量、截面压降及两条支路的流量分配。'],
      ['laminar-gap','laminar-gap','窄缝层流','查看窄缝速度及不同壁面黏性通量的结果。'],
      ['tapered-block','tapered-block','三维 STL 导入','查看有限展向实体、体素几何和流场切片。'],
    ]),
    ...presets('传热', flow, [
      ['warm-front','warm-front','风道温度前沿','观察入口温度变化如何随流体向下游输运。'],
      ['heated-block','heated-block','受热方柱','观察固体热源、导热和流体温度。'],
      ['stationary','stationary','静止流固传热','查看零入口流速下的共轭传热。'],
      ['natural','natural','自然对流','查看温差浮力驱动的速度与温度场。'],
      ['phase-store','phase-store','封装材料蓄热','查看固体导热、相变潜热和液相分数。'],
    ]),
    ...presets('多相与颗粒', vof, [
      ['vof-dam','dam','放水撞挡板','查看自由液面、挡板载荷和水相体积分数。'],
      ['vof-car','car','汽车涉水','查看来水冲击、车表接水和轮前水深。'],
      ['vof-degas','degas','冷却液气液分离','观察储液罐里的气泡上浮和含气率。'],
      ['vof-rest','rest','半箱静水','检查静止液面与静水压力。'],
      ['vof-transport','transport','周期液团输运','查看界面输运和相体积变化。'],
    ]),
    ...presets('多相与颗粒', 'particles.html', [
      ['particles',null,'颗粒轨迹','查看稀相颗粒随流排出和撞壁沉积。'],
    ]),
    ...presets('分析与验证', 'steady.html', [
      ['steady',null,'稳态求解','检查场量和工程量是否达到稳态停止条件。'],
      ['steady-pair','pair','稳态工况对照','比较两个工况各自达到稳态后的结果。'],
    ]),
    ...presets('分析与验证', 'compare.html', [
      ['compare',null,'瞬态工况对照','在相同物理时间比较两个工况的力、压力和流量。'],
      ['compare-splitter','splitter','分流风道对照','查看导流体偏移对两条支路的影响。'],
      ['compare-pressure','pressure-splitter','定压差风道对照','比较两种风道的总流量和支路份额。'],
      ['compare-heat','heat','传热工况对照','比较两个工况的流固传热。'],
      ['compare-phase','phase-store','相变蓄热对照','比较有无潜热时的温度和储能。'],
    ]),
    ...presets('分析与验证', 'acoustics.html', [
      ['acoustics',null,'载荷频谱与声噪','查看升阻力时序、FFT 和自由场辐射声估算。'],
    ]),
    ...presets('分析与验证', 'warm.html', [
      ['warm',null,'速度初场对照','比较初场估计和静止起步的收敛。'],
    ]),
    ...presets('分析与验证', 'cfd-accuracy.html', [
      ['dfg-benchmark','dfg','二维基准 · DFG 圆柱','对照高精度 CFD 的载荷、压差和回流长度。'],
      ['planar-duct-benchmark','planar-duct','二维基准 · 定流量风道','对照速度入口工况的充分发展剖面与压降。'],
      ['marin-benchmark','marin','三维基准 · 放水撞挡板','对照 MARIN 水箱实验的水位和冲击压力时序。'],
    ]),
    ...presets('分析与验证', 'benchmark.html', [
      ['benchmark',null,'压力求解性能测试','比较现有压力求解路径的耗时和验收指标。'],
    ]),
  ];
}

function route(entry, source, variant = source.searchParams.get('variant')) {
  if (!entry) return null;
  const extras = new URLSearchParams();
  const keys = entry.page === volume ? ['grid','walls','classic'] :
    entry.id === 'acoustics' ? ['volume'] : entry.page === 'steady.html' ? ['sample'] :
      entry.page === vof ? ['play'] : [];
  for (const key of keys) {
    const value = source.searchParams.get(key);
    if (value !== null) extras.set(key,value);
  }
  for (const key of ['result','replay']) {
    const value = source.searchParams.get(key);
    if (value && /^[0-9a-f-]{36}$/.test(value)) extras.set(key,value);
  }
  if (source.searchParams.get('edit') === '1') extras.set('edit','1');
  if (entry.page === 'planar.html' && ['channel','ramp','square'].includes(source.searchParams.get('example')))
    extras.set('example',source.searchParams.get('example'));
  if (entry.id === 'poiseuille-1d' && source.searchParams.get('mode') === 'steady') {
    extras.set('mode','steady');
  }
  if (entry.variants?.includes(variant) && variant !== entry.query.case) extras.set('variant',variant);
  return {entry, extras, hash:entry.id === 'acoustics' ? source.hash : ''};
}

export function routeAt(url, cases) {
  const requested = url.searchParams.get('case');
  if (requested === 'poiseuille-1d-steady') {
    const selected = new URL(url);
    selected.searchParams.set('mode','steady');
    return route(cases.find(c => c.id === 'poiseuille-1d'), selected);
  }
  const id = requested === 'cfd-benchmark' ? 'poiseuille-1d' : requested;
  const example = url.searchParams.get('example');
  return route(id ? cases.find(c => c.id === id) :
    example ? cases.find(c => c.page === flow && c.query.example === example) : null, url);
}

export function catalogueUrl(root, selection) {
  const target = new URL(root);
  if (selection) {
    target.searchParams.set('case', selection.entry.id);
    for (const [key,value] of selection.extras) target.searchParams.set(key,value);
    target.hash = selection.hash;
  }
  return target;
}

export function paneUrl(root, selection) {
  const {entry,extras,hash} = selection;
  const target = new URL(entry.page,root);
  for (const [key,value] of Object.entries(entry.query)) target.searchParams.set(key,value);
  for (const [key,value] of extras) target.searchParams.set(key === 'variant' ? 'case' : key,value);
  if (entry.variants) target.searchParams.set('workbench','refinement');
  if (entry.page === 'steady.html' && extras.has('sample')) {
    target.searchParams.set('example',extras.get('sample'));
    target.searchParams.delete('sample');
  }
  target.hash = hash;
  return target;
}

export function paneLink(root, target, cases) {
  if (target.origin !== root.origin) return undefined;
  if ([root.pathname,new URL('index.html',root).pathname].includes(target.pathname)) return routeAt(target,cases);
  const local = target.searchParams.get('local');
  if (local) return route(cases.find(entry=>entry.id===local),target);
  const pages = cases.filter(c => new URL(c.page,root).pathname === target.pathname);
  if (!pages.length) return undefined;
  if (pages[0].page === volume) {
    const id = target.searchParams.get('case');
    for (const key of ['local-preview','cut-preview']) {
      const manifest = target.searchParams.get(key);
      if (!manifest) continue;
      const selected = pages.find(c => c.query[key] && new URL(c.query[key],root).href === new URL(manifest,root).href &&
        (c.query.case === id || c.variants?.includes(id)));
      return selected ? route(selected,target,id) : undefined;
    }
    return route(pages.find(c => c.id === (id || (target.searchParams.has('grid') ? 'tapered' : 'ahmed'))),target);
  }
  const example = target.searchParams.get('example');
  if (pages[0].page === 'cfd-accuracy.html' && example === 'poiseuille-steady') {
    const selected = new URL(target);
    selected.searchParams.set('mode','steady');
    return route(pages.find(c => c.id === 'poiseuille-1d'), selected);
  }
  const entry = pages.find(c => (c.query.example ?? null) === example) ?? pages[0];
  if (entry.id === 'steady' && ['slow','heat','walls','pcm','wake'].includes(example)) {
    const selected = new URL(target);
    selected.searchParams.set('sample',example);
    return route(entry,selected);
  }
  return route(entry,target);
}

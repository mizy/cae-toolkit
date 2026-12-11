import {catalogue, paneUrl} from '/lightweight/workbench-cases.js';
import {caseCard, renderCaseLibrary} from '/lightweight/case-library.js';
import {buildSceneCases} from './result_catalog.mjs';

const referenceLabels = new Map([
  ['mit-square-piv', 'MIT 实测 · nekRS DNS · 24 相位'],
  ['armaly-step', '实验剖面 · 轻量 CFD'],
  ['driver-seegmiller', '风洞实测 · NASA CFL3D'],
  ['dfg-benchmark', 'DFG 基准数据'],
  ['planar-duct-benchmark', '风道解析参考'],
  ['marin-benchmark', 'MARIN 实测 · 轻量 CFD'],
]);
const presets = catalogue().map(entry => ({
  ...entry, status: referenceLabels.get(entry.id) ?? (entry.group === '分析与验证' ? '轻量 CFD 工具' : '轻量 CFD 工况'),
  href: '/?preset=' + encodeURIComponent(entry.id),
}));
const relatedScenes = new Map([
  ['cylinder', ['comsol-001', 'comsol-003', 'result-comsol-001', 'result-comsol-003']],
  ['windsor-sst', ['result-flow360-windsor-underbody', 'result-flow360-windsor-midsection']],
  ['ahmed', ['result-openfoam-ahmed35']],
  ['square', ['result-planar-square']],
  ['laminar-gap', ['result-block-flow360-trained']],
]);
const matchedScenes = new Map([
  ['planar-ramp', 'result-planar-ramp'], ['planar-square', 'result-planar-square'],
  ['planar-channel', 'result-planar-channel'], ['poiseuille-1d', 'result-poiseuille-1d'],
  ['mit-square-piv', 'result-mit-square-piv'],
]);

export function companionReference(sceneId) {
  return sceneId === matchedScenes.get('mit-square-piv') ? '/?preset=mit-square-piv' : undefined;
}

function availableCases(raw) {
  const scenes = buildSceneCases(raw);
  const cases = new Map();
  const modes = [...scenes.steady, ...scenes.transient];
  modes.sort((a, b) => Number(Boolean(a.descriptor.latent && a.descriptor.sceneId)) -
    Number(Boolean(b.descriptor.latent && b.descriptor.sceneId)));
  for (const scene of modes) {
    const {descriptor, id, name, runtime, type} = scene;
    const status = runtime === 'result' ? (descriptor.referenceOnly ? (descriptor.variants[0]?.name ?? '参考场') :
      descriptor.view?.comparison ? '当前 AI · 参考对照' : 'AI 归档') :
      '实时' + (type === 'steady' ? '稳态' : '非稳态');
    const previous = cases.get(id);
    if (previous) {
      previous.status += ' · ' + status;
      continue;
    }
    cases.set(id, {id, group: '可打开的案例', title: name, status,
      description: descriptor.initialLabel ?? descriptor.detail ?? '',
      href: '/?' + new URLSearchParams({scene: id, type}),
    });
  }
  return [...cases.values()];
}

async function loadAvailable() {
  const config = await fetch('/workbench.json').then(response => {
    if (!response.ok) throw Error('Unable to load workbench scenes');
    return response.json();
  });
  return availableCases(config.cases);
}

export async function libraryEntries() {
  const available = await loadAvailable();
  const matchedIds = new Set(matchedScenes.values());
  const byId = new Map(available.map(entry => [entry.id, entry]));
  return [...available.filter(entry => !matchedIds.has(entry.id)),
    ...presets.map(preset => {
      const match = byId.get(matchedScenes.get(preset.id));
      return match ? {...preset, href: match.href,
        status: referenceLabels.has(preset.id) ? `${match.status} · ${preset.status}` : match.status} : preset;
    })];
}

// @entry Render the single searchable case catalogue used by the home page.
export function mountCatalogue({groups, empty, search, status, category}) {
  let entries = [];
  const render = () => {
    const group = category?.value ?? '';
    renderCaseLibrary(groups, empty, group ? entries.filter(entry => entry.group === group) : entries, search.value);
  };
  search.addEventListener('input', render);
  if (category) category.addEventListener('change', render);
  libraryEntries().then(result => {
    entries = result;
    if (category) {
      const categories = [...new Set(entries.map(entry => entry.group))];
      category.replaceChildren(new Option('全部分类', ''), ...categories.map(group => new Option(group, group)));
      category.hidden = categories.length < 2;
    }
    status.hidden = true;
    render();
  }).catch(() => {
    status.textContent = '暂时无法加载案例。';
  });
}

// @entry Open the source case or benchmark from inside the shared catalogue.
export async function mountPreset(id, root) {
  const preset = presets.find(entry => entry.id === id);
  if (!preset) return false;
  document.title = preset.title + ' · AI CFD';
  const header = document.createElement('header');
  header.className = 'preset-bar';
  const summary = document.createElement('div');
  const title = document.createElement('h1');
  title.textContent = preset.title;
  const availability = document.createElement('p');
  availability.textContent = preset.status;
  summary.append(title, availability);
  const links = document.createElement('nav');
  links.setAttribute('aria-label', '对照入口');
  header.append(summary, links);
  const pane = document.createElement('iframe');
  pane.title = preset.title;
  const sourceRoot = new URL('/lightweight/', location.href);
  pane.src = paneUrl(sourceRoot, {entry: preset, extras: new URLSearchParams(), hash: ''}).href;
  pane.addEventListener('load', () => {
    const page = pane.contentDocument;
    for (const link of page?.querySelectorAll('a[href="./"]') ?? []) link.hidden = true;
    const heading = page?.querySelector('h1');
    if (heading?.textContent.trim() === preset.title) heading.hidden = true;
  });
  root.replaceChildren(header, pane);

  const matchedId = matchedScenes.get(id);
  const related = relatedScenes.get(id);
  if (matchedId || related?.length) {
    const available = await loadAvailable().catch(() => []);
    const match = available.find(entry => entry.id === matchedId);
    if (match) {
      const link = document.createElement('a');
      link.className = 'catalogue-link';
      link.href = match.href;
      link.textContent = id === 'mit-square-piv' ? 'AI 与 PIV 平均尾迹对照' : '查看工作台结果';
      links.append(link);
    } else if (related?.length) {
      const group = document.createElement('details');
      const label = document.createElement('summary');
      label.textContent = '其他工况';
      const grid = document.createElement('div');
      grid.className = 'case-grid';
      grid.append(...available.filter(entry => related.includes(entry.id)).map(caseCard));
      if (grid.childElementCount) {
        group.append(label, grid);
        links.append(group);
      }
    }
  }
  return true;
}

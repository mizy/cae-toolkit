import {catalogue} from '/lightweight/workbench-cases.js';
import {caseCard, renderCaseLibrary} from '/lightweight/case-library.js';
import {buildSceneCases} from './result_catalog.mjs';

const presets = catalogue().map(({id, group, title, description}) => ({
  id, group, title, description, status: '待接入 AI', href: '/?preset=' + encodeURIComponent(id),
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
]);

export function missingCaseReason(entry) {
  if (['planar-channel', 'poiseuille-1d', 'pressure-splitter', 'compare-pressure'].includes(entry.id)) {
    return '当前 AI 的工况输入缺少此案例所需的压差或通道驱动条件。';
  }
  if (entry.group === '传热' || ['compare-heat', 'compare-phase'].includes(entry.id)) {
    return '当前模型缺少温度、热边界和材料相变输出。';
  }
  if (entry.group === '多相与颗粒' || entry.id === 'marin-benchmark') {
    return '当前工作台发布的模型未绑定气液工况或颗粒轨迹。';
  }
  if (entry.group === '分析与验证') return '这是对照或验证工具，需要绑定具体工况和可比较的量。';
  return '尚未找到与此预设几何、计算域及边界条件一致的 AI 和参考场。';
}

function availableCases(raw) {
  const scenes = buildSceneCases(raw);
  const cases = new Map();
  for (const scene of [...scenes.steady, ...scenes.transient]) {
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
      return match ? {...preset, href: match.href, status: match.status} : preset;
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

// @entry Explain a shared preset that has no published AI field yet.
export async function mountPresetDetail(id, root) {
  const preset = presets.find(entry => entry.id === id);
  if (!preset) return false;
  document.title = preset.title + ' · AI CFD';
  const header = document.createElement('div');
  header.className = 'case-detail';
  const category = document.createElement('p');
  category.className = 'case-detail-category';
  category.textContent = preset.group;
  const title = document.createElement('h1');
  title.textContent = preset.title;
  const description = document.createElement('p');
  description.textContent = preset.description;
  const availability = document.createElement('p');
  availability.className = 'case-detail-note';
  availability.textContent = missingCaseReason(preset);
  const back = document.createElement('a');
  back.className = 'catalogue-link';
  back.href = '/';
  back.textContent = '返回案例库';
  header.append(category, title, description, availability, back);

  const available = await loadAvailable().catch(() => []);
  const ids = relatedScenes.get(preset.id) ?? [];
  const related = available.filter(entry => ids.includes(entry.id));
  const section = document.createElement('section');
  section.className = 'case-group';
  const heading = document.createElement('h2');
  heading.textContent = '相关案例 · 各自工况';
  const grid = document.createElement('div');
  grid.className = 'case-grid';
  grid.append(...related.map(caseCard));
  section.append(heading, grid);
  root.replaceChildren(header, ...(related.length ? [section] : []));
  return true;
}

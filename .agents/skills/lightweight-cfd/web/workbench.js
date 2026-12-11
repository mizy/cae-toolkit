import {catalogue, catalogueUrl, paneLink, paneUrl, routeAt} from './workbench-cases.js?v=3';
import {renderCaseLibrary} from './case-library.js';
import {mountEmbeddedPane} from './workbench-pane.js?v=7';
import {importWorkbenchFile,readLocalCases,readWorkbenchRecords} from './workbench-records.js';

const root = new URL('./', import.meta.url);
const uiRevision = new URL(import.meta.url).searchParams.get('v');
const element = id => document.getElementById(id);
const groups = element('case-groups');
const home = element('catalogue');
const workspace = element('workspace');
const status = element('pane-status');
const catalogueLink = element('catalogue-link');
const bar = document.querySelector('.workbench-bar');
const activeCase = element('active-case');
const themeButton = element('theme');
const immersiveButton = element('immersive');
const caseCategory = element('case-category');
const search = element('case-search');
const libraryButtons = [...home.querySelectorAll('[data-library]')];
const importOptions = element('import-options');
const themeKey = 'cfd.workbench.theme';
let theme = 'dark';
let immersive = false;
try { if (localStorage.getItem(themeKey) === 'light') theme = 'light'; } catch { /* Local storage is optional. */ }
let cases;
let builtins = [];
let records = [];
let library = 'builtin';
let frame;
let frameSelection;

function normalClick(event) {
  return !event.defaultPrevented && event.button === 0 &&
    !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;
}

function caseRecords(selection) {
  return selection ? records.filter(record => record.caseId === selection.entry.id) : [];
}
function preferred(selection) {
  if (!selection || selection.extras.has('result') || selection.extras.has('replay') || selection.extras.has('edit')) return selection;
  const all = caseRecords(selection);
  const revision = selection.entry.configRevision ?? '';
  const mode = selection.extras.get('mode') ?? (selection.entry.id === 'poiseuille-1d' ? 'startup' : '');
  const history = all.filter(record => (record.configRevision ?? '') === revision &&
    (!mode || !record.mode || record.mode === mode));
  // A failed rerun is recorded but an earlier successful field remains the default.
  const latest = history.find(record => !record.failed && ['field','report','planar-field','planar-benchmark','armaly','volume-frame'].includes(record.kind)) ?? history[0];
  if (!latest) return selection;
  const extras = new URLSearchParams(selection.extras);
  extras.set('result',latest.id);
  if (selection.entry.id === 'poiseuille-1d' && latest.mode) extras.set('mode',latest.mode);
  return {...selection,extras};
}
function caseTarget(selection) {
  const request = paneUrl(root,selection);
  const id = selection.extras.get('result');
  const record = records.find(item => item.id === id && item.caseId === selection.entry.id);
  const replay = records.find(item => item.id === selection.extras.get('replay') && item.caseId === selection.entry.id);
  if (record) {
    const result = new URL(record.page,root);
    result.searchParams.set('result',record.id);
    if (record.example) result.searchParams.set('example',record.example);
    if (selection.extras.has('mode')) result.searchParams.set('mode',selection.extras.get('mode'));
    return result;
  }
  if (replay) {
    const target = new URL(replay.configure ?? 'flow.html',root);
    target.searchParams.set('replay',replay.id);
    return target;
  }
  request.searchParams.delete('edit');
  if (id || selection.extras.has('replay')) {
    return new URL('workbench-result.html?missing=1',root);
  }
  return request;
}
function renderCatalogue() {
  const projects = library === 'project';
  const category = projects ? '' : caseCategory.value;
  const entries = cases.filter(entry => (entry.origin === 'project') === projects && (!category || entry.group === category)).map(entry => {
    const selection = preferred({entry, extras:new URLSearchParams(), hash:''});
    const history = caseRecords(selection);
    return {...entry,
      href:catalogueUrl(root,selection).href,
      status:entry.query.local && entry.configRevision && !history.some(record=>record.configRevision===entry.configRevision)
        ? '待计算' : history.length ? (history[0].failed ? '最新运行未完成 · '+history.length+' 条记录' :
        history.length+' 条结果记录') : entry.status,
    };
  });
  const empty = element('no-cases');
  empty.textContent = projects && !search.value.trim() ? '暂无用户项目。可导入工况 JSON、STL 或结果文件。' :
    projects ? '没有匹配的用户项目。' : '没有匹配的内置案例。';
  renderCaseLibrary(groups,empty,entries,search.value);
}
function selectLibrary(next) {
  if(library !== next)search.value = '';
  library = next;
  const projects = next === 'project';
  for(const button of libraryButtons) button.setAttribute('aria-pressed',String(button.dataset.library === next));
  caseCategory.hidden = projects;
  search.placeholder = projects ? '搜索用户项目' : '搜索内置案例';
  search.setAttribute('aria-label',search.placeholder);
  renderCatalogue();
}
function notify(message) {
  const node = element('library-notice');
  node.textContent = message;
  node.hidden = !message;
}
async function refreshLibrary() {
  try {
    const [local,history] = await Promise.all([readLocalCases(),readWorkbenchRecords()]);
    records = history.sort((a,b) => b.created-a.created);
    const stored=new Map(local.map(item=>[item.id,item]));
    const configured=builtins.map(entry=>{
      const item=stored.get(entry.id);
      return item?.configRevision ? {...entry,configRevision:item.configRevision,query:{...entry.query,local:item.id}} : entry;
    });
    const own=local.filter(item=>item.id.startsWith('local-')).sort((a,b)=>b.created-a.created).map(item=>({
      id:item.id,origin:'project',group:'用户项目',page:item.page,title:item.title,configRevision:item.configRevision,
      description:item.kind === 'case' || item.kind === 'stl' ? '本地工况 · 可编辑' : '本地结果 · 存档',
      query:item.blob ? {local:item.id} : {},
    }));
    cases=[...own,...configured];
  } catch {
    cases ??= builtins;
    notify('本地存储不可用。仍可打开内置案例。');
  }
  const category = caseCategory.value;
  const categories = new Set(builtins.map(entry => entry.group));
  caseCategory.replaceChildren(new Option('全部分类',''), ...Array.from(categories,name => new Option(name,name)));
  caseCategory.value = categories.has(category) ? category : '';
  renderCatalogue();
}
function historyTools(doc, selection) {
  const history = caseRecords(selection);
  if (!selection || !history.length) return;
  const existing = doc.getElementById('workbench-run-list');
  const container = existing ?? doc.createElement('div');
  container.id = 'workbench-run-list';
  container.className = 'pane-history-list';
  const activeId = selection.extras.get('result');
  const link = (title,changes = {}) => {
    const extras = new URLSearchParams(selection.extras);
    for (const key of ['result','replay','edit']) extras.delete(key);
    for (const [key,value] of Object.entries(changes)) extras.set(key,value);
    const anchor = doc.createElement('a');
    anchor.href = catalogueUrl(root,{...selection,extras}).href;
    anchor.textContent = title;
    return anchor;
  };
  const rows = [];
  if (!selection.entry.id.startsWith('local-') || selection.entry.query.local)
    rows.push(link('打开工况 / 重新计算',{edit:'1'}));
  for (const record of history) {
    const row = doc.createElement('div');
    const changes = {result:record.id};
    if (selection.entry.id === 'poiseuille-1d' && record.mode) changes.mode=record.mode;
    const anchor = link(record.title,changes);
    if (record.id === activeId) anchor.setAttribute('aria-current','true');
    const info = doc.createElement('small');
    info.textContent = [record.source, record.failed ? '最后接受场' : '', record.step != null ? '第 '+record.step+' 步' : '',new Date(record.created).toLocaleString()].filter(Boolean).join(' · ');
    row.append(anchor,info);
    if ((record.configRevision ?? '') !== (selection.entry.configRevision ?? '') && record.source === '本地计算') info.textContent+=' · 旧工况';
    if (record.replay || record.configure) row.append(link(record.replay ? '按记录重算' : '打开记录中的工况',{replay:record.id}));
    rows.push(row);
  }
  container.replaceChildren(...rows);
  if (!existing)doc.dispatchEvent(new CustomEvent('cfd:attach-history',{detail:container}));
}

function navigate(selection, focusCatalogue = false) {
  const target = catalogueUrl(root,selection);
  if (target.href !== location.href) history.pushState(null,'',target);
  present(selection,focusCatalogue);
}

function syncShell() {
  const selection = workspace.hidden ? null : frameSelection;
  document.body.toggleAttribute('data-workbench-active', Boolean(selection));
  document.body.toggleAttribute('data-workbench-immersive', Boolean(selection) && immersive);
  activeCase.hidden = immersive || !selection;
  if (selection) {
    activeCase.textContent = selection.entry.title;
    activeCase.title = selection.entry.title;
  }
  immersiveButton.hidden = !selection;
  immersiveButton.textContent = immersive ? '退出沉浸' : '沉浸';
  immersiveButton.setAttribute('aria-pressed',String(immersive));
  const rootDoc = frame?.contentDocument;
  if (!rootDoc?.documentElement?.dataset.cfdPane) return;
  rootDoc.documentElement.toggleAttribute('data-workbench-immersive', immersive);
  const outer = bar.getBoundingClientRect();
  rootDoc.documentElement.style.setProperty('--wb-shell-width', Math.round(outer.right) + 'px');
}

function setTheme(next) {
  theme = next;
  document.documentElement.dataset.workbenchTheme = theme;
  themeButton.textContent = theme === 'dark' ? '浅色' : '深色';
  themeButton.setAttribute('aria-label','切换' + themeButton.textContent + '主题');
  const inner = frame?.contentDocument?.documentElement;
  if (inner) inner.dataset.workbenchTheme = theme;
}
function toggleTheme() {
  setTheme(theme === 'dark' ? 'light' : 'dark');
  try { localStorage.setItem(themeKey,theme); } catch { /* Theme remains applied to this tab. */ }
}
function setImmersive(next) {
  immersive = next && !workspace.hidden;
  if (immersive) {
    const doc = frame?.contentDocument;
    if (doc) doc.dispatchEvent(new CustomEvent('cfd:immersive'));
  }
  syncShell();
}
function onEscape(event) {
  if (event.key !== 'Escape') return;
  setTimeout(() => {
    if (!event.defaultPrevented && immersive) setImmersive(false);
  },0);
}

function updateCatalogueLink() {
  const catalogueOpen = !home.hidden;
  const resume = catalogueOpen ? frameSelection : null;
  catalogueLink.href = catalogueUrl(root,resume).href;
  catalogueLink.textContent = resume ? '返回工作台' : '项目库';
  catalogueLink.hidden = catalogueOpen && !resume;
  catalogueLink.title = resume?.entry.title ?? '';
  catalogueLink.setAttribute('aria-expanded',String(catalogueOpen));
  if (catalogueOpen && !resume) catalogueLink.setAttribute('aria-current','page');
  else catalogueLink.removeAttribute('aria-current');
  syncShell();
}

function bindPane(pane, selection) {
  let doc;
  try { doc = pane.contentDocument; } catch { /* Ignore a pane after external navigation. */ }
  if (!doc || doc.URL === 'about:blank' || frame !== pane) return;
  const {entry} = selection;
  const page = new URL(doc.URL).pathname.split('/').at(-1);
  doc.documentElement.dataset.cfdPane = entry.variants ? 'refinement' :
    page === 'vof.html' ? 'vof' : page === 'flow.html' ? 'flow' : 'default';
  doc.documentElement.dataset.workbenchTheme = theme;
  doc.addEventListener('keydown',onEscape);
  doc.addEventListener('cfd:appearance',event => {
    if(event.detail === 'theme')toggleTheme();
    if(event.detail === 'immersive')setImmersive(true);
  });
  doc.addEventListener('cfd:tools-ready',()=>historyTools(doc,frameSelection));
  doc.addEventListener('cfd:record-saved',async () => {
    await refreshLibrary();
    if (frame === pane) {
      const current = cases.find(item=>item.id===frameSelection.entry.id);
      if (current) frameSelection={...frameSelection,entry:current};
      historyTools(doc,frameSelection);
    }
  });

  doc.addEventListener('click',event => {
    const link = event.target.closest('a[href]');
    if (!normalClick(event) || !link || link.hasAttribute('download') || link.target === '_blank') return;
    const target = new URL(link.href);
    if (!['http:','https:'].includes(target.protocol)) return;
    const next = paneLink(root,target,cases);
    if (next !== undefined) {
      event.preventDefault();
      navigate(next,true);
    } else if (target.origin !== root.origin) {
      link.target = '_blank';
      link.rel = 'noopener';
    }
  });
  if (entry.variants) doc.addEventListener('change',event => {
    if (event.target.id !== 'example' || !entry.variants.includes(event.target.value)) return;
    event.stopImmediatePropagation();
    const target = catalogueUrl(root,selection);
    target.searchParams.set('variant',event.target.value);
    // Let the select finish dispatching its input before replacing the pane.
    setTimeout(() => {
      if (frame === pane) navigate(routeAt(target,cases));
    },0);
  },true);

  const loaded = paneLink(root,new URL(doc.URL),cases);
  if (!selection.extras.has('result') && !selection.extras.has('replay') && loaded?.entry.id === entry.id) {
    frameSelection = loaded;
    if (!workspace.hidden) history.replaceState(null,'',catalogueUrl(root,loaded));
    updateCatalogueLink();
  }

  function reveal() {
    if (pane !== frame) return;
    status.hidden = true;
    pane.removeAttribute('aria-busy');
  }
  mountEmbeddedPane(doc,page);
  historyTools(doc,frameSelection);
  syncShell();
  Promise.all(['workbench-theme.css','workbench-embed.css?v=7'].map(name => new Promise(resolve => {
    const css = doc.createElement('link');
    css.rel = 'stylesheet';
    css.href = new URL(name,root).href;
    css.onload = css.onerror = resolve;
    doc.head.append(css);
  }))).then(() => {
    syncShell();
    if (frame === pane) doc.defaultView.dispatchEvent(new Event('resize'));
    reveal();
  });
}

function present(selection, focusCatalogue = false) {
  if (importOptions.open) importOptions.close();
  home.hidden = !!selection;
  workspace.hidden = !selection;
  updateCatalogueLink();
  if (!selection) {
    if (immersive) setImmersive(false);
    document.title = '轻量 CFD 工作台';
    if (focusCatalogue) element('catalogue-heading').focus({preventScroll:true});
    return;
  }
  selectLibrary(selection.entry.origin === 'project' ? 'project' : 'builtin');
  document.title = selection.entry.title + ' · 轻量 CFD';
  const target = caseTarget(selection).href;
  if (frameSelection && caseTarget(frameSelection).href === target) return;
  if (selection.entry.id === 'poiseuille-1d' && frameSelection?.entry.id === selection.entry.id &&
      !['result','edit'].some(key => selection.extras.has(key) || frameSelection.extras.has(key)) &&
      frame?.contentDocument?.documentElement.dataset.cfdPane) {
    frameSelection = selection;
    frame.dataset.caseMode = selection.extras.get('mode') ?? '';
    frame.contentDocument.dispatchEvent(new CustomEvent('cfd:poiseuille-mode', {
      detail: selection.extras.get('mode'),
    }));
    updateCatalogueLink();
    return;
  }
  // Browsing the catalogue keeps the active simulation mounted. Replace it
  // only when the user selects another workspace route.
  frame?.remove();
  frameSelection = selection;
  syncShell();
  status.textContent = '正在载入 ' + selection.entry.title;
  status.hidden = false;
  const pane = document.createElement('iframe');
  pane.title = selection.entry.title;
  pane.setAttribute('allowfullscreen','');
  pane.setAttribute('data-cfd-workbench-frame','');
  pane.dataset.caseId = selection.entry.id;
  pane.dataset.configRevision = selection.entry.configRevision ?? '';
  pane.dataset.caseMode = selection.extras.get('mode') ?? '';
  pane.setAttribute('aria-busy','true');
  pane.onload = () => bindPane(pane,selection);
  const paneSource = new URL(target);
  if (uiRevision) paneSource.searchParams.set('workbench-ui',uiRevision);
  pane.src = paneSource.href;
  frame = pane;
  workspace.append(pane);
}

// @entry Load the case catalogue and render the current shareable workspace route.
async function start() {
  setTheme(theme);
  themeButton.onclick = toggleTheme;
  immersiveButton.onclick = () => setImmersive(!immersive);
  window.addEventListener('keydown',onEscape);
  new ResizeObserver(syncShell).observe(bar);
  let configured = {};
  try {
    const response = await fetch(new URL('workbench-inspections.json',root));
    if (response.ok) configured = await response.json() || {};
  } catch { /* The bundled catalogue also works by itself. */ }
  const inspections = {};
  for (const kind of ['local','cut','localPressure']) {
    if (typeof configured[kind] !== 'string' || !configured[kind]) continue;
    const url = new URL(configured[kind],root);
    if (url.origin === root.origin) inspections[kind] = url.href;
  }
  builtins = catalogue(inspections);
  await refreshLibrary();
  const url = new URL(location.href);
  const current = preferred(routeAt(url,cases));
  if (current) history.replaceState(null,'',catalogueUrl(root,current));
  if (!current && url.searchParams.get('case')?.startsWith('local-'))
    notify('找不到这个用户项目。请在原浏览器打开，或重新导入文件。');
  present(current);
  const localFile = element('local-file');
  const importButton = element('import-local');
  const importTarget = element('import-target');
  let importCaseId;
  importButton.onclick = () => {
    importCaseId = undefined;
    if (frameSelection?.entry.origin !== 'project') {
      localFile.click();
      return;
    }
    importTarget.value = '';
    importTarget.options[1].textContent = frameSelection.entry.title;
    importOptions.showModal();
  };
  element('choose-local-file').onclick = () => {
    importCaseId = importTarget.value === 'active' ? frameSelection?.entry.id : undefined;
    importOptions.close();
    localFile.click();
  };
  localFile.onchange = async () => {
    const file = localFile.files[0];
    if (!file) return;
    const destination = importCaseId;
    importCaseId = undefined;
    importButton.disabled = true;
    notify('正在检查并保存 ' + file.name);
    try {
      const saved = await importWorkbenchFile(file,destination);
      await refreshLibrary();
      const target = new URL(root);
      target.searchParams.set('case',saved.caseId);
      if (saved.result) target.searchParams.set('result',saved.result);
      notify('');
      navigate(routeAt(target,cases));
    } catch (error) {
      notify('导入失败 · '+(error?.message ?? error));
    } finally {
      localFile.value = '';
      importButton.disabled = false;
    }
  };
  search.oninput = renderCatalogue;
  for (const button of libraryButtons) button.onclick = () => selectLibrary(button.dataset.library);
  caseCategory.onchange = renderCatalogue;
  groups.onclick = event => {
    const card = event.target.closest('a.case-card');
    if (!card || !normalClick(event)) return;
    event.preventDefault();
    navigate(routeAt(new URL(card.href),cases));
  };
  window.addEventListener('popstate', () => present(routeAt(new URL(location.href),cases),true));
  catalogueLink.onclick = event => {
    if (!normalClick(event)) return;
    event.preventDefault();
    navigate(home.hidden ? null : frameSelection,true);
  };
  document.querySelector('.brand').onclick = event => {
    if (!normalClick(event)) return;
    event.preventDefault();
    navigate(null,true);
  };
}

void start();

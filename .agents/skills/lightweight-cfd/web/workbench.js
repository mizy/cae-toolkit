import {catalogue, catalogueUrl, paneLink, paneUrl, routeAt} from './workbench-cases.js';

const root = new URL('./', import.meta.url);
const element = id => document.getElementById(id);
const groups = element('case-groups');
const home = element('catalogue');
const workspace = element('workspace');
const status = element('pane-status');
const catalogueLink = element('catalogue-link');
let cases;
let frame;

function normalClick(event) {
  return !event.defaultPrevented && event.button === 0 &&
    !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey;
}

function text(tag, className, value) {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = value;
  return node;
}

function caseCard(entry) {
  const href = catalogueUrl(root, {entry, extras:new URLSearchParams(), hash:''});
  const card = document.createElement('a');
  card.className = 'case-card';
  card.href = href.href;
  card.append(text('span','case-name',entry.title),text('span','case-description',entry.description));
  if (entry.status) {
    const state = text('span','case-state',entry.status);
    if (entry.status === '未通过') state.dataset.failed = '';
    card.append(state);
  }
  card.onclick = event => {
    if (!normalClick(event)) return;
    event.preventDefault();
    navigate(routeAt(href,cases));
  };
  return card;
}

function renderCatalogue() {
  const query = element('case-search').value.trim().toLowerCase();
  const matches = cases.filter(c => [c.title,c.description,c.group,c.status].filter(Boolean).join(' ').toLowerCase().includes(query));
  const sections = new Map();
  for (const entry of matches) {
    if (!sections.has(entry.group)) {
      const section = document.createElement('section');
      section.className = 'case-group';
      const grid = document.createElement('div');
      grid.className = 'case-grid';
      section.append(text('h2','',entry.group),grid);
      sections.set(entry.group,{section,grid});
    }
    sections.get(entry.group).grid.append(caseCard(entry));
  }
  groups.replaceChildren(...Array.from(sections.values(),group => group.section));
  groups.removeAttribute('aria-busy');
  element('no-cases').hidden = matches.length !== 0;
}

function navigate(selection, focusCatalogue = false) {
  const target = catalogueUrl(root,selection);
  if (target.href !== location.href) history.pushState(null,'',target);
  present(selection,focusCatalogue);
}

function bindPane(pane, selection) {
  let doc;
  try { doc = pane.contentDocument; } catch { /* Ignore a pane after external navigation. */ }
  if (!doc || doc.URL === 'about:blank' || frame !== pane) return;
  const {entry} = selection;
  doc.documentElement.dataset.cfdPane = entry.variants ? 'refinement' :
    entry.page === 'vof.html' ? 'vof' : entry.page === 'flow.html' ? 'flow' : 'default';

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
  if (loaded?.entry.id === entry.id) {
    history.replaceState(null,'',catalogueUrl(root,loaded));
  }

  const css = doc.createElement('link');
  css.rel = 'stylesheet';
  css.href = new URL('workbench-embed.css',root).href;
  function reveal() {
    if (pane !== frame) return;
    status.hidden = true;
    pane.removeAttribute('aria-busy');
  }
  css.onload = css.onerror = reveal;
  doc.head.append(css);
}

function present(selection, focusCatalogue = false) {
  frame?.remove();
  frame = undefined;
  home.hidden = !!selection;
  workspace.hidden = !selection;
  if (selection) catalogueLink.removeAttribute('aria-current');
  else catalogueLink.setAttribute('aria-current','page');
  if (!selection) {
    document.title = '轻量 CFD 工作台';
    if (focusCatalogue) element('catalogue-heading').focus({preventScroll:true});
    return;
  }
  document.title = selection.entry.title + ' · 轻量 CFD';
  status.textContent = '正在载入 ' + selection.entry.title;
  status.hidden = false;
  const pane = document.createElement('iframe');
  pane.title = selection.entry.title;
  pane.setAttribute('allowfullscreen','');
  pane.setAttribute('aria-busy','true');
  pane.onload = () => bindPane(pane,selection);
  pane.src = paneUrl(root,selection).href;
  frame = pane;
  workspace.append(pane);
}

// @entry Load the case catalogue and render the current shareable workspace route.
async function start() {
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
  cases = catalogue(inspections);
  const current = routeAt(new URL(location.href),cases);
  if (current) history.replaceState(null,'',catalogueUrl(root,current));
  renderCatalogue();
  present(current);
  element('case-search').oninput = renderCatalogue;
  window.addEventListener('popstate', () => present(routeAt(new URL(location.href),cases),true));
  for (const link of [catalogueLink,document.querySelector('.brand')]) {
    link.onclick = event => {
      if (!normalClick(event)) return;
      event.preventDefault();
      navigate(null,true);
    };
  }
}

void start();

import {createPaneControls} from './workbench-tools.js';

// The view owner keeps its original controls and solvers. Each entry here only
// declares where those same nodes appear in the shared workbench.
const views = {
  'planar-benchmark.html': {
    ready:'#benchmark', main:'#case-panel', status:'#status',
    toolbar:['.mode-tabs','#run','label:has(> #quantity)'], primary:['#run'], transport:['#timeline','#time'],
    visual:'.fields', compare:'.field-panes',
    tools:[
      ['setup','工况',['.scenario']], ['results','精度与守恒',['.details','#export']],
    ],
  },
  'planar-experiment.html': {
    ready:'#experiment', main:'#result-panel', status:'#status',
    toolbar:['#tabs','#quantity-label','#station-label','#run','#play'], primary:['#run'], transport:['#timeline','#time'],
    visual:'#result-panel',
    tools:[
      ['setup','工况与数据来源',['.experiment-scenario','#download']],
      ['results','对照指标',['.experiment-comparison','#metrics']],
    ],
  },
  'cfd-accuracy.html': {
    ready:'#suite', status:'#status',
    toolbar:['#poiseuille-modes','#reference-choice','#startup-controls'], primary:['#rerun'], transport:['#timeline','#startup-time'],
    visual:'#result',
    tools:[
      ['setup','工况',['#scenario','#condition']],
      ['results','结果与报告',['.table-scroll','#source','#method','#run-details','.page-header .actions']],
    ],
  },
  'flow.html': {
    toolbar:['#play'], primary:['#play'], status:'#status', visual:'#flow-fields',
    tools:[
      ['setup','工况',['#case-editor','#stl-settings','#live-speed-label','label:has(> #span)','label:has(> #mode)','#case-error']],
      ['slice','切面',['#slice-control']],
      ['probe','探针',['#measure-sections','#section-results']],
      ['results','结果记录',['.metrics','.balance','.chart','#single','#reset','#save-case','#save-results','#save-field','#archive-warning']],
    ],
  },
  'vof.html': {
    toolbar:['label:has(> #quantity)','#play'], primary:['#play'], status:'#status',
    tools:[
      ['setup','工况',['label:has(> #momentum-scheme)','#baffle','#degas-note','#car-note']],
      ['cut','切面',['#layer-row']],
      ['layers','图层',['.trace-toggle']],
      ['results','结果记录',['aside dl','#single','#reset','#save','#save-field','.history']],
    ],
    prepare(doc) { doc.querySelector('.work').classList.add('pane-vof'); },
  },
  'planar.html': {
    toolbar:['label:has(> #field)','#run'], primary:['#run'], status:'#status', visual:'.viewport',
    tools:[['setup','工况',['.config','label:has(> #steps)']],['layers','网格',['label:has(> #grid)']],
      ['results','结果',['.metrics']]],
  },
  'steady.html': {
    toolbar:['#solve','#cancel'], primary:['#solve'], status:'#status', visual:'#output',
    tools:[['setup','工况与收敛条件',['#form']],['export','结果记录',['#output .case-actions']]],
  },
  'compare.html': {
    toolbar:['#compare','#cancel'], primary:['#compare'], status:'#status', visual:'#section-results',
    tools:[['setup','工况 A/B',['#comparison']], ['results','结果记录',['#download']]],
  },
  'particles.html': {
    toolbar:['#compute'], primary:['#compute'], status:'#status', visual:'#output', transport:['.slice-control'],
    tools:[['setup','颗粒与初始条件',['#setup']],['results','结果记录',['#save','#output .metrics']]],
  },
  'warm.html': {
    toolbar:['#run','#cancel'], primary:['#run'], status:'#status', visual:'#preview',
    tools:[['setup','工况与初场',['#form']],['results','结果记录',['#output .case-actions']]],
  },
  'acoustics.html': {
    toolbar:['#load-analyze'], primary:['#load-analyze'], status:'#load-status',
    tools:[['loading','载荷与频谱',['#load-form']],['receiver','接收点',['#form']],
      ['export','结果记录',['#load-save','#load-csv','#save']]],
  },
  'benchmark.html': {
    toolbar:['#run','#volume-bench'], primary:['#run'], status:'#status', visual:'#results',
    tools:[['setup','基准说明',['main > p:first-of-type']]],
  },
  'workbench-result.html': {
    status:'#result-status', toolbar:['#replay'],
    tools:[['results','结果记录',['#result-details']]],
  },
};

function move(target, nodes) {
  const field = 'button,input,select,textarea,fieldset,output';
  for (const node of nodes) {
    // Moving part of a form must leave submit, validation and FormData on the same owner.
    const controls = [...node.querySelectorAll(field)];
    if (node.matches(field)) controls.unshift(node);
    for (const control of controls) {
      const form = control.form;
      if (form?.id && !node.contains(form)) control.setAttribute('form',form.id);
    }
    target.append(node);
    if (node.tagName === 'DETAILS') node.open = true;
  }
}

function elements(doc, selectors = []) {
  return selectors.map(selector => doc.querySelector(selector)).filter(Boolean);
}
function createToolbar(doc) {
  const toolbar = doc.createElement('div');
  toolbar.setAttribute('aria-label','工作台命令');
  return toolbar;
}
function setStatus(doc, selector) {
  const status = doc.querySelector(selector);
  if (!status) return;
  status.classList.add('pane-status-chip','wb-glass');
  doc.body.append(status);
}
function addColumns(doc, view, toolbar) {
  if (!view.compare) return;
  const target = doc.querySelector(view.compare);
  const area = target?.parentElement;
  if (!area) return;
  const button = doc.createElement('button');
  button.type = 'button';
  button.textContent = '对照';
  button.setAttribute('aria-pressed','false');
  area.setAttribute('data-comparison-off','');
  button.onclick = () => {
    const open = area.toggleAttribute('data-comparison-off');
    button.setAttribute('aria-pressed',String(!open));
    doc.dispatchEvent(new Event('cfd:comparison-changed'));
  };
  toolbar.append(button);
  const sync = () => { button.hidden = target.children.length < 2 || target.hidden; };
  new doc.defaultView.MutationObserver(sync).observe(target,{childList:true,attributeFilter:['hidden']});
  sync();
}

function exposeHistory(doc, controls) {
  doc.addEventListener('cfd:attach-history',event => controls.add('run-history','历史结果',[event.detail]));
  doc.dispatchEvent(new CustomEvent('cfd:tools-ready'));
}

// @entry Adapt an embedded case through a single set of pane controls and tools.
export function mountEmbeddedPane(doc, page) {
  const view = views[page];
  if (!view || doc.body.dataset.workbenchMounted) return;
  doc.body.dataset.workbenchMounted = 'true';
  doc.body.classList.add('pane-unframed');
  view.prepare?.(doc);
  const host = doc.body;
  const toolbar = createToolbar(doc);
  host.append(toolbar);
  move(toolbar,elements(doc,view.toolbar));
  for (const primary of elements(doc,view.primary)) primary.classList.add('pane-primary');
  const controls = createPaneControls(host,page,toolbar);
  const ready = doc.querySelector(view.ready ?? '[data-pane-always-ready]');
  if (ready) {
    const update = () => { toolbar.hidden = ready.hidden; };
    new doc.defaultView.MutationObserver(update).observe(ready,{attributeFilter:['hidden']});
    update();
  }
  const playbackNodes = elements(doc,view.transport);
  if (playbackNodes.length) {
    const strip = doc.createElement('div');
    strip.className = 'pane-transport wb-glass';
    move(strip,playbackNodes);
    host.append(strip);
  }
  for (const [id,label,selectors] of view.tools) {
    const nodes = elements(doc,selectors);
    // Keep original form association when a submit button has already moved to the toolbar.
    const content = doc.createElement('div');
    content.className = 'pane-tool-content';
    move(content,nodes);
    if (nodes.length) controls.add(id,label,[content]);
  }
  for (const dialog of doc.querySelectorAll('dialog[id]')) controls.movableDialog(dialog,dialog.id);
  if (view.status) setStatus(doc,view.status);
  if (view.visual)doc.querySelector(view.visual)?.classList.add('pane-result-area');
  addColumns(doc,view,toolbar);
  doc.addEventListener('cfd:immersive',() => controls.closeAll());
  exposeHistory(doc,controls);
  doc.addEventListener('cfd:open-tool',event=>controls.toggle(event.detail));
  if (doc.body.dataset.openWorkbenchTool) controls.toggle(doc.body.dataset.openWorkbenchTool);
  // Existing chart renderers already respond to the resize used by their standalone views.
  doc.defaultView.requestAnimationFrame(() => doc.defaultView.dispatchEvent(new Event('resize')));
  return controls;
}

// @entry Reparent the model viewer's existing docks into the same floating tool windows.
export function mountVolumePane(stage, workspace, dockButtons, panels) {
  const doc = stage.ownerDocument;
  const get = id => doc.getElementById(id);
  const toolbar = stage.querySelector('.vhead');
  const host = workspace;
  const empty = toolbar.querySelector('.intro');
  empty?.classList.add('pane-hidden-chrome');
  const field = get('quick-quantity');
  const live = get('live');
  const refinement = get('case-actions-slot').querySelector('label:has(#example)');
  const cut = get('view-inspector');
  cut.textContent = '切面';
  const mode = get('mode').closest('label');
  const options = get('view-options');
  const fullscreen = get('view-fullscreen');
  move(toolbar,[mode,field,refinement,cut,options,live].filter(Boolean));
  for (const block of toolbar.querySelectorAll('.view-title,.field-tools,.view-actions,#case-actions-slot')) {
    block.classList.add('pane-hidden-chrome');
  }
  const controls = createPaneControls(host,'volume',toolbar);
  const tools = [
    ['case','工况',[get('case-details')]], ['bc','边界条件',[get('bc-fields')]],
    ['solve','求解方式',[get('solve-fields'),get('help')]], ['cut','切面',[get('slice-panel')]],
    ['layers','图层',[get('layers-panel')]], ['results','结果记录',[get('results-dock')]],
  ];
  for (const [id,label,nodes] of tools) {
    const trigger = dockButtons.find(button=>button.dataset.dock === (id === 'cut' ? 'post' : id));
    controls.add(id,label,nodes,trigger);
  }
  // Use the same status node the numerical controller updates.
  const state = get('status');
  const badge = empty?.querySelector('.case-badge');
  const status = doc.createElement('div');
  status.className = 'pane-status-chip wb-glass';
  status.append(state);
  if (badge) status.append(badge);
  else if (empty) {
    const pendingBadge = new doc.defaultView.MutationObserver(() => {
      const next = empty.querySelector('.case-badge');
      if (next) {status.append(next);pendingBadge.disconnect();}
    });
    pendingBadge.observe(empty,{childList:true,subtree:true});
  }
  host.append(status);
  const transport = doc.createElement('div');
  transport.className = 'pane-transport wb-glass';
  transport.id = 'pane-statistics';
  host.append(transport);
  live.classList.add('pane-primary');
  fullscreen.hidden = true;
  for (const panel of panels) panel.hidden = true;
  doc.addEventListener('cfd:immersive',() => controls.closeAll());
  exposeHistory(doc,controls);
  return controls;
}

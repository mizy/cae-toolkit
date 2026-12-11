import {createPaneControls} from './workbench-tools.js?v=9';

const planarView = {
  ready:'[data-planar-ready]', status:'#status', visual:'[data-planar-result]',
  modes:['#planar-modes'], toolbar:['#run'], resultControls:['#quantity-label','[data-planar-option]'],
  primary:['#run'], transport:['#play','#timeline','#time'], compare:'[data-planar-comparison], #fields.experiment-fields',
  tools:[
    ['setup','工况',['[data-planar-setup]']],
    ['layers','网格',['[data-planar-layer]']],
    ['results','结果',['[data-planar-summary]','[data-planar-metrics]','[data-planar-export]']],
  ],
};

// The view owner keeps its original controls and solvers. Each entry here only
// declares where those same nodes appear in the shared workbench.
const views = {
  'cfd-accuracy.html': {
    ready:'#suite', status:'#status',
    modes:['#poiseuille-modes'], toolbar:['#startup-controls'], resultControls:['#reference-choice'],
    primary:['#rerun'], transport:['#play','#timeline','#startup-time'],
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
function toolbarGroups(toolbar) {
  const doc = toolbar.ownerDocument;
  const modes = doc.createElement('div');
  const actions = doc.createElement('div');
  modes.className = 'pane-modes';
  actions.className = 'pane-actions';
  toolbar.setAttribute('role','group');
  toolbar.setAttribute('aria-label','工作台工具栏');
  toolbar.append(modes,actions);
  return {modes,actions};
}
function toolShortcut(actions, label) {
  const button = actions.ownerDocument.createElement('button');
  button.type = 'button';
  button.className = 'pane-tool-shortcut';
  button.textContent = label;
  actions.prepend(button);
  return button;
}
function setStatus(doc, selector) {
  const status = doc.querySelector(selector);
  if (!status) return;
  status.classList.add('pane-status-chip','wb-glass');
  doc.body.append(status);
}
function resultControls(doc, view, actions) {
  const target = view.compare && doc.querySelector(view.compare);
  const area = view.visual && doc.querySelector(view.visual);
  if (!area) return;
  const nodes = elements(doc,view.resultControls);
  if (!target && !nodes.length) return;
  const bar = doc.createElement('div');
  bar.className = 'pane-result-controls';
  actions.before(bar);
  move(bar,nodes);
  if (!target) return;
  const views = doc.createElement('div');
  views.className = 'pane-compare-switch';
  views.setAttribute('role','group');
  views.setAttribute('aria-label','结果视图');
  for (const [label,compare] of [['对比',true],['单场',false]]) {
    const button = doc.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-pressed',String(compare));
    button.onclick = () => {
      area.toggleAttribute('data-comparison-off',!compare);
      for(const item of views.children) item.setAttribute('aria-pressed',String(item === button));
      doc.dispatchEvent(new Event('cfd:comparison-changed'));
    };
    views.append(button);
  }
  bar.append(views);
  const sync = () => {
    const paired = target.querySelector('.section-comparison, .comparison-stack > :nth-child(2)') || target.children.length > 1;
    views.hidden = !paired || target.hidden;
  };
  new doc.defaultView.MutationObserver(sync).observe(target,{childList:true,attributeFilter:['hidden']});
  sync();
}

function exposeHistory(doc, controls) {
  doc.addEventListener('cfd:attach-history',event => controls.add('run-history','历史结果',[event.detail]));
  doc.dispatchEvent(new CustomEvent('cfd:tools-ready'));
}

// @entry Adapt an embedded case through a single set of pane controls and tools.
export function mountEmbeddedPane(doc, page) {
  const view = doc.body.hasAttribute('data-planar-view') ? planarView : views[page];
  if (!view || doc.body.dataset.workbenchMounted) return;
  doc.body.dataset.workbenchMounted = 'true';
  doc.body.classList.add('pane-unframed');
  view.prepare?.(doc);
  const host = doc.body;
  const toolbar = doc.createElement('div');
  const {modes,actions} = toolbarGroups(toolbar);
  host.append(toolbar);
  move(modes,elements(doc,view.modes));
  move(actions,elements(doc,view.toolbar));
  const controls = createPaneControls(host,page,toolbar,actions);
  for (const primary of elements(doc,view.primary)) {
    primary.classList.add('pane-primary');
    const group = primary.closest('.pane-actions > *');
    if (group) actions.append(group);
  }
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
    if (nodes.length) controls.add(id,label,[content],id === 'setup' ? toolShortcut(actions,'工况') : undefined);
  }
  for (const dialog of doc.querySelectorAll('dialog[id]')) controls.movableDialog(dialog,dialog.id);
  if (view.status) setStatus(doc,view.status);
  if (view.visual)doc.querySelector(view.visual)?.classList.add('pane-result-area');
  resultControls(doc,view,actions);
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
  cut.classList.add('pane-tool-shortcut');
  const mode = get('mode').closest('label');
  const options = get('view-options');
  const fullscreen = get('view-fullscreen');
  const commands = doc.createElement('div');
  const {modes,actions} = toolbarGroups(commands);
  host.append(commands);
  move(modes,[mode]);
  move(actions,[cut,options].filter(Boolean));
  for (const block of toolbar.querySelectorAll('.view-title,.field-tools,.view-actions,#case-actions-slot')) {
    block.classList.add('pane-hidden-chrome');
  }
  const controls = createPaneControls(host,'volume',commands,actions);
  move(actions,[live]);
  const tools = [
    ['case','工况与边界',[get('case-details'),get('bc-fields')]],
    ['solve','求解方式',[refinement,get('solve-fields'),get('help')]], ['cut','后处理',[field,get('slice-panel')]],
    ['layers','图层',[get('layers-panel')]], ['results','结果记录',[get('results-dock')]],
  ];
  for (const [id,label,nodes] of tools) {
    const trigger = id === 'case' ? toolShortcut(actions,'工况') : dockButtons.find(button=>button.dataset.dock === (id === 'cut' ? 'post' : id));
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

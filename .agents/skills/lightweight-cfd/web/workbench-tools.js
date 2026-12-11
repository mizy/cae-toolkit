// @entry Share pane controls and bounded floating windows across solver views.
export function createPaneControls(host, scope, toolbar, actions) {
  const doc = host.ownerDocument;
  const win = doc.defaultView;
  const make = (tag, className, text) => {
    const node = doc.createElement(tag);
    node.className = className;
    if (text) node.textContent = text;
    return node;
  };
  const button = (text, className = '') => {
    const node = make('button', className, text);
    node.type = 'button';
    return node;
  };
  toolbar.classList.add('pane-toolbar');
  const toolButton = button('工具 ▾', 'pane-tools-button');
  const menu = make('div', 'pane-tool-menu wb-glass');
  menu.id = 'pane-tool-menu';
  menu.hidden = true;
  toolButton.hidden = true;
  toolButton.setAttribute('aria-controls', menu.id);
  toolButton.setAttribute('aria-expanded', 'false');
  actions.append(toolButton);
  host.append(menu);

  const tools = new Map();
  const stack = [];
  const gap = 8;
  let activeDrag;
  let highest = 21;
  const positionKey = id => 'cfd.tool-position.' + scope + '.' + id;
  const limitTop = () => Math.round(Math.max(gap, toolbar.getBoundingClientRect().bottom + gap));

  function bounds(panel) {
    const top = Math.min(limitTop(), Math.max(gap, win.innerHeight - panel.offsetHeight - gap));
    return {top, right: Math.max(gap, win.innerWidth - panel.offsetWidth - gap),
      bottom: Math.max(top, win.innerHeight - panel.offsetHeight - gap)};
  }
  function place(panel, point) {
    const limits = bounds(panel);
    const x = Math.round(Math.max(gap, Math.min(limits.right, point.x)));
    const y = Math.round(Math.max(limits.top, Math.min(limits.bottom, point.y)));
    Object.assign(panel.style, {left:x + 'px', top:y + 'px', right:'auto', bottom:'auto', margin:'0'});
    return {x,y};
  }
  function readPosition(id) {
    try {
      const point = JSON.parse(win.localStorage.getItem(positionKey(id)));
      if (Number.isFinite(point?.x) && Number.isFinite(point.y)) return point;
    } catch { /* Storage may be disabled. The current window still works. */ }
  }
  function save(tool, point) {
    tool.position = point;
    try {
      if (point) win.localStorage.setItem(positionKey(tool.id), JSON.stringify(point));
      else win.localStorage.removeItem(positionKey(tool.id));
    } catch { /* Keep the in-memory position. */ }
  }
  function restore(tool) {
    if (!tool.visible()) return;
    const limits = bounds(tool.panel);
    place(tool.panel, tool.position ?? tool.autoPosition ?? {x:limits.right, y:limits.top});
  }
  function raise(tool) {
    const index = stack.indexOf(tool);
    if (index !== -1) stack.splice(index,1);
    stack.push(tool);
    tool.panel.style.zIndex = String(++highest);
    if (highest >= 60) {
      highest = 21;
      for (const item of stack) item.panel.style.zIndex = String(++highest);
    }
  }
  function bindHandle(tool, handle) {
    const {panel} = tool;
    handle.classList.add('pane-drag-handle');
    handle.setAttribute('aria-label', '移动' + tool.label + '浮窗，方向键移动，Home 复位');
    handle.title = '拖动标题移动 · 方向键移动 · Home 复位';
    panel.addEventListener('pointerdown', () => raise(tool));
    panel.addEventListener('focusin', () => raise(tool));
    handle.addEventListener('pointerdown', event => {
      if (!event.isPrimary || event.button !== 0 || activeDrag) return;
      const rect = panel.getBoundingClientRect();
      raise(tool);
      handle.setPointerCapture(event.pointerId);
      activeDrag = {tool, id:event.pointerId, startX:event.clientX, startY:event.clientY, x:rect.left, y:rect.top};
    });
    handle.addEventListener('pointermove', event => {
      if (activeDrag?.tool !== tool || activeDrag.id !== event.pointerId) return;
      const drag = activeDrag;
      drag.point = place(panel, {x:drag.x + event.clientX - drag.startX, y:drag.y + event.clientY - drag.startY});
    });
    const finish = event => {
      if (activeDrag?.tool !== tool || activeDrag.id !== event.pointerId) return;
      if (activeDrag.point) save(tool,activeDrag.point);
      activeDrag = undefined;
    };
    for (const name of ['pointerup','pointercancel','lostpointercapture']) handle.addEventListener(name,finish);
    handle.addEventListener('keydown', event => {
      if (event.key === 'Home') {
        event.preventDefault();
        tool.autoPosition = undefined; save(tool); restore(tool);
        return;
      }
      const offset = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1]}[event.key];
      if (!offset) return;
      event.preventDefault();
      const rect = panel.getBoundingClientRect();
      const step = event.shiftKey ? 32 : 8;
      save(tool,place(panel,{x:rect.left + offset[0]*step, y:rect.top + offset[1]*step}));
    });
  }
  function positionMenu() {
    const rect = toolButton.getBoundingClientRect();
    menu.style.left = Math.max(gap,Math.min(rect.right-menu.offsetWidth,win.innerWidth-menu.offsetWidth-gap)) + 'px';
    menu.style.top = limitTop() + 'px';
  }
  function showMenu(open) {
    menu.hidden = !open;
    toolButton.setAttribute('aria-expanded',String(open));
    if (!open) return;
    positionMenu();
    menu.querySelector('button')?.focus({preventScroll:true});
  }
  function syncOpen() {
    toolButton.dataset.hasOpen = String([...tools.values()].some(tool => tool.item && tool.visible()));
  }
  function open(id, show) {
    const tool = tools.get(id);
    if (!tool?.item) return;
    tool.panel.hidden = !show;
    for (const trigger of tool.triggers) trigger.setAttribute('aria-expanded',String(show));
    syncOpen();
    if (show) {
      tool.autoPosition = undefined;
      const other = stack.findLast(item=>item!==tool && item.item && item.visible());
      if (other && !tool.position) {
        const rect = other.panel.getBoundingClientRect();
        const limits = bounds(tool.panel);
        const beside = rect.left - tool.panel.offsetWidth - gap;
        tool.autoPosition = beside >= gap
          ? {x:beside,y:rect.top}
          : {x:limits.right,y:rect.bottom + gap};
      }
      restore(tool);
      raise(tool);
      tool.handle.focus({preventScroll:true});
    }
  }
  function toggle(id) {
    open(id, !tools.get(id)?.visible());
  }
  function add(id, label, nodes, trigger) {
    const elements = nodes.filter(Boolean);
    if (!elements.length) return;
    const panel = make('section','pane-tool-window wb-glass');
    panel.id = 'pane-tool-' + id;
    panel.hidden = true;
    panel.setAttribute('aria-label',label);
    const head = make('div','pane-window-head');
    const handle = button(label);
    const reset = button('复位');
    reset.setAttribute('aria-label','复位' + label + '浮窗');
    const close = button('关闭');
    close.setAttribute('aria-label','关闭' + label + '浮窗');
    head.append(handle,reset,close);
    const body = make('div','pane-window-body');
    body.append(...elements);
    panel.append(head,body);
    host.append(panel);
    const item = button(label,'pane-tool-item');
    menu.append(item);
    const triggers = trigger ? [item,trigger] : [item];
    for (const target of triggers) {
      target.setAttribute('aria-controls',panel.id);
      target.setAttribute('aria-expanded','false');
      target.onclick = () => { showMenu(false); toggle(id); };
    }
    const tool = {id,label,panel,handle,item,triggers,visible:()=>!panel.hidden,position:readPosition(id)};
    tools.set(id,tool);
    bindHandle(tool,handle);
    reset.onclick = () => {tool.autoPosition=undefined;save(tool);restore(tool);};
    close.onclick = () => {open(id,false);toolButton.focus({preventScroll:true});};
    toolButton.hidden = false;
  }
  function closeTop() {
    const tool = stack.findLast(item => item.item && item.visible());
    if (!tool) return false;
    open(tool.id,false);
    toolButton.focus({preventScroll:true});
    return true;
  }
  function closeAll() {
    showMenu(false);
    for (const [id,tool] of tools) if (tool.item && tool.visible()) open(id,false);
  }
  function movableDialog(dialog, id) {
    const heading = dialog.querySelector('h2,h3');
    if (!heading) return;
    const label = heading.textContent;
    const handle = button(label);
    const headingId = heading.id;
    handle.id = headingId;
    heading.replaceWith(handle);
    const tool = {id,label,panel:dialog,visible:()=>dialog.open,position:readPosition(id)};
    tools.set(id,tool);
    dialog.classList.add('pane-movable-dialog');
    bindHandle(tool,handle);
    new win.MutationObserver(() => restore(tool)).observe(dialog,{attributeFilter:['open']});
  }

  function layout() {
    const top = limitTop();
    doc.documentElement.style.setProperty('--wb-tool-top', top + 'px');
    doc.documentElement.style.setProperty('--wb-content-top', Math.max(62, top + 5) + 'px');
    if (!menu.hidden) positionMenu();
    for (const tool of tools.values()) if (activeDrag?.tool !== tool) restore(tool);
  }
  toolButton.onclick = () => showMenu(menu.hidden);
  doc.addEventListener('pointerdown', event => {
    if (!menu.hidden && !menu.contains(event.target) && !toolButton.contains(event.target)) showMenu(false);
  });
  doc.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || event.defaultPrevented || stack.some(tool => !tool.item && tool.visible())) return;
    if (!menu.hidden) {
      event.preventDefault(); showMenu(false); toolButton.focus({preventScroll:true});
    } else if (closeTop()) event.preventDefault();
  });
  const resize = new win.ResizeObserver(layout);
  resize.observe(toolbar);
  win.addEventListener('resize',layout);
  if (win.frameElement?.hasAttribute('data-cfd-workbench-frame')) {
    const theme = button('切换浅色／暗色');
    const immersive = button('进入沉浸视图');
    for (const [control,action] of [[theme,'theme'],[immersive,'immersive']]) {
      control.onclick = () => doc.dispatchEvent(new CustomEvent('cfd:appearance',{detail:action}));
    }
    add('appearance','工作台显示',[theme,immersive]);
  }
  layout();
  return {add,toggle,closeAll,movableDialog,toolButton};
}

export function bindViewportTheme(scene, doc = document) {
  if (!scene.setBackground) return;
  const root = doc.documentElement;
  const apply = () => {
    const theme = root.dataset.workbenchTheme;
    if (theme) scene.setBackground(theme === 'light' ? 0xe8ecf3 : 0x1b202d);
  };
  new doc.defaultView.MutationObserver(apply).observe(root,{attributeFilter:['data-workbench-theme']});
  apply();
}

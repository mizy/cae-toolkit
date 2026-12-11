import {bindViewportTheme} from './workbench-tools.js?v=9';
import {mountVolumePane} from './workbench-pane.js?v=7';

// @entry Bind viewport commands to the same camera and layer controls as the workbench.
export function mountViewportControls(scene, canvas) {
  const get = id => document.getElementById(id);
  const stage = get('stage');
  const workspace = get('workspace');
  const menu = get('view-menu');
  const options = get('view-options');
  const fullscreen = get('view-fullscreen');
  const dockButtons = [...document.querySelectorAll('[data-dock]')];
  const panels = [...get('inspector').querySelectorAll('[data-dock-panel]')];
  const visibleItems = () => [...menu.querySelectorAll('button:not([hidden])')];
  let returnFocus = options;
  let rightPress;
  let openDock;

  const setup = get('case-details');
  const solverBar = get('solver-bar');
  setup.append(get('case-subtitle'),get('grid'),solverBar);
  // Each dimension owns its controls: case picks stay in the case panel, the rest move out.
  get('solve-fields').append(get('mode').closest('label'), get('resolution').closest('label'), get('budget-label'), get('steady-reset'));
  get('bc-fields').prepend(get('tunnel-wall-label'));
  const actions = get('case-actions-slot');
  actions.append(get('live'));
  // One toolbar: case title and status lead the row, solver actions sit before the view buttons.
  const head = stage.querySelector('.vhead');
  head.prepend(get('case-title').closest('.intro'));
  head.querySelector('.view-actions').before(actions);
  if (new URLSearchParams(location.search).get('workbench') === 'refinement') {
    actions.prepend(get('example').closest('label'));
  }
  get('results-panel').append(get('results-dock'));
  document.querySelector('.legend').append(get('step'));
  const layerKeys = get('layer-keys');
  layerKeys.append(...['slice-intersection-key','slice-wall-key','slice-inactive-key','slice-sampling-note'].map(get));

  function setDock(name) {
    openDock = name;
    workspace.classList.toggle('inspector-closed', !name);
    for (const panel of panels) panel.hidden = panel.dataset.dockPanel !== name;
    for (const button of dockButtons) button.setAttribute('aria-expanded', String(button.dataset.dock === name));
  }
  setDock();
  if (window.frameElement?.hasAttribute('data-cfd-workbench-frame')) {
    mountVolumePane(stage,workspace,dockButtons,panels);
    bindViewportTheme(scene);
  } else {
    for (const button of dockButtons) button.onclick = () => {
      const name = button.dataset.dock;
      setDock(openDock === name ? undefined : name);
    };
  }

  const isFull = () => document.fullscreenElement === workspace || workspace.classList.contains('full-viewport');
  function syncFullscreen() {
    fullscreen.textContent = isFull() ? '退出全屏' : '全屏';
    fullscreen.setAttribute('aria-pressed', String(isFull()));
  }
  async function toggleFullscreen() {
    if (document.fullscreenElement === workspace) {
      await document.exitFullscreen();
    } else if (workspace.classList.contains('full-viewport')) {
      workspace.classList.remove('full-viewport');
      document.body.classList.remove('viewport-expanded');
    } else {
      try {
        await workspace.requestFullscreen();
      } catch {
        workspace.classList.add('full-viewport');
        document.body.classList.add('viewport-expanded');
      }
    }
    syncFullscreen();
  }
  fullscreen.onclick = toggleFullscreen;
  document.addEventListener('fullscreenchange', syncFullscreen);
  get('view-fit').onclick = () => scene.fit();

  const commands = {
    fit: () => scene.fit(),
    reset: () => get('home').click(),
    iso: () => scene.setStandardView('iso'),
    normal: () => {
      const axis = Number(get('axis').querySelector('[aria-pressed="true"]').dataset.value);
      const direction = [0, 0, 0];
      direction[axis] = 1;
      scene.setViewDirection(direction);
    },
    orthographic: () => scene.setProjection(scene.getProjection() === 'orthographic' ? 'perspective' : 'orthographic'),
    fullscreen: toggleFullscreen,
  };

  function showMenu(x, y, origin) {
    returnFocus = origin;
    for (const item of menu.querySelectorAll('[data-view-command]')) {
      const target = get(item.dataset.viewCommand);
      item.hidden = target.hidden || target.disabled;
      item.textContent = target.textContent;
    }
    const items = visibleItems();
    const full = isFull(), orthographic = scene.getProjection() === 'orthographic';
    for (const item of items) {
      if (item.getAttribute('role') !== 'menuitemcheckbox') continue;
      const checked = item.dataset.toggle ? get(item.dataset.toggle).checked
        : item.dataset.action === 'fullscreen' ? full : orthographic;
      item.setAttribute('aria-checked', String(checked));
    }
    menu.hidden = false;
    options.setAttribute('aria-expanded', 'true');
    const bounds = stage.getBoundingClientRect();
    menu.style.left = Math.max(6, Math.min(x - bounds.left, bounds.width - menu.offsetWidth - 6)) + 'px';
    menu.style.top = Math.max(6, Math.min(y - bounds.top, bounds.height - menu.offsetHeight - 6)) + 'px';
    items[0].focus({preventScroll: true});
  }
  function closeMenu(restoreFocus = false) {
    menu.hidden = true;
    options.setAttribute('aria-expanded', 'false');
    if (restoreFocus) returnFocus.focus({preventScroll: true});
  }
  document.addEventListener('cfd:immersive', () => closeMenu());
  options.onclick = () => {
    if (!menu.hidden) return closeMenu(true);
    const button = options.getBoundingClientRect();
    showMenu(button.left, button.bottom + 5, options);
  };
  canvas.addEventListener('contextmenu', event => event.preventDefault());
  canvas.addEventListener('pointerdown', event => {
    if (event.button === 2) rightPress = {x: event.clientX, y: event.clientY, moved: false};
  }, true);
  canvas.addEventListener('pointermove', event => {
    if (rightPress && Math.hypot(event.clientX - rightPress.x, event.clientY - rightPress.y) > 5) {
      rightPress.moved = true;
    }
  }, true);
  canvas.addEventListener('pointercancel', () => { rightPress = undefined; });
  canvas.addEventListener('pointerup', event => {
    if (event.button !== 2 || !rightPress) return;
    const {x, y, moved} = rightPress;
    rightPress = undefined;
    if (!moved && Math.hypot(event.clientX - x, event.clientY - y) <= 5) {
      showMenu(event.clientX, event.clientY, canvas);
    }
  }, true);
  canvas.addEventListener('keydown', event => {
    if (event.key !== 'ContextMenu' && !(event.shiftKey && event.key === 'F10')) return;
    event.preventDefault();
    const bounds = canvas.getBoundingClientRect();
    showMenu(bounds.left + 18, bounds.top + 54, canvas);
  });
  menu.addEventListener('click', event => {
    const item = event.target.closest('button');
    if (!item || item.disabled) return;
    closeMenu(true);
    if (item.dataset.toggle) get(item.dataset.toggle).click();
    else if (item.dataset.viewCommand) get(item.dataset.viewCommand).click();
    else commands[item.dataset.action]();
  });
  menu.addEventListener('keydown', event => {
    const items = visibleItems();
    const index = items.indexOf(document.activeElement);
    const next = {ArrowDown: index + 1, ArrowUp: index - 1, Home: 0, End: items.length - 1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    items[(next + items.length) % items.length].focus();
  });
  document.addEventListener('pointerdown', event => {
    if (!menu.hidden && !menu.contains(event.target) && !options.contains(event.target)) closeMenu();
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || event.defaultPrevented) return;
    if (!menu.hidden) {
      event.preventDefault();
      closeMenu(true);
    } else if (workspace.classList.contains('full-viewport')) {
      void toggleFullscreen();
    } else if (openDock) {
      const trigger = dockButtons.find(button => button.dataset.dock === openDock);
      setDock();
      trigger?.focus({preventScroll:true});
    }
  });
}

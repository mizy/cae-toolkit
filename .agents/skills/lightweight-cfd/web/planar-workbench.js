import {bindCasePlayback} from './case-playback.js';

// @entry Mount the controls shared by planar case details and editors.
export function mountPlanarControls(host, panel) {
  host.innerHTML = `
    <nav id="planar-modes" class="mode-tabs" role="tablist" aria-label="结果模式" hidden></nav>
    <label id="quantity-label" hidden>场量 <select id="quantity"></select></label>
    <button id="run" class="primary" type="button" hidden>运行</button>
    <button id="play" type="button" aria-controls="interval" hidden>播放结果</button>
    <div id="timeline" class="timeline" hidden>
      <label><span id="interval-label">物理时间</span><input id="interval" type="range" min="0" step="1"></label>
    </div>
    <output id="time"></output>`;

  const doc = host.ownerDocument;
  const tabs = doc.getElementById('planar-modes');
  const quantity = doc.getElementById('quantity');
  const run = doc.getElementById('run');
  const playback = bindCasePlayback({
    button:doc.getElementById('play'),
    timeline:doc.getElementById('timeline'),
    slider:doc.getElementById('interval'),
    time:doc.getElementById('time'),
    label:doc.getElementById('interval-label'),
  });
  const status = doc.getElementById('status');
  const errorBanner = doc.createElement('div');
  errorBanner.id = 'run-error-banner';
  errorBanner.className = 'run-error-banner';
  errorBanner.setAttribute('role','alert');
  errorBanner.hidden = true;
  const errorHeading = doc.createElement('strong');
  errorHeading.textContent = '求解失败';
  const errorText = doc.createElement('span');
  errorText.id = 'run-error-text';
  const errorClose = doc.createElement('button');
  errorClose.type = 'button';
  errorClose.textContent = '关闭';
  errorClose.setAttribute('aria-label','关闭错误提示');
  errorClose.onclick = () => { errorBanner.hidden = true; };
  const errorBody = doc.createElement('div');
  errorBody.append(errorHeading,errorText);
  errorBanner.append(errorBody,errorClose);
  doc.body.append(errorBanner);
  const option = panel.querySelector('[data-planar-option]');
  if (option) host.insertBefore(option,run);
  return {
    ...playback,
    setQuantities(entries, onChange) {
      quantity.replaceChildren(...entries.map(([value, label]) => new Option(label,value)));
      quantity.parentElement.hidden = !entries.length;
      quantity.onchange = () => onChange(quantity.value);
    },
    setModes(entries, onChange) {
      tabs.hidden = entries.length < 2;
      panel.setAttribute('role','tabpanel');
      tabs.replaceChildren(...entries.map(([mode, label], index) => {
        const button = doc.createElement('button');
        button.id = 'mode-' + mode;
        button.type = 'button';
        button.dataset.mode = mode;
        button.textContent = label;
        button.setAttribute('role','tab');
        button.setAttribute('aria-controls',panel.id);
        button.onclick = () => onChange(mode);
        button.onkeydown = event => {
          const last = entries.length - 1;
          const destinations = {Home:0, End:last, ArrowLeft:(index+last) % entries.length, ArrowRight:(index+1) % entries.length};
          if (!Object.hasOwn(destinations,event.key)) return;
          event.preventDefault();
          const next = destinations[event.key];
          onChange(entries[next][0]);
          tabs.children[next].focus();
        };
        return button;
      }));
    },
    selectMode(mode, disabled = false) {
      for (const button of tabs.children) {
        const selected = button.dataset.mode === mode;
        button.tabIndex = selected ? 0 : -1;
        button.disabled = disabled;
        button.setAttribute('aria-selected',String(selected));
        if (selected) panel.setAttribute('aria-labelledby',button.id);
      }
    },
    setRun(label, onRun) {
      run.hidden = false;
      run.textContent = label;
      run.onclick = onRun;
    },
    setStatus(text, failed = false) {
      status.textContent = text;
      status.toggleAttribute('data-error',failed);
      if (failed && text) {
        errorText.textContent = text;
        errorBanner.hidden = false;
      } else if (!failed) {
        errorBanner.hidden = true;
      }
    },
  };
}

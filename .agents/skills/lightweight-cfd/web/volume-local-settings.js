// @entry Resolve the preset against the current 3D cut-cell case.
export function localPreset(base, preset, quickGrid) {
  const result = structuredClone(base);
  if (preset === 'fine') return result;
  if (preset !== 'quick') throw Error('未知求解预设');
  const dt = base.time_step_s;
  if (quickGrid) {
    result.cell_edges_m = structuredClone(quickGrid.cell_edges_m);
    result.max_cells = quickGrid.max_cells;
  }
  result.narrow_wake_refinement = true;
  result.adaptive_time_step = {target_cfl:0.8, min_step_s:dt/2, max_step_s:dt*1.4};
  return result;
}

// @entry The solve dock owns the draft. Selecting a preset never modifies the case or last field.
export function mountLocalSettings(container, {caseInput, quickGrid, timeS}) {
  const form = document.createElement('form');
  form.className = 'local-settings';
  form.innerHTML = `
    <label for="local-preset">求解预设 <select id="local-preset" name="preset">
      <option value="fine">精细 · 验证基准</option><option value="quick">快速 · 日常测试</option>
      <option value="custom" disabled>自定义</option>
    </select></label>
    <label for="local-mesh-budget">网格上限 <input id="local-mesh-budget" name="maxCells" type="number" step="1" required></label>
    <label class="local-settings-toggle" for="local-refine"><input id="local-refine" name="refine" type="checkbox">尾迹按需加密</label>
    <label class="local-settings-toggle" for="local-adaptive"><input id="local-adaptive" name="adaptive" type="checkbox">CFL 自适应</label>
    <fieldset name="cflFields" aria-label="自适应时间步">
      <label for="local-target-cfl">目标 CFL <input id="local-target-cfl" name="targetCfl" type="number" min="0.001" max="0.999" step="any" required></label>
      <label for="local-min-step">最小步长 (µs) <input id="local-min-step" name="minStep" type="number" min="0.001" step="any" required></label>
      <label for="local-max-step">最大步长 (µs) <input id="local-max-step" name="maxStep" type="number" min="0.001" step="any" required></label>
    </fieldset>
    <label for="local-output-time">输出时刻 (s) <input id="local-output-time" name="time" type="number" min="0.000001" step="any" required></label>`;
  container.append(form);
  const {preset,maxCells,refine,adaptive,cflFields,targetCfl,minStep,maxStep,time} = form.elements;
  const baseStep = caseInput.time_step_s * 1e6;
  minStep.max = baseStep.toPrecision(10);
  maxStep.min = baseStep.toPrecision(10);
  time.value = timeS;
  let selected;
  const showAdaptive = () => { cflFields.hidden = cflFields.disabled = !adaptive.checked; };
  function fill(name) {
    selected = localPreset(caseInput,name,quickGrid);
    maxCells.min = selected.cell_edges_m.reduce((n,axis)=>n*(axis.length-1),1);
    maxCells.value = selected.max_cells;
    refine.checked = Boolean(selected.narrow_wake_refinement);
    const control = selected.adaptive_time_step;
    adaptive.checked = Boolean(control);
    targetCfl.value = control?.target_cfl ?? 0.8;
    minStep.value = control ? Number((control.min_step_s*1e6).toPrecision(10)) : baseStep/2;
    maxStep.value = control ? Number((control.max_step_s*1e6).toPrecision(10)) : baseStep*1.4;
    showAdaptive();
  }
  fill('fine');
  preset.addEventListener('change',()=>fill(preset.value));
  form.addEventListener('input',event=>{
    if (event.target === preset || event.target === time) return;
    preset.value = 'custom';
    showAdaptive();
  });
  form.addEventListener('submit',event=>event.preventDefault());
  return {
    read() {
      if (!form.reportValidity()) return null;
      const resolved = structuredClone(selected);
      if (preset.value === 'custom') {
        resolved.max_cells = maxCells.valueAsNumber;
        resolved.narrow_wake_refinement = refine.checked;
        resolved.adaptive_time_step = adaptive.checked ? {
          target_cfl:targetCfl.valueAsNumber, min_step_s:minStep.valueAsNumber*1e-6,
          max_step_s:maxStep.valueAsNumber*1e-6,
        } : null;
      }
      return {caseInput:resolved, timeS:time.valueAsNumber, preset:preset.value};
    },
    setBusy(busy) {
      for (const input of [preset,maxCells,refine,adaptive,time]) input.disabled = busy;
      cflFields.disabled = busy || !adaptive.checked;
    },
  };
}

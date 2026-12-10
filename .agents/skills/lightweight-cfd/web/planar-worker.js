let runtime;

async function loadRuntime() {
  if (runtime) return runtime;
  let module;
  try {
    module = await import('./pkg/lightweight_cfd.js?v=planar-experiments-1');
  } catch (error) {
    throw new Error(`WebGPU 求解器模块加载失败 · ${error.message}`);
  }
  const wasm = new URL('./pkg/lightweight_cfd_bg.wasm?v=planar-experiments-1', import.meta.url);
  try {
    const response = await fetch(wasm);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    await module.default({module_or_path:response});
  } catch (error) {
    throw new Error(`WebAssembly 求解器启动失败 · ${error.message}`);
  }
  runtime = module;
  return runtime;
}

async function sample(session, id, type) {
  const data = JSON.parse(await session.snapshot_json(false));
  const field = new Float32Array(data.cell_field.length * 3);
  data.cell_field.forEach((row, i) => field.set(row, 3 * i));
  const {step, time_s, peak, steady, grid, inlet_flux_m2_s, outlet_flux_m2_s,
    device, solver_revision, divergence_tolerance_s_inv} = data;
  const layout = step === 0 || steady ? grid.cells.map(c => c.value_index) : undefined;
  postMessage({id, type, data: {step, time_s, peak, steady, inlet_flux_m2_s, outlet_flux_m2_s,
    device, solver_revision, divergence_tolerance_s_inv, layout, field}}, [field.buffer]);
}

// @entry Load the planar runtime and execute a workbench request.
self.onmessage = async ({data: {id, action, json, steps, settings, sampleStride}}) => {
  let session;
  try {
    const {PlanarMacSession, planar_mac_grid_json} = await loadRuntime();
    if (action === 'mesh') {
      postMessage({id, type: 'mesh', data: JSON.parse(planar_mac_grid_json(json))});
      return;
    }
    session = await PlanarMacSession.open(json);
    if (action === 'benchmark-steady') {
      const started = performance.now();
      await session.start_steady(JSON.stringify(settings));
      let pending;
      do {
        if (performance.now() - started > 60000) throw new Error('达到 60 秒浏览器求解预算，尚未达到稳态');
        pending = await session.advance_steady_window();
        postMessage({id, type: 'steady-progress', data: JSON.parse(session.steady_progress_json())});
      } while (pending);
      await sample(session, id, 'benchmark-result');
      return;
    }
    if (action === 'benchmark-startup') {
      const started = performance.now();
      await sample(session, id, 'benchmark-sample');
      for (let n = 0; n < steps;) {
        const target = Math.min(n + sampleStride, steps);
        while (n < target) {
          if (performance.now() - started > 60000) throw new Error('达到 60 秒浏览器求解预算');
          const count = Math.min(32, target - n);
          await session.advance(count);
          n += count;
        }
        await sample(session, id, n === steps ? 'benchmark-result' : 'benchmark-sample');
      }
      return;
    }
    postMessage({id, type:'run-frame', data:JSON.parse(await session.snapshot_json(true))});
    for (let done = 0; done < steps;) {
      const count = Math.min(64, steps - done);
      await session.advance(count);
      done += count;
      postMessage({id, type:done < steps ? 'run-frame' : 'result',
        data:JSON.parse(await session.snapshot_json(true))});
    }
  } catch (error) {
    let partial;
    if (session) {
      try { partial = JSON.parse(await session.snapshot_json(true)); }
      catch { /* The step error remains the primary diagnostic. */ }
    }
    postMessage({id, type: 'failure', message: String(error), data: partial});
  } finally {
    session?.free();
  }
};

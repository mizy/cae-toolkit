// @entry Recompute the selected frozen mesh with the shared Rust/wgpu solver.
self.onmessage = async ({data}) => {
  try {
    if(data.action !== 'grid' && !navigator.gpu)throw Error('当前浏览器的工作线程缺少 WebGPU 支持');
    const runtime = await import(data.runtime);
    await runtime.default();
    const stl = new Uint8Array(data.stl);
    const input = JSON.stringify(data.caseInput);
    const payload = data.action === 'grid' ? runtime.local_grid_preview_json(stl,input,true) :
      data.action === 'run' ? await runtime.solve_local_mac_until_json(stl,input,data.timeS,false) :
        await runtime.solve_local_mac_json(stl,input,data.steps,data.gaussianPressure);
    self.postMessage({payload});
  } catch(error) {
    self.postMessage({error:String(error?.message || error)});
  }
};

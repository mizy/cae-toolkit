// @entry Recompute the selected frozen mesh with the shared Rust/wgpu solver.
self.onmessage = async ({data}) => {
  try {
    if(!navigator.gpu)throw Error('当前浏览器的工作线程缺少 WebGPU 支持');
    const runtime = await import(data.runtime);
    await runtime.default();
    const payload = await runtime.solve_local_mac_json(
      new Uint8Array(data.stl), JSON.stringify(data.caseInput), data.steps, data.gaussianPressure
    );
    self.postMessage({payload});
  } catch(error) {
    self.postMessage({error:String(error?.message || error)});
  }
};

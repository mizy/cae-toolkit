import assert from 'node:assert/strict';
import {test} from 'node:test';
import {gzipSync} from 'node:zlib';
import {loadLocalPreview, localSection} from '../web/volume-local-preview.js';

test('adaptive slice preserves a single large far-field cell beside two fine cells', () => {
  const field={dim:[3,2,2],fineBox:[[2,0,0],[3,2,2]],leaves:[
    {bounds:[[0,0,0],[2,2,2]],fraction:1,value:[.9,0,0,1],speed:.9},
    {bounds:[[2,0,0],[3,1,1]],fraction:.9,value:[1,0,0,2],speed:1},
    {bounds:[[2,1,0],[3,2,1]],fraction:.04,value:null},
  ]};
  const clip={pts:[[2.3,0,.5],[3,0,.5],[3,1,.5]],gridSides:[true,true,false]};
  const plan={cells:new Map([[2,[clip]]]),contour:[]};
  const section=localSection(field,plan,2,0,'speed',n=>String(n),'sealed');
  assert.equal(section.items.length,3);
  assert.deepEqual(section.items[0].pts,[[0,0,.5],[2,0,.5],[2,2,.5],[0,2,.5]]);
  assert.deepEqual(section.items[1].pts,clip.pts);
  assert.equal(section.items[2].fill,'sealed');
  assert.equal(section.inactive,true);
  assert.equal(section.contour.length,4);
});

test('local replay forwards the selected pressure guess and verifies the worker used it', async t => {
  const snapshot={
    format:'lightweight-cfd-local-field-v1', step:1, solver_revision:'test',
    case:{cell_edges_m:[[0,1],[0,1],[0,1]]},
    mesh:{refined_parents:0, leaf_cells:1, cut:{source_fnv1a64:'body'}},
    leaves:[{bounds_m:[[0,0,0],[1,1,1]],fluid_fraction:1,value_index:0}],
    cell_field:[[1,0,0,0]], gaussian_pressure_kernels:32,
  };
  const sent=[];
  let ignorePressureSelection=false;
  t.mock.method(globalThis,'fetch',async url=>{
    if(url.pathname==='/manifest.json'){
      return Response.json({cases:[{id:'local',data:'field.gz',surface:'surface.stl',runtime:'solver.js'}]});
    }
    if(url.pathname==='/field.gz')return new Response(gzipSync(JSON.stringify(snapshot)));
    return new Response(new Uint8Array([0]));
  });
  const oldLocation=Object.getOwnPropertyDescriptor(globalThis,'location');
  const oldWorker=Object.getOwnPropertyDescriptor(globalThis,'Worker');
  function restore(name, descriptor){
    if(descriptor)Object.defineProperty(globalThis,name,descriptor);
    else delete globalThis[name];
  }
  t.after(()=>{
    restore('location',oldLocation);
    restore('Worker',oldWorker);
  });
  globalThis.location=new URL('http://localhost/');
  globalThis.Worker=class {
    postMessage(request){
      sent.push(request.gaussianPressure);
      const kernels=request.gaussianPressure && !ignorePressureSelection ? 32 : 0;
      this.onmessage({data:{payload:JSON.stringify({...snapshot,gaussian_pressure_kernels:kernels})}});
    }
    terminate(){}
  };
  const preview=await loadLocalPreview(new URLSearchParams('local-preview=/manifest.json'));
  assert.equal(preview.gaussianPressure,true);
  assert.equal((await preview.solve()).field.meta.gaussian_pressure_kernels,32);
  assert.equal((await preview.solve(false)).field.meta.gaussian_pressure_kernels,0);
  ignorePressureSelection=true;
  await assert.rejects(preview.solve(true),/压力修正方式/);
  assert.deepEqual(sent,[true,false,true]);
});

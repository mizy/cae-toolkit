// @entry Own local case metadata and snapshots. A run never overwrites its input case.
const databaseName = 'lightweight-cfd-workbench';
let database;

function connect() {
  database ??= new Promise((resolve,reject) => {
    const request = indexedDB.open(databaseName,1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore('cases',{keyPath:'id'});
      request.result.createObjectStore('records',{keyPath:'id'});
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  }).catch(error => {database = undefined;throw error;});
  return database;
}
async function read(store, key) {
  const db = await connect();
  return new Promise((resolve,reject) => {
    const query = db.transaction(store).objectStore(store);
    const request = key === undefined ? query.getAll() : query.get(key);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}
async function write(pairs) {
  const db = await connect();
  return new Promise((resolve,reject) => {
    const transaction = db.transaction(pairs.map(([name]) => name),'readwrite');
    for (const [name,value] of pairs) transaction.objectStore(name).put(value);
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.error ?? Error('浏览器未保存这次写入'));
  });
}

export function classifyJson(item) {
  if (item?.format === 'lightweight-cfd-planar-field-v1' && item.case && item.field?.cell_field)
    return {kind:'planar-field',page:'planar.html',configure:'planar.html'};
  if (item?.format === 'lightweight-cfd-dimensional-v1' && item.cases?.length && item.cases.every(c=>typeof c.id==='string'))
    return {kind:'report',page:'cfd-accuracy.html',example:item.cases[0]?.id};
  if (item?.format === 'lightweight-cfd-run-v1' && item.case && Array.isArray(item.batches))
    return {kind:item.steady?'steady-run':'run',page:'workbench-result.html',replay:true};
  if (item?.format === 'lightweight-cfd-vof-run-v1' && item.case && Array.isArray(item.history))
    return {kind:'metrics',page:'workbench-result.html',configure:'vof.html'};
  if (item?.physics === 'planar_mac' && item.geometry?.bounds_m && item.grid)
    return {kind:'case',page:'planar.html'};
  if (item?.physics === 'vof')
    return {kind:'case',page:'vof.html'};
  if (item?.geometry?.type && (item.grid_cells || item.cell_size_m))
    return {kind:'case',page:'flow.html'};
  throw Error('这份 JSON 不是工作台支持的工况或结果记录。');
}
async function classify(file) {
  const name = file.name.toLowerCase();
  if (name.endsWith('.stl')) {
    const header = await file.slice(0,84).arrayBuffer();
    const binary = header.byteLength === 84 && new DataView(header).getUint32(80,true)*50+84 === file.size;
    const ascii = /^\s*solid(?:\s|$)/i.test(new TextDecoder().decode(header));
    if (!binary && !ascii) throw Error('请选择有效的 STL 文件。');
    return {kind:'stl',page:'flow.html'};
  }
  if (name.endsWith('.vti')) {
    const meta = await readFieldManifest(file);
    return {kind:'field',page:'volume-preview.html',step:meta.step,time:meta.time_s,replay:Boolean(meta.run?.case)};
  }
  if (name.endsWith('.json')) return classifyJson(JSON.parse(await file.text()));
  throw Error('支持的文件类型为 JSON、STL 与全场 VTI。');
}
const isInput = kind => kind === 'case' || kind === 'stl';

export async function importWorkbenchFile(file, existingCase) {
  const type = await classify(file);
  const key = crypto.randomUUID();
  const title = file.name.replace(/\.[^.]+$/, '');
  const caseId = isInput(type.kind) || !existingCase ? 'local-' + key : existingCase;
  const created = Date.now();
  const local = {id:caseId,title,created,page:type.page,kind:type.kind,example:type.example};
  if (isInput(type.kind)) {
    await write([['cases',{...local,blob:file,name:file.name}]]);
    return {caseId};
  }
  const record = {id:key,caseId,title,created,...type,blob:file,source:'导入'};
  const pairs = existingCase ? [['records',record]] : [['cases',local],['records',record]];
  await write(pairs);
  return {caseId,result:key};
}

export async function saveWorkbenchRecord(info) {
  const frame = window.frameElement;
  const caseId = frame?.dataset.caseId;
  if (!caseId) return;
  const outcome = {id:crypto.randomUUID(),caseId,created:Date.now(),source:'本地计算',
    configRevision:frame.dataset.configRevision || '',
    mode:frame.dataset.caseMode || '',...info};
  await write([['records',outcome]]);
  document.dispatchEvent(new CustomEvent('cfd:record-saved',{detail:outcome.id}));
  return outcome.id;
}

export const readLocalCases = () => read('cases');
export const readWorkbenchRecords = () => read('records');
export const readWorkbenchRecord = id => read('records',id);
export async function loadLocalInput(url = new URL(location.href)) {
  const local = url.searchParams.get('local');
  const replay = url.searchParams.get('replay');
  const saved = replay ? await readWorkbenchRecord(replay) : local ? await read('cases',local) : null;
  if ((replay || local) && !saved?.blob) throw Error('此浏览器找不到本地工况文件。');
  return saved;
}

export async function readFieldManifest(blob) {
  const xml = new DOMParser().parseFromString(await blob.text(),'application/xml');
  const data = [...xml.querySelectorAll('DataArray')];
  const manifest = data.find(node=>node.getAttribute('Name')==='manifest_utf8');
  if (!manifest || !data.some(node=>node.getAttribute('Name')==='velocity_m_s'))
    throw Error('请选择由轻量 CFD 导出的全场 VTI。');
  const bytes = Uint8Array.from(atob(manifest.textContent.trim()), char => char.charCodeAt(0));
  const meta = JSON.parse(new TextDecoder().decode(bytes.slice(4)));
  if (meta.format !== 'lightweight-cfd-field-v1' || !meta.grid_cells || !meta.spacing_m)
    throw Error('VTI 文件缺少工作台需要的网格和场元数据。');
  return meta;
}

export async function saveWorkbenchConfig(config) {
  const frame=window.frameElement;
  const id=frame?.dataset.caseId;
  if (!id) return;
  const existing=await read('cases',id);
  const configRevision=crypto.randomUUID();
  const saved={id,title:existing?.title ?? frame.title,created:existing?.created ?? Date.now(),
    page:new URL(location.href).pathname.split('/').at(-1),kind:'case',configRevision,
    blob:new Blob([JSON.stringify(config)],{type:'application/json'})};
  await write([['cases',saved]]);
  frame.dataset.configRevision=configRevision;
  document.dispatchEvent(new CustomEvent('cfd:record-saved'));
}

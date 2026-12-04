// Lazily create a directory for one run. Files are immutable after close().
const namespace = 'lightweight-cfd-history-v1';
const leased = /^run-[0-9a-f-]{36}$/;
let reaped;

async function reapClosedRuns(root) {
  for await (const [name] of root.entries()) {
    if (!leased.test(name)) continue;
    await navigator.locks.request(namespace + '/' + name, {ifAvailable:true}, async lock => {
      if (lock) await root.removeEntry(name, {recursive:true}).catch(() => {});
    });
  }
}

export async function openHistoryStore() {
  const opfs = await navigator.storage.getDirectory();
  const root = await opfs.getDirectoryHandle(namespace, {create:true});
  const locks = navigator.locks;
  // Names without leases belong to implementations that cannot coordinate tabs.
  const id = (locks ? 'run-' : 'session-') + crypto.randomUUID();
  let release, lease;
  if (locks) {
    reaped ??= reapClosedRuns(root).catch(() => {});
    await reaped;
    let held;
    const acquired = new Promise(resolve => { held = resolve; });
    lease = locks.request(namespace + '/' + id, () => new Promise(resolve => {
      release = resolve;
      held();
    }));
    await Promise.race([acquired, lease]);
  }
  let dir;
  try {
    dir = await root.getDirectoryHandle(id, {create:true});
  } catch (error) {
    release?.();
    throw error;
  }
  return {
    async put(index, metrics, sections) {
      // One closed file publishes both streams together.
      const metricBytes = new Blob([metrics]);
      const header = new DataView(new ArrayBuffer(4));
      header.setUint32(0, metricBytes.size, true);
      const handle = await dir.getFileHandle(String(index), {create:true});
      const writer = await handle.createWritable();
      try {
        await writer.write(new Blob([header.buffer, metricBytes, sections]));
        await writer.close();
      } catch (error) {
        await writer.abort().catch(() => {});
        throw error;
      }
    },
    async get(index) {
      const file = await (await dir.getFileHandle(String(index))).getFile();
      // Detach snapshots from the immutable source file before cleanup on reset.
      const bytes = await file.arrayBuffer();
      const n = new DataView(bytes).getUint32(0, true);
      if (n > bytes.byteLength - 4) throw new Error('工况历史分块损坏');
      return [new Blob([new Uint8Array(bytes,4,n)]), new Blob([new Uint8Array(bytes,4+n)])];
    },
    async dispose() {
      try { await root.removeEntry(id,{recursive:true}); }
      finally { release?.(); await lease; }
    }
  };
}

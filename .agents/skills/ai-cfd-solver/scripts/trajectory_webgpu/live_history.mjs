import {openHistoryStore} from '/lightweight/history-store.js';

const framesPerChunk = 16;

// @entry Retain compact, already-decoded WebGPU snapshots for the current run.
export function createLiveHistory(hotFrames) {
  let store, archived = 0, cached;
  const pending = [];
  return {
    failed: false,
    async record(field) {
      if (this.failed) return;
      pending.push(field);
      if (pending.length <= hotFrames) return;
      const chunk = pending.slice(0, framesPerChunk);
      try {
        store ??= await openHistoryStore();
        // The shared store's optional second stream is unused for field chunks.
        await store.put(archived, new Blob(chunk), '');
        archived += chunk.length;
        pending.splice(0, chunk.length);
      } catch {
        this.failed = true;
        pending.length = 0;
      }
    },
    async read(index, fieldLength) {
      if (index >= archived) throw Error('此帧未写入历史');
      const first = index - index % framesPerChunk;
      if (cached?.first !== first) {
        cached = {first, values: store.get(first).then(async ([data]) => {
          if (data.size !== fieldLength * Float32Array.BYTES_PER_ELEMENT * framesPerChunk) {
            throw Error('流场历史数据不完整');
          }
          return new Float32Array(await data.arrayBuffer());
        })};
      }
      const values = await cached.values;
      const start = (index - first) * fieldLength;
      return values.subarray(start, start + fieldLength);
    },
    async dispose() {
      await store?.dispose();
    },
  };
}

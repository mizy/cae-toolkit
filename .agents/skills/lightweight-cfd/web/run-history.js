import {columnsFor,thermalSummary} from './thermal.js';
import {openHistoryStore} from './history-store.js';

const metricColumns = ['drag_n_per_m','pressure_min_pa','pressure_max_pa','speed_max_m_s','divergence_max_s_inv','fine_sweeps','inlet_speed_m_s','lift_n_per_m'];
const sectionColumns = ['step','section_static_pressure_drop_pa','inlet_volume_flow_m2_s','outlet_volume_flow_m2_s'];
export const FRAME_STRIDE = metricColumns.length;
const rowsPerChunk = 1024;
const retainedChunks = 2;
const batchLimit = 32;

// A chunk owns complete solver batches, including their final sectional measurement.
function newChunk(first) {
  return {first, count:0, metrics:new Float32Array((rowsPerChunk+batchLimit-1)*FRAME_STRIDE), sections:[]};
}
function serialize(chunk) {
  const rows = Array.from({length:chunk.count}, (_,i) => Array.from(chunk.metrics.subarray(i*FRAME_STRIDE,(i+1)*FRAME_STRIDE)));
  return [JSON.stringify(rows).slice(1,-1), JSON.stringify(chunk.sections).slice(1,-1)];
}
function addRange(ranges, first, last) {
  if (first > last) return;
  if (ranges.length && ranges.at(-1)[1] + 1 === first) ranges.at(-1)[1] = last;
  else ranges.push([first,last]);
}

export function recordBatch(batches,count){
  const previous=batches.at(-1);
  if(previous?.count===count)previous.repeats++;
  else batches.push({count,repeats:1});
}

export class RunHistory {
  constructor(config, raster, tolerance, revision, device, openStore = openHistoryStore) {
    this.raster = raster;
    this.tolerance = tolerance;
    this.revision = revision;
    this.device = device;
    this.config = config;
    this.steps = 0;
    this.changes = [];
    this.batches = [];
    this.speed = config.inlet_speed_m_s;
    this.pressure = config.pressure;
    this.pressurePaths = [];
    this.thermalFinal = null;
    this.current = newChunk(1);
    this.openStore = openStore;
    this.store = null;
    this.savedChunks = 0;
    this.savedThrough = 0;
    this.ring = [];
    this.storageMode = 'memory';
    this.storageError = '';
    this.truncated = false;
    this.disposed = false;
    this.pending = Promise.resolve();
  }

  // Awaiting append at rollover bounds outstanding storage writes to one chunk.
  async append(frames, speed, pressure, path, section, thermal=[],momentumNumber=null) {
    if (this.disposed) throw new Error('工况历史已关闭');
    const count = frames.length / FRAME_STRIDE;
    if (!Number.isInteger(count) || count < 1 || count > batchLimit || section.length !== 3 || thermal.length !== (this.config.thermal?columnsFor(this.config).length:0))
      throw new Error('算例返回的时间步数据不完整');
    const speedChanged = Math.fround(this.speed) !== Math.fround(speed);
    if (speedChanged || this.pressure !== pressure) {
      const change = {step:this.steps+1};
      if (speedChanged) change.inlet_speed_m_s = speed;
      if (this.pressure !== pressure) change.pressure = pressure;
      this.changes.push(change);
      this.speed = speed;
      this.pressure = pressure;
    }
    if (this.pressurePaths.at(-1)?.path !== path) this.pressurePaths.push({step:this.steps+1,path});
    recordBatch(this.batches,count);
    const chunk = this.current;
    chunk.metrics.set(frames, chunk.count*FRAME_STRIDE);
    chunk.count += count;
    this.steps += count;
    this.momentumNumber=momentumNumber;
    chunk.sections.push([this.steps,...section,...thermal]);
    if(thermal.length)this.thermalFinal=thermal.slice();
    if (chunk.count < rowsPerChunk) return;
    this.current = newChunk(this.steps+1);
    this.pending = this.pending.then(()=>this.flush(chunk));
    await this.pending;
  }

  async flush(chunk) {
    if (!this.storageError) {
      try {
        if (!this.store) this.store = await this.openStore();
        await this.store.put(this.savedChunks,...serialize(chunk));
        this.savedChunks++;
        this.savedThrough = chunk.first+chunk.count-1;
        this.storageMode = 'opfs';
        return;
      } catch (e) {
        this.storageError = String(e?.message || e || 'OPFS unavailable');
        this.storageMode = 'bounded-memory';
      }
    }
    this.ring.push(chunk);
    if (this.ring.length > retainedChunks) {
      this.ring.shift();
      this.truncated = true;
    }
  }

  replayInputs() {
    return {format:'lightweight-cfd-run-v1',solver_revision:this.revision,case:this.config,
      steps:this.steps,changes:this.changes,batches:this.batches};
  }

  async jsonParts() {
    if (this.disposed) throw new Error('工况历史已关闭');
    // Freeze replay metadata and the tail before yielding. The queue serializes
    // export with chunk publication/disposal, so later steps cannot enter this run.
    const steps = this.steps;
    const tail = serialize(this.current);
    const tailFirst = this.current.first;
    const ports=this.config.inlet==='pressure'?{
      span_length_m:8*this.config.cell_size_m,
      prescribed_pressure_drop_pa:this.config.inlet_pressure_pa-this.config.outlet_pressure_pa,
      final_momentum_transport_number:this.momentumNumber??null,
    }:{};
    const header = JSON.stringify({...this.replayInputs(),...ports,device:this.device,...(this.config.thermal?{final_thermal:this.thermalFinal?thermalSummary(this.thermalFinal,this.config):null,thermal_reference_temperature_k:this.config.thermal.initial_temperature_k}:{}),...(this.config.geometry.type==='voxel_body'?{span_length_m:8*this.config.cell_size_m}:{}),raster:this.raster,divergence_tolerance_s_inv:this.tolerance,
      pressure_paths:this.pressurePaths,time_step_s:this.config.time_step_s,metric_columns:metricColumns,section_columns:this.config.thermal?[...sectionColumns,...columnsFor(this.config)]:sectionColumns});
    const snapshot = this.pending.then(async () => {
      const metrics=[], sections=[], ranges=[];
      const push = ([m,s]) => {
        if (metrics.length) {metrics.push(','); sections.push(',');}
        metrics.push(m); sections.push(s);
      };
      for (let i=0; i<this.savedChunks; i++) push(await this.store.get(i));
      addRange(ranges,1,this.savedThrough);
      for (const chunk of this.ring) {
        push(serialize(chunk));
        addRange(ranges,chunk.first,chunk.first+chunk.count-1);
      }
      if (tailFirst <= steps) {push(tail); addRange(ranges,tailFirst,steps);}
      const storage={mode:this.storageMode,metrics_complete:!this.truncated,sections_complete:!this.truncated,
        covered_steps:ranges, replay_controls_complete:true};
      if (this.storageError) storage.fallback_reason=this.storageError;
      return [header.slice(0,-1),',"history_storage":',JSON.stringify(storage),',"metrics":[',...metrics,'],"sections":[',...sections,']}'];
    });
    // Failed exports remain retryable and do not poison future writes.
    this.pending = snapshot.then(()=>{},()=>{});
    return snapshot;
  }

  async dispose() {
    if (this.disposed) return;
    this.disposed = true;
    await this.pending;
    try { await this.store?.dispose(); }
    finally { this.current=null; this.ring.length=0; }
  }
}

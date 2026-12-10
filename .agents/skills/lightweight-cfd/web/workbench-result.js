import {readWorkbenchRecord} from './workbench-records.js';

const get = id => document.getElementById(id);
const units = {drag_n_per_m:'阻力 (N/m)',lift_n_per_m:'升力 (N/m)',speed_max_m_s:'最大速度 (m/s)',
  divergence_max_s_inv:'最大散度 (s⁻¹)',max_face_speed_m_s:'最大面速度 (m/s)',
  time_s:'物理时间 (s)',step:'接受步数',force_n:'力 (N)'};

// @entry Open retained scalar records without starting the numerical solver.
async function start() {
  const params = new URLSearchParams(location.search);
  const id = params.get('result');
  const record = id ? await readWorkbenchRecord(id) : null;
  if (!record?.blob) throw Error('该本地记录不存在。请在原浏览器打开或重新导入。');
  const data = JSON.parse(await record.blob.text());
  const last = data.metrics?.at(-1);
  const chamber = data.history?.at(-1) ?? data.steady?.final_flow;
  const values = data.metric_columns && Array.isArray(last)
    ? data.metric_columns.map((key,i) => [key,last[i]])
    : Object.entries(chamber ?? {}).filter(([,value]) => typeof value === 'number');
  if (data.steps != null) values.unshift(['step',data.steps]);
  for (const [key,value] of values) {
    const row = get('result-metrics').insertRow();
    row.insertCell().textContent = units[key] ?? key;
    row.insertCell().textContent = Number.isFinite(value) ? Number(value.toPrecision(7)).toString() : '—';
  }
  get('record-title').textContent = record.title;
  get('result-title').textContent = record.title;
  get('result-scope').textContent = '这份存档包含时间步和指标记录。';
  get('provenance').textContent = [record.source,data.solver_revision ?? data.revision,
    new Date(record.created).toLocaleString()].filter(Boolean).join(' · ');
  const replay = get('replay');
  if (record.replay || record.configure) {
    const link = new URL('./',location.href);
    link.searchParams.set('case',record.caseId);
    link.searchParams.set('replay',record.id);
    replay.href = link.href;
    replay.textContent = record.replay ? '按记录重算' : '打开记录工况';
    replay.hidden = false;
  }
  const download = get('download');
  download.onclick = () => {
    const url = URL.createObjectURL(record.blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = record.blob.name ?? 'cfd-run.json';
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url),1000);
  };
  download.hidden = false;
  get('result-summary').hidden = false;
  get('result-status').textContent = '只读 · 已保存指标';
}
start().catch(error => {
  get('result-status').textContent = '读取失败 · '+error.message;
  get('result-status').setAttribute('data-error','');
});

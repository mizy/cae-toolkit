import {pressure_welch_psd} from './pkg/lightweight_cfd.js';

const rate=6400, segment=1024, df=rate/segment;
const firstBin=650/df, lastBin=1050/df;
const el=id=>document.getElementById(id);
function band(trace){
  const psd=pressure_welch_psd(trace,rate,segment).slice(firstBin,lastBin+1);
  const power=psd.reduce((sum,v)=>sum+v,0)*df;
  return {psd,power,level:10*Math.log10(power/(20e-6)**2),peak:(firstBin+psd.indexOf(Math.max(...psd)))*df};
}

// @entry Evaluate held-out synchronous receivers in the experimental microphone plane.
export async function setupMicrophones(plot){
  const response=await fetch('./samples/flow01-6mm-074.f32');
  if(!response.ok)throw Error('麦克风节选读取失败');
  const buffer=await response.arrayBuffer();
  if(buffer.byteLength!==rate*10*4)throw Error('麦克风节选长度不符');
  const raw=new DataView(buffer);
  const channel=i=>Float64Array.from({length:rate},(_,j)=>raw.getFloat32(4*(10*j+i),true));
  const left=channel(1),right=channel(9), rad=Math.PI/180;
  const select=el('mic-angle');
  for(const angle of [40,60,70,80,90,100,110,120])select.add(new Option(angle+'°',angle));
  select.value='90';select.disabled=false;
  function draw(){
    const angle=Number(select.value),measured=channel((angle-40)/10);
    const x=Math.cos(angle*rad)/(2*Math.cos(50*rad)), y=Math.sin(angle*rad)/(2*Math.sin(50*rad));
    const predicted=left.map((v,i)=>x*(v-right[i])+y*(v+right[i]));
    const obs=band(measured),estimate=band(predicted);
    const error=band(predicted.map((v,i)=>v-measured[i]));
    el('mic-level').textContent=obs.level.toFixed(2)+' dB';
    el('mic-delta').textContent=(estimate.level-obs.level).toFixed(2)+' dB';
    el('mic-peak').textContent=obs.peak+' / '+estimate.peak+' Hz';
    el('mic-error').textContent=(100*Math.sqrt(error.power/obs.power)).toFixed(1)+'%';
    el('mic-status').textContent=angle+'° 接收点 · 参考声压 20 µPa';
    const start=rate/2, end=start+128;
    plot('mic-wave',measured.slice(start,end),start/rate,1/rate,'时间 (s)',predicted.slice(start,end));
    plot('mic-spectrum',obs.psd,650,df,'频率 (Hz)',estimate.psd);
  }
  select.addEventListener('change',draw);window.addEventListener('resize',draw);draw();
}

import {downloadJson} from './case-form.js';

const palette=['#64dcc1','#ffb673','#85baff','#d5a7ee','#f4d46e','#adbfc3'];
const color=id=>palette[(id-1)%palette.length];
const number=value=>Number(value.toPrecision(5)).toString();
function node(tag,text,className){
  const el=document.createElement(tag);
  if(text!==undefined)el.textContent=text;
  if(className)el.className=className;
  return el;
}

// Only compare openings that overlap in both directions one-to-one on the same face grid.
export function overlappingPairs(a,b){
  const toB=a.openings.map(()=>new Set()),toA=b.openings.map(()=>new Set());
  a.opening_ids.forEach((left,i)=>{
    const right=b.opening_ids[i];
    if(left && right){toB[left-1].add(right);toA[right-1].add(left);}
  });
  const pairs=[];
  for(const opening of a.openings){
    const candidates=toB[opening.id-1];
    if(candidates.size!==1)continue;
    const [right]=candidates;
    if(toA[right-1].size===1)pairs.push([opening,b.openings[right-1]]);
  }
  return pairs;
}

function draw(canvas,run,index){
  const profile=run.streamwise_sections, stations=profile.stations;
  const [ny,nz]=profile.face_grid_yz,nx=stations.length-1;
  const width=canvas.clientWidth;
  if(width<1)return;
  const h=run.case.cell_size_m, left=8, gap=16, right=8;
  const scale=(width-left-gap-right)/(nx+nz), top=22, bottom=top+scale*ny;
  const height=Math.ceil(bottom+24),dpr=window.devicePixelRatio||1;
  canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);canvas.style.height=height+'px';
  const ctx=canvas.getContext('2d');ctx.scale(dpr,dpr);
  const layer=Math.floor(nz/2);
  const y=j=>top+(ny-1-j)*scale;
  ctx.fillStyle='#10252d';ctx.fillRect(0,0,width,height);
  ctx.fillStyle='#254750';ctx.fillRect(left,top,nx*scale,ny*scale);
  ctx.fillStyle='#7d9194';
  profile.midplane_solid_mask.forEach((solid,i)=>{
    if(solid)ctx.fillRect(left+(i%nx)*scale,y(Math.floor(i/nx)),scale+.2,scale+.2);
  });
  const plane=left+nx*scale+gap;
  const ids=stations[index].opening_ids;
  for(let z=0;z<nz;z++)for(let j=0;j<ny;j++){
    const id=ids[j+ny*z];
    ctx.fillStyle=id?color(id):'#7d9194';
    ctx.fillRect(plane+z*scale,y(j),scale+.2,scale+.2);
  }
  ctx.strokeStyle='#f1f7f5';ctx.lineWidth=2;
  ctx.beginPath();ctx.moveTo(left+index*scale,top);ctx.lineTo(left+index*scale,bottom);ctx.stroke();
  ctx.font='11px system-ui';ctx.fillStyle='#dbe9e6';
  ctx.fillText('纵剖面 · z = '+number((layer+.5)*h)+' m',left,top-6);
  ctx.fillText('截面',plane,top-6);ctx.fillText('x →',left,bottom+16);ctx.fillText('z →',plane,bottom+16);
}

function openingNames(station,ny){
  const labels=station.openings.map(p=>'开口 '+p.id);
  if(labels.length===2){
    const low=[ny,ny],high=[-1,-1];
    station.opening_ids.forEach((id,k)=>{
      if(id){low[id-1]=Math.min(low[id-1],k%ny);high[id-1]=Math.max(high[id-1],k%ny);}
    });
    for(const j of [0,1])if(high[j]<low[1-j]){labels[j]='下开口';labels[1-j]='上开口';}
  }
  return labels;
}

function stationView(run,label){
  const article=node('article');article.append(node('h3',label+' · 第 '+run.steps+' 步 · '+number(run.streamwise_sections.time_s)+' s'));
  const canvas=node('canvas');canvas.setAttribute('aria-label','风道纵剖面与当前截面的开口');
  const total=node('p',undefined,'raster');
  const table=node('table',undefined,'comparison-table');
  const headers=table.createTHead().insertRow();
  ['开口','面积 (m²)','净流量 (m³/s)','逆向量 (m³/s)','正向占比'].forEach(t=>headers.append(node('th',t)));
  const body=table.createTBody();
  article.append(canvas,total,table);
  const footprint=node('p',undefined,'raster');article.append(footprint);
  function update(index){
    const profile=run.streamwise_sections,s=profile.stations[index];
    total.textContent='x = '+number(s.x_m)+' m · 总净流量 '+number(s.net_flow_m3_s)+' m³/s';
    body.replaceChildren();
    const names=openingNames(s,profile.face_grid_yz[0]);
    for(const p of s.openings){
      const row=body.insertRow();
      const id=row.insertCell();id.textContent=names[p.id-1];id.style.borderLeft='4px solid '+color(p.id);
      for(const text of [number(p.area_m2),number(p.net_flow_m3_s),number(p.reverse_flow_m3_s),
        p.forward_fraction===null?'—':(100*p.forward_fraction).toFixed(2)+'%']){
        row.insertCell().textContent=text;
      }
    }
    footprint.textContent='全域各截面相对入口的最大净流量差 '+number(profile.max_abs_net_minus_inlet_m3_s)+' m³/s';
    draw(canvas,run,index);
  }
  return {article,update,canvas};
}

// @entry Render a frozen accepted-state measurement. Moving the cursor only reads this snapshot.
export function showSectionProfiles(container,runs,labels){
  container.replaceChildren();container.hidden=false;
  container.append(node('h2','沿程分流'));
  if(runs.length===2 && runs[0].case.cell_size_m!==runs[1].case.cell_size_m){
    container.append(node('p','两组网格间距不同，可分别按物理位置查看。'));
    for(let i=0;i<2;i++){const group=node('div');container.append(group);showSectionProfiles(group,[runs[i]],[labels[i]]);}
    return;
  }
  const slider=node('input');slider.type='range';slider.min=0;
  const profile=runs[0].streamwise_sections;
  slider.max=profile.stations.length-1;
  slider.value=profile.suggested_face_x;
  if(runs.length===2 && profile.stations[slider.value].openings.length<2)
    slider.value=runs[1].streamwise_sections.suggested_face_x;
  const label=node('label','截面位置 ');label.append(slider);
  const output=node('output');const control=node('div',undefined,'slice-control');control.append(label,output);
  if(runs.length===1){
    const save=node('button','保存截面记录');save.type='button';
    save.onclick=()=>downloadJson('flow-sections-step-'+runs[0].steps+'.json',[JSON.stringify(runs[0])]);
    control.append(save);
  }
  const group=node('div',undefined,runs.length===2?'fields':'section-single');
  const views=runs.map((run,i)=>stationView(run,labels[i]));
  group.append(...views.map(v=>v.article));
  const delta=node('p');
  delta.className='split-change';
  container.append(control,delta,group,node('p','白线标出测量面。相邻的开放网格面组成一个开口，正向占比按 +x 流量计算。','raster'));
  function update(){
    const index=Number(slider.value);
    output.textContent=number(profile.stations[index].x_m)+' m';
    for(const view of views)view.update(index);
    if(runs.length!==2)return;
    const a=profile.stations[index],b=runs[1].streamwise_sections.stations[index];
    const pairs=overlappingPairs(a,b);
    const namesA=openingNames(a,profile.face_grid_yz[0]),namesB=openingNames(b,profile.face_grid_yz[0]);
    const changes=pairs.filter(([p,q])=>p.forward_fraction!==null && q.forward_fraction!==null)
      .map(([p,q])=>(namesA[p.id-1]===namesB[q.id-1]?namesA[p.id-1]:namesA[p.id-1]+' → '+namesB[q.id-1])+' '+
        (100*p.forward_fraction).toFixed(2)+'% → '+(100*q.forward_fraction).toFixed(2)+'%（'+((q.forward_fraction-p.forward_fraction)*100).toLocaleString('zh-CN',{signDisplay:'exceptZero',minimumFractionDigits:2,maximumFractionDigits:2})+' 个百分点）');
    const unmatched=pairs.length!==a.openings.length || pairs.length!==b.openings.length;
    delta.textContent=[changes.length?'正向占比 · '+changes.join('　'):'',
      unmatched?'部分开口未形成一对一重叠，需分别查看。':''].filter(Boolean).join('。');
  }
  slider.oninput=update;update();
  // Redraw for CSS layout changes without retaining detached report data.
  const resize=new ResizeObserver(()=>{
    if(!container.isConnected || !container.contains(slider)){resize.disconnect();return;}
    views.forEach((view,i)=>draw(view.canvas,runs[i],Number(slider.value)));
  });
  resize.observe(group);
}

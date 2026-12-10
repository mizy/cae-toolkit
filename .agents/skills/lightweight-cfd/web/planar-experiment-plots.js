const colors = {text:'#a9c0c9', grid:'#304752', zero:'#698089',
  experiment:'#f4cb84', comparison:'#83dacb'};

export const number = (v, digits = 4) => Number.isFinite(v) ? String(Number(v.toPrecision(digits))) : '—';

function figure(container, title, aspect) {
  const figure = document.createElement('figure');
  const caption = document.createElement('figcaption');
  const viewport = document.createElement('div');
  const canvas = document.createElement('canvas');
  caption.textContent = title;
  canvas.setAttribute('role','img');
  canvas.setAttribute('aria-label',title);
  viewport.className = 'plot-viewport';
  if (aspect) viewport.style.setProperty('--aspect',aspect);
  viewport.append(canvas);
  figure.append(caption, viewport);
  container.append(figure);
  return canvas;
}

function size(canvas) {
  const box = canvas.getBoundingClientRect();
  const scale = Math.min(devicePixelRatio,2);
  canvas.width = Math.max(1,Math.round(box.width*scale));
  canvas.height = Math.max(1,Math.round(box.height*scale));
  const ctx = canvas.getContext('2d');
  ctx.scale(scale,scale);
  return [ctx,box.width,box.height];
}

function drawCurve(canvas, series, config) {
  const [ctx,w,h] = size(canvas);
  if (w < 150 || h < 95) return;
  const left = 47, top = 23, right = w - 16, bottom = h - 37;
  const xs = [...series.experiment,...(series.comparison ?? [])].map(p=>p[0]);
  const ys = [...series.experiment,...(series.comparison ?? [])].map(p=>p[1]);
  const range = values => {
    const lo = Math.min(...values), hi = Math.max(...values);
    const pad = .05 * (hi - lo || 1);
    return [lo - pad, hi + pad];
  };
  const [xmin,xmax] = config.xlim ?? range(xs);
  const [ymin,ymax] = config.ylim ?? range(ys);
  const xp = x=>left+(right-left)*(x-xmin)/(xmax-xmin);
  const yp = y=>bottom-(bottom-top)*(y-ymin)/(ymax-ymin);
  const line = (ax,ay,bx,by) => {
    ctx.beginPath(); ctx.moveTo(ax,ay); ctx.lineTo(bx,by); ctx.stroke();
  };
  ctx.font = '11px system-ui';
  ctx.fillStyle = colors.text;
  ctx.textAlign = 'left';
  ctx.fillText(config.y,3,14);
  ctx.textAlign = 'center';
  ctx.fillText(config.x,(left+right)/2,h-6);
  for (let i=0;i<=4;i++) {
    const x = xmin+(xmax-xmin)*i/4, y = ymin+(ymax-ymin)*i/4;
    ctx.strokeStyle = colors.grid;
    line(xp(x),top,xp(x),bottom);
    line(left,yp(y),right,yp(y));
    ctx.textAlign = 'center';
    ctx.fillText(number(x,3),xp(x),bottom+15);
    ctx.textAlign = 'right';
    ctx.fillText(number(y,3),left-5,yp(y)+4);
  }
  ctx.save();
  ctx.beginPath(); ctx.rect(left,top,right-left,bottom-top); ctx.clip();
  if (config.reverseFlow && xmin < 0) {
    ctx.fillStyle = '#639fe417';
    ctx.fillRect(left, top, xp(0) - left, bottom - top);
    ctx.fillStyle = '#b9d5f4';
    ctx.textAlign = 'center';
    ctx.fillText('回流', (left + xp(0)) / 2, top + 14);
  }
  ctx.strokeStyle = colors.zero;
  if (xmin < 0 && xmax > 0) line(xp(0),top,xp(0),bottom);
  if (ymin < 0 && ymax > 0) line(left,yp(0),right,yp(0));
  if (series.comparison?.length) {
    ctx.strokeStyle = colors.comparison;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let started = false;
    for (const [x,y] of series.comparison) {
      if (!Number.isFinite(y) || !Number.isFinite(x)) { started = false; continue; }
      if (started) ctx.lineTo(xp(x),yp(y));
      else {ctx.moveTo(xp(x),yp(y)); started = true;}
    }
    ctx.stroke();
  }
  ctx.fillStyle = ctx.strokeStyle = colors.experiment;
  ctx.lineWidth = 1;
  series.experiment.forEach(([x,y],i)=>{
    if (series.uncertainty) line(xp(x),yp(y-series.uncertainty[i]),xp(x),yp(y+series.uncertainty[i]));
    ctx.beginPath(); ctx.arc(xp(x),yp(y),2.6,0,2*Math.PI); ctx.fill();
  });
  ctx.restore();
}

export function curve(container,title,series,config) {
  const canvas = figure(container,title);
  if (config.detail) {
    const detail = document.createElement('p');
    detail.className = 'profile-error';
    detail.textContent = config.detail;
    canvas.closest('figure').append(detail);
  }
  // Read the size after the other panels have been inserted into the grid.
  requestAnimationFrame(()=>{if (canvas.isConnected) drawCurve(canvas,series,config);});
}

const fieldPointers = new WeakMap();

function watchFieldPointer(container) {
  if (fieldPointers.has(container)) return fieldPointers.get(container);
  const pointer = {position:null, dismiss:null};
  fieldPointers.set(container,pointer);
  // The container stays mounted while playback replaces the individual canvases.
  container.addEventListener('pointermove',event=>{
    if (event.pointerType !== 'touch') {
      const {clientX,clientY,pointerType} = event;
      pointer.position = {clientX,clientY,pointerType};
    }
  },{capture:true});
  container.addEventListener('pointerleave',()=>{ pointer.position = null; });
  window.addEventListener('scroll',()=>{
    pointer.position = null;
    pointer.dismiss?.();
  },{capture:true,passive:true});
  return pointer;
}

export function field(container,title,settings) {
  const {x,y,aspect}=settings;
  const canvas = figure(container,title,aspect ?? (x.at(-1)-x[0])/Math.abs(y.at(-1)-y[0]));
  const pointer = settings.pointDetails ? watchFieldPointer(container) : null;
  requestAnimationFrame(()=>{if (canvas.isConnected) drawField(canvas,settings,pointer);});
}

function installPointTooltipStyle() {
  if (document.getElementById('field-point-tooltip-style')) return;
  const style = document.createElement('style');
  style.id = 'field-point-tooltip-style';
  // Ship the overlay styles with the interaction so an older stylesheet cannot leave inline text.
  style.textContent = `
    .plot-tooltip, .plot-hover-marker { pointer-events: none; }
    .plot-tooltip[hidden], .plot-hover-marker[hidden] { display: none !important; }
    .plot-tooltip {
      position: fixed; inset: auto; z-index: 70; margin: 0; overflow: visible; box-sizing: border-box;
      width: max-content; max-width: min(calc(100vw - 16px), 260px); padding: 8px 11px;
      border: 1px solid var(--wb-line, #4c6674); border-radius: 8px;
      background: var(--wb-panel, #192933); color: var(--wb-text, #e3eef0);
      box-shadow: 0 5px 18px #090d1b55;
      font: 12px/1.4 system-ui, sans-serif; font-variant-numeric: tabular-nums;
    }
    .plot-tooltip::before {
      content: ''; position: absolute; width: 7px; height: 7px;
      background: inherit; border: inherit; transform: rotate(45deg);
    }
    .plot-tooltip[data-side="right"]::before { left: -5px; top: calc(var(--arrow-offset) - 4px); border-width: 0 0 1px 1px; }
    .plot-tooltip[data-side="left"]::before { right: -5px; top: calc(var(--arrow-offset) - 4px); border-width: 1px 1px 0 0; }
    .plot-tooltip[data-side="below"]::before { top: -5px; left: calc(var(--arrow-offset) - 4px); border-width: 1px 0 0 1px; }
    .plot-tooltip[data-side="above"]::before { bottom: -5px; left: calc(var(--arrow-offset) - 4px); border-width: 0 1px 1px 0; }
    .plot-tooltip strong { display: block; font-weight: 650; }
    .plot-tooltip dl { display: grid; grid-template-columns: auto auto; gap: 4px 14px; margin: 6px 0 0; }
    .plot-tooltip dd { margin: 0; text-align: right; white-space: nowrap; }
    .plot-tooltip dt, .plot-tooltip small { color: var(--wb-muted, #b2c5cd); }
    .plot-tooltip dt::before {
      content: ''; display: inline-block; width: 6px; height: 6px; border-radius: 50%;
      margin-inline-end: 6px; vertical-align: 1px;
    }
    .plot-tooltip dt:first-child::before { background: var(--wb-warning, #f4cb84); }
    .plot-tooltip dt:nth-child(3)::before { background: var(--wb-blue, #83dacb); }
    .plot-tooltip dt:last-of-type::before { background: currentColor; }
    .plot-tooltip dl > :nth-last-child(-n+2) {
      border-top: 1px solid var(--wb-line, #4c6674); padding-top: 4px;
      color: var(--wb-rose, #f4cb84); font-weight: 650;
    }
    .plot-tooltip small { display: block; margin-top: 5px; font-size: 10px; }
    .plot-hover-marker {
      position: absolute; z-index: 1; width: 12px; height: 12px; box-sizing: border-box;
      border: 2px solid #e9eef6; border-radius: 50%; box-shadow: 0 0 0 1px #1b202d;
      transform: translate(-50%,-50%);
    }`;
  document.head.append(style);
}

function placePointTooltip(tooltip, x, y) {
  const {width,height} = tooltip.getBoundingClientRect();
  const {clientWidth,clientHeight} = document.documentElement;
  const gutter = 8, gap = 12;
  const right = clientWidth - gutter, bottom = clientHeight - gutter;
  let side, left, top;
  if (x + gap + width <= right) {
    side = 'right'; left = x + gap; top = y - height / 2;
  } else if (x - gap - width >= gutter) {
    side = 'left'; left = x - gap - width; top = y - height / 2;
  } else {
    side = y + gap + height <= bottom ? 'below' : 'above';
    left = x - width / 2;
    top = side === 'below' ? y + gap : y - gap - height;
  }
  const clamp = (value,min,max) => Math.max(min,Math.min(value,max));
  left = clamp(left,gutter,right-width);
  top = clamp(top,gutter,bottom-height);
  const verticalArrow = side === 'left' || side === 'right';
  const offset = verticalArrow ? clamp(y-top,10,height-10) : clamp(x-left,10,width-10);
  tooltip.dataset.side = side;
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
  tooltip.style.setProperty('--arrow-offset',`${offset}px`);
}

function inspectPoints(canvas, marks, details, select, pointer) {
  if (!marks.length) return;
  installPointTooltipStyle();
  const viewport = canvas.parentElement;
  const tooltip = document.createElement('div');
  const marker = document.createElement('span');
  tooltip.className = 'plot-tooltip';
  tooltip.setAttribute('role','tooltip');
  if (typeof tooltip.showPopover === 'function') tooltip.popover = 'manual';
  marker.className = 'plot-hover-marker';
  marker.setAttribute('aria-hidden','true');
  tooltip.hidden = marker.hidden = true;
  viewport.append(marker,tooltip);
  let active;
  let index = 0;
  canvas.tabIndex = 0;
  canvas.setAttribute('aria-description','悬停或点按测点查看读数。聚焦后用方向键浏览。');

  function dismiss() {
    active = null;
    if (tooltip.isConnected && !tooltip.hidden) tooltip.hidePopover?.();
    tooltip.hidden = marker.hidden = true;
    if (pointer.dismiss === dismiss) pointer.dismiss = null;
  }

  function show(mark) {
    if (!mark) { dismiss(); return; }
    if (mark === active) return;
    if (pointer.dismiss !== dismiss) pointer.dismiss?.();
    pointer.dismiss = dismiss;
    active = mark;
    const {title, rows, note} = details(mark.point);
    const heading = document.createElement('strong');
    const data = document.createElement('dl');
    heading.textContent = title;
    for (const [label,value] of rows) {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = label;
      dd.textContent = value;
      data.append(dt,dd);
    }
    tooltip.replaceChildren(heading,data);
    if (note) {
      const hint = document.createElement('small');
      hint.textContent = note;
      tooltip.append(hint);
    }
    marker.style.left = mark.x + 'px';
    marker.style.top = mark.y + 'px';
    if (tooltip.hidden) {
      tooltip.hidden = marker.hidden = false;
      tooltip.showPopover?.();
    }
    const rect = canvas.getBoundingClientRect();
    placePointTooltip(tooltip,rect.left+mark.x,rect.top+mark.y);
  }

  function nearest(event) {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left, y = event.clientY - rect.top;
    let match, radius = event.pointerType === 'touch' ? 18 : 10;
    for (const mark of marks) {
      const distance = Math.hypot(x-mark.x,y-mark.y);
      if (distance < radius) {
        match = mark;
        radius = distance;
      }
    }
    return match;
  }

  canvas.onpointermove = event => { if (event.pointerType !== 'touch') show(nearest(event)); };
  canvas.onpointerleave = event => { if (event.pointerType !== 'touch') show(); };
  canvas.onblur = () => show();
  canvas.onclick = event => {
    const mark = nearest(event);
    show(mark);
    select?.(mark?.point);
  };
  canvas.onkeydown = event => {
    if (event.key === 'Escape' && active) {
      event.preventDefault();
      pointer.position = null;
      show();
      return;
    }
    const direction = {ArrowUp:1,ArrowRight:1,ArrowDown:-1,ArrowLeft:-1}[event.key];
    if (!direction) return;
    event.preventDefault();
    index = active ? (marks.indexOf(active)+direction+marks.length)%marks.length : index;
    show(marks[index]);
    select?.(active.point);
  };
  const position = pointer.position;
  if (position && document.elementFromPoint(position.clientX,position.clientY) === canvas) {
    show(nearest(position));
  }
}

function drawField(canvas,{values,x=[],y=[],edges,low,high,solid,stations=[],probe,
  bounds,axis,points=[],pointProbe,pointDetails},pointer) {
  const [ctx,w,h] = size(canvas);
  if (w < 64 || h < 70) return;
  const [x0,x1,y0,y1] = bounds ?? [x[0],x.at(-1),Math.min(y[0],y.at(-1)),Math.max(y[0],y.at(-1))];
  const left=axis?33:0, right=w-(axis?10:0), top=axis?28:0, bottom=h-(axis?35:0);
  const placeX = v=>left+(v-x0)/(x1-x0)*(right-left);
  const placeY = v=>top+(y1-v)/(y1-y0)*(bottom-top);
  const [binsX,binsY] = values ? edges ?? [cellEdges(x),cellEdges(y)] : [[],[]];
  const palette = Array.from({length:101},(_,i)=>{
    const f = (i-50)/50;
    const from = [26,42,53], to = f < 0 ? [101,179,252] : [253,172,115];
    return `rgb(${to.map((c,j)=>Math.round(from[j]+(c-from[j])*Math.abs(f))).join(',')})`;
  });
  const color = value=>{
    const t = value < 0 ? .5-.5*value/low : .5+.5*value/high;
    return palette[Math.max(0,Math.min(100,Math.round(t*100)))];
  };
  ctx.fillStyle = '#0b1720'; ctx.fillRect(left,top,right-left,bottom-top);
  ctx.save();
  ctx.beginPath(); ctx.rect(left,top,right-left,bottom-top); ctx.clip();
  if (values) for (let j=0;j<y.length;j++) for (let i=0;i<x.length;i++) {
    const value = values[j*x.length+i];
    if (!Number.isFinite(value)) continue;
    ctx.fillStyle = color(value);
    const a = Math.floor(placeX(binsX[i])), b = Math.ceil(placeX(binsX[i+1]));
    const c = placeY(binsY[j]), d = placeY(binsY[j+1]);
    ctx.fillRect(a,Math.floor(Math.min(c,d)),b-a,Math.ceil(Math.max(c,d))-Math.floor(Math.min(c,d)));
  }
  if (solid) {
    ctx.fillStyle = '#687983';
    ctx.beginPath();
    solid.forEach(([x,y],i)=>{ if(i===0) ctx.moveTo(placeX(x),placeY(y)); else ctx.lineTo(placeX(x),placeY(y)); });
    ctx.fill();
  }
  ctx.setLineDash([3, 3]);
  ctx.strokeStyle='#a4b8bf85';
  for (const [pos] of stations) {
    const px=placeX(pos);
    ctx.beginPath(); ctx.moveTo(px,top); ctx.lineTo(px,bottom); ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.restore();
  const marks = [];
  for (const point of points) {
    const [px,py] = [placeX(point.x),placeY(point.y)];
    if (!Number.isFinite(point.value)||px<left||px>right||py<top-.1||py>bottom+.1) continue;
    ctx.fillStyle=color(point.value);
    ctx.strokeStyle='#dae4e4';
    ctx.lineWidth=.65;
    ctx.beginPath(); ctx.arc(px,py,point.radius ?? 2.6,0,2*Math.PI); ctx.fill(); ctx.stroke();
    marks.push({x:px,y:py,point});
  }
  if (axis) {
    ctx.strokeStyle=colors.grid;
    ctx.lineWidth=1;
    ctx.strokeRect(left,top,right-left,bottom-top);
    ctx.font='11px system-ui';
    ctx.fillStyle=colors.text;
    ctx.textAlign='right';
    for (const v of [y0,(y0+y1)/2,y1]) ctx.fillText(number(v,3),left-5,placeY(v)+3);
    ctx.textAlign='left';
    ctx.fillText(axis.y,4,14);
    ctx.textAlign='center';
    ctx.fillText(axis.x,(left+right)/2,h-6);
    ctx.fillText(number(x0,3),left,bottom+15);
    ctx.fillText(number(x1,3),right-1,bottom+15);
    if (stations.length) {
      ctx.fillStyle=colors.experiment;
      for (const [pos,label] of stations) ctx.fillText(label,placeX(pos),16);
    } else ctx.fillText(number((x0+x1)/2,3),(left+right)/2,bottom+15);
  }
  if (pointDetails) inspectPoints(canvas,marks,pointDetails,pointProbe,pointer);
  else if (probe) {
    installPointTooltipStyle();
    const tooltip=document.createElement('div');
    tooltip.className='plot-tooltip';
    tooltip.setAttribute('role','tooltip');
    tooltip.hidden=true;
    if (typeof tooltip.showPopover==='function') tooltip.popover='manual';
    canvas.parentElement.append(tooltip);
    canvas.setAttribute('aria-description','悬停或点按图面查看坐标和场量。');
    const inspect=event=>{
      const rect = canvas.getBoundingClientRect();
      const px=event.clientX-rect.left, py=event.clientY-rect.top;
      const actualX = x0+(x1-x0)*(px-left)/(right-left);
      const actualY = y1-(y1-y0)*(py-top)/(bottom-top);
      if (px<left||px>right||py<top||py>bottom) {
        if (tooltip.isConnected) tooltip.hidePopover?.();
        tooltip.hidden=true;
        return;
      }
      const nearest = (axis,value)=>axis.reduce((best,n,i)=>Math.abs(n-value)<Math.abs(axis[best]-value)?i:best,0);
      const i=nearest(x,actualX), j=nearest(y,actualY);
      probe(j*x.length+i,x[i],y[j]);
      const readout=document.getElementById('probe');
      tooltip.textContent=readout?.textContent ?? '';
      tooltip.hidden=false;
      tooltip.showPopover?.();
      placePointTooltip(tooltip,event.clientX,event.clientY);
    };
    canvas.onpointermove=event=>{ if (event.pointerType!=='touch') inspect(event); };
    canvas.onclick=inspect;
    canvas.onpointerleave=()=>{
      if (tooltip.isConnected) tooltip.hidePopover?.();
      tooltip.hidden=true;
    };
  }
}

function cellEdges(centers) {
  return [centers[0], ...centers.slice(1).map((v,i)=>(v+centers[i])/2),centers.at(-1)];
}

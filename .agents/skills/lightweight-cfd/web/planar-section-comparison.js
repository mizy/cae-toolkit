const colors = {
  text:'#b7bfd2',
  grid:'#364258',
  zero:'#8797b3',
  experiment:'#e9c590',
  computed:'#adc8f5',
  positive:'#98c9cf',
  negative:'#e2b2cf',
};

const sectionStates = new WeakMap();
const number = (value, digits = 3) => Number.isFinite(value) ? value.toFixed(digits) : '—';

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function canvasSize(canvas) {
  const rect = canvas.getBoundingClientRect();
  const scale = Math.min(devicePixelRatio,2);
  canvas.width = Math.max(1,Math.round(rect.width*scale));
  canvas.height = Math.max(1,Math.round(rect.height*scale));
  const context = canvas.getContext('2d');
  context.scale(scale,scale);
  context.font = '11px system-ui, sans-serif';
  return {context,width:rect.width,height:rect.height};
}

function line(context,x1,y1,x2,y2) {
  context.beginPath();
  context.moveTo(x1,y1);
  context.lineTo(x2,y2);
  context.stroke();
}

function dot(context,x,y,radius) {
  context.beginPath();
  context.arc(x,y,radius,0,2*Math.PI);
  context.fill();
}

function difference(point, factor) {
  return Number.isFinite(point.predicted) ? (point.predicted-point.observed)*factor : NaN;
}

function nearestPoint(points, coordinate) {
  return points.reduce((nearest,point)=>
    !nearest || Math.abs(point.coordinate-coordinate)<Math.abs(nearest.coordinate-coordinate) ? point : nearest,
  undefined);
}

function strongestPoint(points,factor) {
  const paired = points.filter(point=>Number.isFinite(point.predicted));
  return paired.reduce((strongest,point)=>
    !strongest || Math.abs(difference(point,factor))>Math.abs(difference(strongest,factor)) ? point : strongest,
  undefined) ?? points[0];
}

function representativePoint(points,factor) {
  const reverse = points
    .filter(point=>Number.isFinite(point.predicted)&&point.observed<0)
    .reduce((strongest,point)=>!strongest||point.observed<strongest.observed ? point : strongest,undefined);
  return reverse ?? strongestPoint(points,factor);
}

function drawLocator(canvas,options,selected) {
  const {context,width,height} = canvasSize(canvas);
  if (width < 80 || height < 40) return;
  const [domainMin,domainMax] = options.domain;
  const left = 30, right = width-18, baseline = height-22, top = 12;
  const x = value => left+(value-domainMin)/(domainMax-domainMin)*(right-left);
  context.fillStyle = '#283346';
  context.fillRect(left,baseline-8,right-left,8);
  context.strokeStyle = colors.grid;
  line(context,left,baseline,right,baseline);
  if (options.geometry?.length) {
    const [heightMin,heightMax] = options.locatorHeightDomain ?? [0,1];
    context.fillStyle = '#465166';
    context.beginPath();
    options.geometry.forEach(([pointX,pointY],index)=>{
      const px = x(pointX);
      const py = baseline-(pointY-heightMin)/(heightMax-heightMin)*(baseline-top-8);
      if (index) context.lineTo(px,py);
      else context.moveTo(px,py);
    });
    context.closePath();
    context.fill();
  }
  context.fillStyle = colors.text;
  context.textAlign = 'left';
  context.fillText('来流 →',12,14);
  options.stations.forEach((station,index)=>{
    const px = x(station.x);
    const active = index===selected;
    context.strokeStyle = active ? colors.computed : colors.grid;
    context.lineWidth = active ? 1.5 : 1;
    context.setLineDash([3,3]);
    line(context,px,top+11,px,baseline);
    context.setLineDash([]);
    context.fillStyle = active ? colors.computed : colors.text;
    context.textAlign = 'center';
    context.fillText(station.shortLabel,px,top+6);
    dot(context,px,top+13,active ? 3.4 : 2.6);
  });
}

function drawProfile(canvas,options,station,active) {
  const {context,width,height} = canvasSize(canvas);
  if (width < 90 || height < 80) return;
  const left = 31, right = width-10, top = 10, bottom = height-27;
  const [valueMin,valueMax] = options.valueDomain;
  const [heightMin,heightMax] = options.heightDomain;
  const x = value => left+(value-valueMin)/(valueMax-valueMin)*(right-left);
  const y = value => bottom-(value-heightMin)/(heightMax-heightMin)*(bottom-top);
  context.fillStyle = '#1d2535';
  context.fillRect(left,top,right-left,bottom-top);
  if (valueMin<0) {
    context.fillStyle = '#293c59';
    context.fillRect(left,top,x(0)-left,bottom-top);
  }
  context.textAlign = 'right';
  context.fillStyle = colors.text;
  for (let index=0;index<=4;index++) {
    const heightValue = heightMin+(heightMax-heightMin)*index/4;
    context.strokeStyle = colors.grid;
    line(context,left,y(heightValue),right,y(heightValue));
    context.fillText(options.formatAxisHeight(heightValue),left-4,y(heightValue)+3);
  }
  context.textAlign = 'center';
  for (let index=0;index<=3;index++) {
    const value = valueMin+(valueMax-valueMin)*index/3;
    context.strokeStyle = Math.abs(value)<1e-12 ? colors.zero : colors.grid;
    line(context,x(value),top,x(value),bottom);
    context.fillText(number(value,2),x(value),height-11);
  }
  context.save();
  context.beginPath();
  context.rect(left,top,right-left,bottom-top);
  context.clip();
  if (active) {
    context.strokeStyle = colors.zero;
    context.setLineDash([3,3]);
    line(context,left,y(active.coordinate),right,y(active.coordinate));
    context.setLineDash([]);
  }
  if (station.profile.length) {
    context.strokeStyle = colors.computed;
    context.lineWidth = 1.7;
    context.beginPath();
    let started = false;
    for (const [value,coordinate] of station.profile) {
      if (!Number.isFinite(value)||!Number.isFinite(coordinate)) {
        started = false;
        continue;
      }
      if (started) context.lineTo(x(value),y(coordinate));
      else {
        context.moveTo(x(value),y(coordinate));
        started = true;
      }
    }
    context.stroke();
  }
  context.fillStyle = colors.experiment;
  for (const point of station.points) {
    dot(context,x(point.observed),y(point.coordinate),point===active ? 4.6 : 2.7);
  }
  if (active&&Number.isFinite(active.predicted)) {
    context.fillStyle = colors.computed;
    dot(context,x(active.predicted),y(active.coordinate),4.1);
  }
  context.restore();
}

function drawDifference(canvas,options,station,active) {
  const {context,width,height} = canvasSize(canvas);
  if (width < 70 || height < 80) return;
  const left = 9, right = width-10, top = 10, bottom = height-27;
  const limit = options.differenceLimit;
  const [heightMin,heightMax] = options.heightDomain;
  const x = value => left+(value+limit)/(2*limit)*(right-left);
  const y = value => bottom-(value-heightMin)/(heightMax-heightMin)*(bottom-top);
  context.fillStyle = '#1d2535';
  context.fillRect(left,top,right-left,bottom-top);
  context.textAlign = 'right';
  context.fillStyle = colors.text;
  for (let index=0;index<=4;index++) {
    const heightValue = heightMin+(heightMax-heightMin)*index/4;
    context.strokeStyle = colors.grid;
    line(context,left,y(heightValue),right,y(heightValue));
  }
  context.textAlign = 'center';
  for (const value of [-limit,0,limit]) {
    context.strokeStyle = value===0 ? colors.zero : colors.grid;
    line(context,x(value),top,x(value),bottom);
    context.fillText(value>0?`+${number(value,0)}`:number(value,0),x(value),height-11);
  }
  if (active) {
    context.strokeStyle = colors.zero;
    context.setLineDash([3,3]);
    line(context,left,y(active.coordinate),right,y(active.coordinate));
    context.setLineDash([]);
  }
  for (const point of station.points) {
    const gap = difference(point,options.differenceFactor);
    if (!Number.isFinite(gap)) continue;
    context.strokeStyle = context.fillStyle = gap<0 ? colors.negative : colors.positive;
    context.lineWidth = point===active ? 2.2 : 1.1;
    line(context,x(0),y(point.coordinate),x(gap),y(point.coordinate));
    dot(context,x(gap),y(point.coordinate),point===active ? 4.1 : 2.2);
  }
}

function pointReading(point,options) {
  const reading = element('div','section-reading');
  reading.append(
    element('span','section-reading-position',`${options.heightLabel} ${options.formatHeight(point.coordinate)}`),
    element('span','',`${options.experiment} ${options.formatValue(point.observed)}`),
  );
  if (Number.isFinite(point.predicted)) {
    reading.append(
      element('span','',`${options.model} ${options.formatValue(point.predicted)}`),
      element('strong','',`差 ${difference(point,options.differenceFactor)>0?'+':''}${number(difference(point,options.differenceFactor),1)}% ${options.differenceBase}`),
    );
  } else {
    reading.append(element('span','','此处无计算配对'));
  }
  return reading;
}

function stationRmse(station,options) {
  const gaps = station.points.map(point=>difference(point,options.differenceFactor)).filter(Number.isFinite);
  return gaps.length ? Math.sqrt(gaps.reduce((sum,gap)=>sum+gap*gap,0)/gaps.length) : NaN;
}

function placeChartTooltip(tooltip,x,y) {
  const {width,height}=tooltip.getBoundingClientRect();
  const gutter=8, gap=12;
  const right=document.documentElement.clientWidth-gutter;
  const bottom=document.documentElement.clientHeight-gutter;
  let side,left,top;
  if (x+gap+width<=right) {
    side='right'; left=x+gap; top=y-height/2;
  } else if (x-gap-width>=gutter) {
    side='left'; left=x-gap-width; top=y-height/2;
  } else if (y+gap+height<=bottom) {
    side='below'; left=x-width/2; top=y+gap;
  } else {
    side='above'; left=x-width/2; top=y-gap-height;
  }
  const clamp=(value,min,max)=>Math.max(min,Math.min(value,max));
  left=clamp(left,gutter,right-width);
  top=clamp(top,gutter,bottom-height);
  const vertical=side==='left'||side==='right';
  const offset=vertical ? clamp(y-top,10,height-10) : clamp(x-left,10,width-10);
  tooltip.dataset.side=side;
  tooltip.style.left=`${left}px`;
  tooltip.style.top=`${top}px`;
  tooltip.style.setProperty('--section-arrow-offset',`${offset}px`);
}

function fillChartTooltip(tooltip,point,options) {
  const heading=element('strong','',`${options.heightLabel} ${options.formatHeight(point.coordinate)}`);
  const rows=element('dl');
  const addRow=(label,value)=>{
    rows.append(element('dt','',label),element('dd','',value));
  };
  addRow(options.experiment,options.formatValue(point.observed));
  addRow(options.model,Number.isFinite(point.predicted)?options.formatValue(point.predicted):'—');
  if (Number.isFinite(point.predicted)) {
    const gap=difference(point,options.differenceFactor);
    addRow('差值',`${gap>0?'+':''}${number(gap,1)}% ${options.differenceBase}`);
  }
  tooltip.replaceChildren(heading,rows);
}

export function sectionComparison(container,input) {
  const options = {
    formatHeight:value=>number(value,2),
    formatAxisHeight:value=>number(value,2),
    formatValue:value=>number(value,3),
    heightLabel:'高度',
    differenceBase:'参考值',
    defaultStation:0,
    ...input,
  };
  const differences = options.stations.flatMap(station=>station.points.map(point=>difference(point,options.differenceFactor)))
    .filter(Number.isFinite);
  const largestDifference = Math.max(1,...differences.map(Math.abs));
  options.differenceLimit ??= Math.ceil(largestDifference/5)*5;
  const state = sectionStates.get(container) ?? {
    coordinates:new Map(),
    selectedStation:options.defaultStation ?? 0,
  };
  sectionStates.set(container,state);
  const stationIndex = Math.max(0,Math.min(options.stations.length-1,state.selectedStation));
  const root = element('section','section-comparison');
  const locatorFigure = element('figure','section-locator');
  const locator = element('canvas');
  locator.setAttribute('role','img');
  locator.setAttribute('aria-label','沿流向的测量截面位置');
  locatorFigure.append(locator);
  const legend = element('div','section-legend');
  legend.innerHTML = '<span class="section-legend-experiment">实验测点</span>'+
    `<span class="section-legend-computed">${options.model} 计算曲线</span>`+
    '<span class="section-legend-reverse">负速度为回流</span>';
  const cards = element('div','section-stations');
  root.append(locatorFigure,legend,cards);
  container.append(root);

  const plots = [];
  options.stations.forEach((station,index)=>{
    const previousCoordinate = state.coordinates.get(station.key);
    let active = Number.isFinite(previousCoordinate) ?
      nearestPoint(station.points,previousCoordinate) : representativePoint(station.points,options.differenceFactor);
    state.coordinates.set(station.key,active.coordinate);
    const article = element('article','section-station');
    const header = element('header');
    const heading = element('h3','',station.label);
    const rms = stationRmse(station,options);
    const score = element('span','',Number.isFinite(rms)?`RMSE ${number(rms,1)}% ${options.differenceBase}`:'仅实测');
    header.append(heading,score);
    const figures = element('div','section-figures');
    const profileFigure = element('figure');
    const differenceFigure = element('figure');
    profileFigure.append(element('figcaption','',`速度剖面 · ${options.valueLabel}`));
    differenceFigure.append(element('figcaption','',`同高度差值 · ${options.model} − ${options.experiment}`));
    const profile = element('canvas','section-chart');
    const gap = element('canvas','section-chart');
    const tooltip = element('div','section-chart-tooltip');
    tooltip.setAttribute('role','tooltip');
    tooltip.hidden=true;
    if (typeof tooltip.showPopover==='function') tooltip.popover='manual';
    profile.tabIndex = gap.tabIndex = 0;
    profile.setAttribute('role','img');
    gap.setAttribute('role','img');
    profile.setAttribute('aria-label',`${station.label} 速度剖面`);
    gap.setAttribute('aria-label',`${station.label} 计算与实验差值`);
    profileFigure.append(profile);
    differenceFigure.append(gap);
    figures.append(profileFigure,differenceFigure);
    let reading = pointReading(active,options);
    article.append(header,figures,reading,tooltip);
    cards.append(article);

    function updateReading() {
      const next = pointReading(active,options);
      reading.replaceWith(next);
      reading = next;
    }

    function draw() {
      drawProfile(profile,options,station,active);
      drawDifference(gap,options,station,active);
      root.querySelectorAll('.section-station').forEach((card,cardIndex)=>{
        card.toggleAttribute('data-selected',cardIndex===state.selectedStation);
      });
      drawLocator(locator,options,state.selectedStation);
    }

    function select(point) {
      if (!point) return;
      active = point;
      state.coordinates.set(station.key,point.coordinate);
      state.selectedStation = index;
      updateReading();
      plots.forEach(drawPlot=>drawPlot());
    }

    function hideTooltip() {
      if (!tooltip.hidden&&tooltip.isConnected) tooltip.hidePopover?.();
      tooltip.hidden=true;
    }

    function showTooltip(point,x,y) {
      if (!point) return;
      fillChartTooltip(tooltip,point,options);
      tooltip.hidden=false;
      tooltip.showPopover?.();
      placeChartTooltip(tooltip,x,y);
    }

    function choose(event) {
      const rect = profile.getBoundingClientRect();
      const chartTop = rect.top+10, chartBottom = rect.bottom-27;
      const pointerY = Math.max(chartTop,Math.min(chartBottom,event.clientY));
      const coordinate = options.heightDomain[1]-
        (pointerY-chartTop)/(chartBottom-chartTop)*(options.heightDomain[1]-options.heightDomain[0]);
      const candidates = event.currentTarget===gap ?
        station.points.filter(point=>Number.isFinite(point.predicted)) : station.points;
      const point=nearestPoint(candidates,coordinate);
      select(point);
      showTooltip(point,event.clientX,event.clientY);
    }

    for (const chart of [profile,gap]) {
      chart.addEventListener('pointermove',event=>{
        if (event.pointerType!=='touch') choose(event);
      });
      chart.addEventListener('click',choose);
      chart.addEventListener('pointerleave',hideTooltip);
      chart.addEventListener('blur',hideTooltip);
      chart.addEventListener('keydown',event=>{
        if (!['ArrowUp','ArrowDown','Home','End'].includes(event.key)) return;
        event.preventDefault();
        const candidates = chart===gap ?
          station.points.filter(point=>Number.isFinite(point.predicted)) : station.points;
        const ordered = [...candidates].sort((a,b)=>a.coordinate-b.coordinate);
        const current = ordered.indexOf(active);
        const next = event.key==='Home' ? 0 : event.key==='End' ? ordered.length-1 :
          Math.max(0,Math.min(ordered.length-1,current+(event.key==='ArrowUp'?1:-1)));
        select(ordered[next]);
        const rect=chart.getBoundingClientRect();
        const point=ordered[next];
        const range=options.heightDomain[1]-options.heightDomain[0];
        const pointY=rect.top+10+(options.heightDomain[1]-point.coordinate)/range*(rect.height-37);
        showTooltip(point,rect.left+rect.width/2,pointY);
      });
    }
    article.addEventListener('pointerenter',()=>{
      state.selectedStation = index;
      plots.forEach(drawPlot=>drawPlot());
    });
    plots.push(draw);
  });

  const draw = () => {
    if (!root.isConnected) {
      resize.disconnect();
      return;
    }
    plots.forEach(drawPlot=>drawPlot());
  };
  const resize = new ResizeObserver(draw);
  resize.observe(root);
  requestAnimationFrame(draw);
  return root;
}

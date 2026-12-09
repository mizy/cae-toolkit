import {CASES,STATUS} from './cases.js';

// Case selector grouped by physics, each option tagged with its validation status.
export function fillCaseSelector(select,currentId) {
  const groups=new Map();
  for(const c of CASES){
    if(!groups.has(c.group)){const g=document.createElement('optgroup');g.label=c.group;groups.set(c.group,g);}
    groups.get(c.group).append(new Option(c.label+' · '+STATUS[c.status],c.id));
  }
  select.replaceChildren(...groups.values());
  select.value=currentId;
}

function statusBadge(def) {
  const badge=document.createElement('span');
  badge.className='case-badge';badge.dataset.status=def.status;
  badge.textContent=STATUS[def.status];badge.title=def.statusNote;
  return badge;
}

// Applies the registry entry to the page chrome. Solver loading stays in volume-workbench.js.
export function applyCaseChrome(def,el,selectView) {
  el('case-title').textContent=def.title;
  el('case-title').append(statusBadge(def));
  document.title=def.title+' · 三维 CFD 工作台';
  el('case-subtitle').textContent=def.subtitle;
  if(def.fixedResolution){
    el('resolution').replaceChildren(new Option(def.fixedResolution,'graded'));
    el('resolution').disabled=true;
  }
  if(def.inlet)Object.assign(el('inlet'),def.inlet);
  if(def.validation!==undefined){el('validation').hidden=false;el('validation').textContent=def.validation;}
  if(def.view)selectView(def.view.axis,def.view.quantity);
}

import assert from 'node:assert/strict';
import {test} from 'node:test';
import {catalogue,catalogueUrl,paneLink,paneUrl,routeAt} from '../web/workbench-cases.js';

const root = new URL('http://127.0.0.1:8741/cfd/');
const manifests = {local:'./_local-mac/manifest.json',cut:'./_cut-preview/manifest.json'};
const entries = catalogue(manifests);

test('the bundled library keeps usable cases independently of checkout-local snapshots', () => {
  const builtin = catalogue();
  assert.equal(new Set(entries.map(c=>c.id)).size,entries.length);
  assert.equal(entries.length,builtin.length+3);
  assert.equal(builtin.some(c=>c.id==='stl-cut'),false);
  assert.equal(builtin.find(c=>c.id==='windsor-sst').status,'未通过');
});

test('legacy flow presets resolve to a shareable case and the original solver pane', () => {
  const selection = routeAt(new URL('?example=heated-block',root),entries);
  assert.equal(catalogueUrl(root,selection).search,'?case=heated-block');
  assert.equal(paneUrl(root,selection).pathname,'/cfd/flow.html');
  assert.equal(paneUrl(root,selection).search,'?example=heated-block');
});

test('one case contains all local refinement variants and round-trips its selection', () => {
  const launch = new URL('volume-preview.html?local-preview=./_local-mac/manifest.json&case=fine',root);
  const selection = paneLink(root,launch,entries);
  assert.equal(catalogueUrl(root,selection).search,'?case=local-refinement&variant=fine');
  assert.equal(paneUrl(root,selection).searchParams.get('case'),'fine');
  assert.equal(paneUrl(root,selection).searchParams.get('workbench'),'refinement');
  assert.equal(routeAt(new URL('?case=local-refinement&variant=windsor',root),entries).extras.size,0);
});

test('the Ahmed pressure comparison uses the existing local solver pane', () => {
  const cases=catalogue({localPressure:'./_pressure/manifest.json'});
  const selection=routeAt(new URL('?case=ahmed-gaussian',root),cases);
  const pane=paneUrl(root,selection);
  assert.equal(pane.pathname,'/cfd/volume-preview.html');
  assert.equal(pane.searchParams.get('local-preview'),'./_pressure/manifest.json');
  assert.equal(catalogueUrl(root,paneLink(root,pane,cases)).search,'?case=ahmed-gaussian');
});

test('tool navigation preserves its selected native record and scroll anchor', () => {
  const selection = paneLink(root,new URL('acoustics.html?volume=ahmed-25#loading',root),entries);
  assert.equal(catalogueUrl(root,selection).href,root.href+'?case=acoustics&volume=ahmed-25#loading');
  assert.equal(paneUrl(root,selection).href,root.href+'acoustics.html?volume=ahmed-25#loading');
  assert.equal(paneLink(root,new URL('./',root),entries),null);
  assert.equal(paneLink(root,new URL('https://example.com/flow.html',root),entries),undefined);
});

test('linked controls retain their legacy view options within the same entry', () => {
  const legacy = paneLink(root,new URL('volume-preview.html?classic',root),entries);
  assert(paneUrl(root,legacy).searchParams.has('classic'));
  const playing = paneLink(root,new URL('vof.html?example=car&play=1',root),entries);
  assert.equal(catalogueUrl(root,playing).search,'?case=vof-car&play=1');
  const steady = paneLink(root,new URL('steady.html?example=slow',root),entries);
  assert.equal(catalogueUrl(root,steady).search,'?case=steady&sample=slow');
  assert.equal(paneUrl(root,steady).search,'?example=slow');
});

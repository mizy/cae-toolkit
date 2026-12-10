// @entry Resolve archive variants into the two stable result choices in the workbench.
export function publishedResult(entry, manifest, order) {
  const {id, name, prediction, referenceName, predictionName = 'AI 预测'} = entry;
  const {reference, variants} = manifest;
  if (!name || !prediction || !predictionName || prediction === reference ||
      !variants.some(variant => variant.id === prediction) ||
      (reference && !referenceName)) {
    throw Error('Invalid published result for ' + id);
  }
  const files = new Map([['ai', prediction]]);
  const selected = [{id: 'ai', name: predictionName}];
  if (reference) {
    files.set('reference', reference);
    selected.push({id: 'reference', name: referenceName});
  }
  return {
    id: 'result-' + id, name, order, detail: manifest.view?.comparison?.scope ??
      (entry.referenceOnly && manifest.detail ? manifest.detail : reference ? `归档流场 · ${referenceName}` : '归档流场'),
    variants: selected, reference: reference ? 'reference' : undefined, files, referenceOnly: entry.referenceOnly,
  };
}

export function buildSceneCases(raw) {
  const groups = new Map();
  for (const [index, descriptor] of (raw.result ?? []).entries()) {
    const id = descriptor.sceneId ?? descriptor.id;
    const group = groups.get(id) ?? {
      id,
      name: descriptor.name,
      order: index,
      modes: {},
    };
    const type = descriptor.view?.times_s?.length > 1 ? 'transient' : 'steady';
    if (group.modes[type]) throw Error('Duplicate case mode: ' + id);
    group.modes[type] = {runtime: 'result', descriptor};
    groups.set(id, group);
  }
  for (const type of ['steady', 'transient']) {
    for (const descriptor of raw[type] ?? []) {
      const linked = descriptor.referenceId && groups.get(descriptor.referenceId);
      const group = linked ?? groups.get(descriptor.id) ?? {
        id: descriptor.id,
        name: descriptor.name,
        order: 1000 + groups.size,
        modes: {},
      };
      if (!linked) groups.set(group.id, group);
      group.id = descriptor.id;
      group.name = descriptor.name;
      group.modes[type] = {
        runtime: type,
        descriptor,
        archive: linked?.modes.steady?.descriptor ?? linked?.modes.transient?.descriptor,
      };
    }
  }
  const result = {steady: [], transient: []};
  for (const group of [...groups.values()].sort((a, b) => a.order - b.order)) {
    for (const type of ['steady', 'transient']) {
      const mode = group.modes[type];
      if (mode) result[type].push({...mode, id: group.id, name: group.name, type});
    }
  }
  return result;
}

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
  const aliases = new Map();
  for (const [index, descriptor] of (raw.result ?? []).entries()) {
    const id = descriptor.sceneId ?? descriptor.id;
    const group = groups.get(id) ?? {
      id,
      name: descriptor.name,
      order: index,
      modes: {},
      aliases: new Set([id]),
    };
    const type = descriptor.view?.times_s?.length > 1 ? 'transient' : 'steady';
    if (group.modes[type]) throw Error('Duplicate case mode: ' + id);
    group.modes[type] = {runtime: 'result', descriptor};
    groups.set(id, group);
    group.aliases.add(descriptor.id);
    aliases.set(descriptor.id, group);
    if (descriptor.liveCase) aliases.set(descriptor.liveCase.id, group);
  }
  const bindings = ['steady', 'transient'].flatMap(type =>
    (raw[type] ?? []).map(descriptor => ({type, descriptor})));
  for (const {type, descriptor} of bindings) {
    if (descriptor.sceneId) continue;
    const linked = aliases.get(descriptor.id) ?? aliases.get(descriptor.referenceId);
    const group = linked ?? groups.get(descriptor.id) ?? {
      id: descriptor.id,
      name: descriptor.name,
      order: 1000 + groups.size,
      modes: {},
      aliases: new Set([descriptor.id]),
    };
    if (!linked) groups.set(group.id, group);
    group.aliases.add(descriptor.id);
    aliases.set(descriptor.id, group);
    if (descriptor.referenceId) aliases.set(descriptor.referenceId, group);
    const archived = group.modes[type]?.descriptor;
    if (archived?.liveCase && !archived.liveOnOpen) continue;
    group.id = descriptor.id;
    group.name = descriptor.name;
    group.modes[type] = {runtime: type, descriptor, archive: archived};
  }
  for (const {type, descriptor} of bindings) {
    if (!descriptor.sceneId) continue;
    const group = groups.get(descriptor.sceneId) ?? aliases.get(descriptor.sceneId);
    if (!group || group.modes[type]) throw Error('Invalid paired case mode: ' + descriptor.id);
    group.aliases.add(descriptor.id);
    group.modes[type] = {runtime: type, descriptor};
  }
  const result = {steady: [], transient: []};
  for (const group of [...groups.values()].sort((a, b) => a.order - b.order)) {
    for (const type of ['steady', 'transient']) {
      const mode = group.modes[type];
      if (mode) result[type].push({...mode, id: group.id, name: group.name, type, aliases: [...group.aliases]});
    }
  }
  return result;
}

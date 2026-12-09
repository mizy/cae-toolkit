// @entry Resolve archive variants into the two stable result choices in the workbench.
export function publishedResult(entry, manifest, order) {
  const {id, name, prediction, referenceName} = entry;
  const {reference, variants} = manifest;
  if (!name || !prediction || prediction === reference ||
      !variants.some(variant => variant.id === prediction) ||
      (reference && !referenceName)) {
    throw Error('Invalid published result for ' + id);
  }
  const files = new Map([['ai', prediction]]);
  const selected = [{id: 'ai', name: 'AI 预测'}];
  if (reference) {
    files.set('reference', reference);
    selected.push({id: 'reference', name: referenceName});
  }
  return {
    id: 'result-' + id, name, order, detail: reference ? `归档流场 · ${referenceName}` : '归档流场',
    variants: selected, reference: reference ? 'reference' : undefined, files,
  };
}

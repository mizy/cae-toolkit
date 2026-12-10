function label(tag, className, value) {
  const element = document.createElement(tag);
  element.className = className;
  element.textContent = value;
  return element;
}

export function caseCard(entry) {
  const card = label('a', 'case-card', '');
  card.href = entry.href;
  card.append(label('span', 'case-name', entry.title), label('span', 'case-description', entry.description));
  if (entry.status) {
    const state = label('span', 'case-state', entry.status);
    if (entry.status === '未通过') state.dataset.failed = '';
    card.append(state);
  }
  return card;
}

// @entry Render the searchable case groups used by both workbenches.
export function renderCaseLibrary(container, empty, entries, search) {
  const query = search.trim().toLowerCase();
  const groups = new Map();
  for (const entry of entries) {
    if (![entry.title, entry.description, entry.group, entry.status, entry.id]
      .filter(Boolean).join(' ').toLowerCase().includes(query)) continue;
    if (!groups.has(entry.group)) {
      const section = label('section', 'case-group', '');
      const grid = label('div', 'case-grid', '');
      section.append(label('h2', '', entry.group), grid);
      groups.set(entry.group, {section, grid});
    }
    groups.get(entry.group).grid.append(caseCard(entry));
  }
  container.replaceChildren(...Array.from(groups.values(), group => group.section));
  container.removeAttribute('aria-busy');
  empty.hidden = groups.size > 0;
}

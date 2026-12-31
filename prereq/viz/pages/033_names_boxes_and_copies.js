/* Lesson 033: replay the nested-list trace; references, rather than printed values, decide what is shared. */
(function () {
  'use strict';
  const C = Viz.colors, index = s => MathX.clamp(Math.round(s.statement), 1, 8);
  function model(s) {
    const k = index(s), original = [[1], [2]], names = { original };
    if (k >= 7) {
      names.independent = original.map(row => row.slice());
      if (k === 8) names.independent[0].push(9);
    } else {
      if (k >= 2) names.alias = original;
      if (k >= 3) names.shallow = original.slice();
      if (k >= 4) names.shallow[0].push(9);
      if (k >= 5) names.shallow.push([3]);
      if (k >= 6) original.push([4]);
    }
    return names;
  }
  const code = s => ['original = [[1], [2]]', 'alias = original',
    s.spelling === 'slice' ? 'shallow = original[:]' : 'shallow = original.copy()',
    'shallow[0].append(9)', 'shallow.append([3])', 'result = original.append([4])',
    'independent = copy.deepcopy(original)', 'independent[0].append(9)'][index(s) - 1];
  const compare = (s, name, equal) => {
    const m = model(s); if (!m[name]) return 'not bound';
    return (equal ? JSON.stringify(m[name]) === JSON.stringify(m.original) : m[name] === m.original) ? 'True' : 'False';
  };
  function enter(api, statement) { api.set({ statement, progress: 0, spelling: 'copy' }); api.animate({ progress: 1 }, 1100, 'inOut'); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { statement: 1, progress: 1, spelling: 'copy' },
    draw(p, s) {
      const k = index(s), m = model(s), t = MathX.clamp(s.progress, 0, 1), b = p.bounds();
      const X = u => b.xmin + u * (b.xmax - b.xmin), Y = v => b.ymin + v * (b.ymax - b.ymin);
      const text = (str, u, v, o) => p.text(str, X(u), Y(v), o);
      const box = (u, v, w, h, col) => p.rect(X(u), Y(v), X(u + w) - X(u), Y(v + h) - Y(v), { color: col, fill: col, fillAlpha: 0.12 });
      const arrow = (u, v, a, z, col, progress = 1) => p.arrow(X(u), Y(v), X(MathX.lerp(u, a, progress)), Y(MathX.lerp(v, z, progress)), { color: col, width: 1.5 });
      p.clear(); text(code(s), 0.06, 0.95, { mono: true, size: 12 });
      const second = m.shallow || m.independent, lower = k === 3 || k === 7 ? MathX.lerp(0.72, 0.27, t) : 0.27;
      const rows = [{ list: m.original, y: 0.72, color: C.blue }];
      if (second) rows.push({ list: second, y: lower, color: C.orange });
      const inner = new Map([[m.original[0], [0.82, C.blue]], [m.original[1], [0.61, C.blue]]]);
      if (k >= 7) { inner.set(second[0], [0.35, C.orange]); inner.set(second[1], [0.14, C.orange]); }
      else { if (k >= 5) inner.set(second[2], [0.14, C.orange]); if (k >= 6) inner.set(m.original[2], [0.38, C.blue]); }
      const names = [['original', 0.81, C.blue, 0.72]];
      if (m.alias) names.push(['alias', 0.57, C.teal, 0.72]);
      if (second) names.push([m.shallow ? 'shallow' : 'independent', 0.22, C.orange, lower]);
      names.forEach(([name, y, col, end]) => {
        text(name, 0.06, y, { color: col, mono: true, size: 12 });
        arrow(0.25, y, 0.37, end, col, k === 2 && name === 'alias' ? t : 1);
      });
      rows.forEach(({ list, y, color }) => list.forEach((item, j) => {
        box(0.37 + j * 0.075, y - 0.045, 0.075, 0.09, color);
        const x = 0.4075 + j * 0.075;
        p.dot(X(x), Y(y), { color, r: 3 });
        arrow(x, y, 0.73, inner.get(item)[0], color, j === 2 && ((k === 5 && list === second) || (k === 6 && list === m.original)) ? t : 1);
      }));
      inner.forEach(([y, color], list) => list.forEach((value, j) => {
        // A new value moves into a cell; the discrete Python statement is already complete in the read-outs.
        const moving = (value === 9 && (k === 4 || k === 8)) || (value === 3 && k === 5) || (value === 4 && k === 6);
        const u = 0.73 + j * 0.10 + (moving ? (1 - t) * 0.05 : 0);
        box(u, y - 0.045, 0.10, 0.09, color);
        text(String(value), u + 0.05, y, { color: moving ? C.yellow : C.text, align: 'center' });
      }));
      if (k === 6) text('result is None', 0.06, 0.07, { color: C.dim, mono: true, size: 12 });
      if (k === 7) text('Fresh original = [[1], [2]]', 0.06, 0.07, { color: C.dim, mono: true, size: 12 });
    },
    readouts: [
      { label: 'after statement: original', value: s => JSON.stringify(model(s).original) },
      { label: 'other list', value: s => { const m = model(s), other = m.independent || m.shallow || m.alias; return other ? JSON.stringify(other) : 'not bound'; } },
      { label: 'alias is original / alias == original', value: s => compare(s, 'alias', false) + ' / ' + compare(s, 'alias', true) },
      { label: 'shallow is original / shallow == original', value: s => compare(s, 'shallow', false) + ' / ' + compare(s, 'shallow', true) },
      { label: 'independent is original / independent == original', value: s => compare(s, 'independent', false) + ' / ' + compare(s, 'independent', true) },
      { label: 'other[0] is original[0]', value: s => { const m = model(s), other = m.independent || m.shallow || m.alias; return other ? (other[0] === m.original[0] ? 'True' : 'False') : 'not bound'; } }
    ],
    steps: [
      { title: 'Names and objects', see: 'Which changes will another name see? The blue name original points to an outer list whose cells point to the inner lists [1] and [2]. Each box is a list; numbers are printed inside cells, and arrows are references.', say: 'a name refers to an object, and a list can refer to other lists.', enter(api) { enter(api, 1); } },
      { title: 'Assignment adds an arrow', see: 'The teal name alias gains an arrow to the same blue outer list. No list was copied: alias is original and alias == original are both True.', say: 'alias and original are two names for the same list.', enter(api) { enter(api, 2); } },
      { title: 'Copy the outer list', see: 'The orange outer list separates from the blue one, but its arrows still reach the same inner lists. shallow is original is False, while shallow == original is True. Choose the slice spelling to see that original[:] makes the same shallow copy.', say: 'a shallow copy has a new outer list and shared inner lists.', enter(api) { enter(api, 3); } },
      { title: 'Mutate a shared inner list', see: 'Appending 9 through shallow changes the shared first inner list to [1, 9]; yellow marks the new entry. Following either outer list reaches that same changed row. original and alias both see the write.', say: 'copying the outer list did not isolate a change to an inner list.', enter(api) { enter(api, 4); } },
      { title: 'Mutate only the copied outer list', see: 'The orange outer list gains a cell and a new inner list [3]. The blue outer list still has only its original cells. The outer lists are now unequal, although their first inner list is still shared.', say: 'appending a row to shallow changes only that outer list.', enter(api) { enter(api, 5); } },
      { title: 'Write through the original name', see: 'original gains the inner list [4]; the teal alias arrow reaches that same changed outer list. The orange list still ends in [3]. The method returns None, so result is None.', say: 'an alias sees outer mutations too, and append returns none.', enter(api) { enter(api, 6); } },
      { title: 'Start the lesson’s deep-copy example', see: 'Start a fresh block with original = [[1], [2]] and the copy module loaded. independent gets a new orange outer list and new orange inner lists. The copies are equal, but no orange list is a blue list.', say: 'a deep copy of these nested numerical lists copies the inner lists too.', enter(api) { enter(api, 7); } },
      { title: 'Follow the arrows before a write', see: 'Appending 9 through independent changes only its orange first row. The blue original remains [[1], [2]], so independent is original and independent == original are now both False. Identity, tested with is, decides sharing; equality, tested with ==, compares the current values.', say: 'equal values do not imply shared objects; follow the references to predict mutation.', enter(api) { enter(api, 8); } }
    ],
    controls: [
      { key: 'statement', label: 'replay statement', min: 1, max: 8, step: 1, change(api) { api.set({ progress: 1 }); api.goto(index(api.state) - 1); } },
      { key: 'spelling', label: 'shallow-copy spelling (statement 3)', type: 'choice', options: [['copy', 'original.copy()'], ['slice', 'original[:]']] }
    ],
    predict: [
      { q: 'Starting from original = [[1], [2]], make shallow = original[:] and run shallow[0].append(9). How many entries does original[0] now contain?', answer: 2, tol: 0.01, digits: 0,
        explain: 'Both outer lists refer to the same first row. Its length is 1 + 1 = 2 after the append.', reveal(api) { api.goto(3); } },
      { q: 'Starting fresh from original = [[1], [2]], deep-copy it and append 9 to independent[0]. How many entries does original[0] now contain?', answer: 1, tol: 0.01, digits: 0,
        explain: 'The copied row is a different object. The original row stays [1], with length 1.', reveal(api) { api.goto(7); } }
    ]
  });
})();

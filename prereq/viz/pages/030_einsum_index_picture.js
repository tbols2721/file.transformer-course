/* Lesson 030: the output letters decide which indices survive. */
(function () {
  'use strict';
  const C = Viz.colors, A = [[1, 2, 3], [4, 5, 6]], B = [[1, 0], [0, 1], [2, -1]];
  const P = [[1, 2], [3, 4]], Q = [[0, 1], [2, 1]], u = [1, 2, 3];
  const examples = {
    mat: { spec: 'ik,kj->ij', names: ['A', 'B'], data: [A, B] },
    outer: { spec: 'i,j->ij', names: ['u', 'v'], data: [u, [4, 5]] },
    sum: { spec: 'ij->j', names: ['M'], data: [P] },
    dot: { spec: 'i,i->', names: ['u', 'w'], data: [u, [1, 0, -1]] },
    pq: { spec: 'ij,jk->ik', names: ['P', 'Q'], data: [P, Q] },
    trans: { spec: 'ij,kj->ik', names: ['P', 'Q'], data: [P, Q] }
  };
  const shape = a => Array.isArray(a[0]) ? [a.length, a[0].length] : [a.length];
  const at = (a, ix) => ix.reduce((v, i) => v[i], a);
  const count = (x, n) => MathX.clamp(Math.round(x), 0, n);
  const tuples = dims => dims.reduce((a, n) => a.flatMap(t => Array.from({ length: n }, (_, i) => t.concat(i))), [[]]);
  // Enumerate the lesson's entry rule, retaining operand addresses for the highlights.
  function calculation(s) {
    const ex = examples[s.mode], [left, output] = ex.spec.split('->'), terms = left.split(','), lengths = {};
    terms.forEach((term, a) => shape(ex.data[a]).forEach((n, k) => { lengths[term[k]] = n; }));
    const summed = Object.keys(lengths).filter(k => !output.includes(k)), dims = [...output].map(k => lengths[k]);
    const entries = tuples(dims).map(index => {
      const fixed = Object.fromEntries([...output].map((k, i) => [k, index[i]]));
      const parts = tuples(summed.map(k => lengths[k])).map(ix => {
        const env = Object.assign({}, fixed, Object.fromEntries(summed.map((k, i) => [k, ix[i]])));
        const cells = terms.map(t => [...t].map(k => env[k])), values = cells.map((c, i) => at(ex.data[i], c));
        return { cells, values, value: values.reduce((a, b) => a * b, 1) };
      });
      return { index, parts, value: parts.reduce((a, p) => a + p.value, 0) };
    });
    const e = count(s.entry, entries.length - 1), entry = entries[e], n = count(s.terms, entry.parts.length);
    return { ex, terms, output, summed, dims, entries, e, entry, n };
  }
  const textNumber = n => String(n).replace(/-/g, '−');
  const shapeText = dims => '(' + dims.join(', ') + (dims.length === 1 ? ',' : '') + ')';
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { mode: 'mat', entry: 0, terms: 0, show: false },
    draw(p, s) {
      const d = calculation(s), b = p.bounds(), X = t => b.xmin + t * (b.xmax - b.xmin), Y = t => b.ymin + t * (b.ymax - b.ymin);
      const label = (t, x, y, color, size) => p.text(t, X(x), Y(y), { color, size: size || 15, align: 'center' });
      p.clear();
      label(d.ex.spec, 0.5, 0.94, C.text, 21);
      const current = d.n ? d.entry.parts[d.n - 1] : null;
      function grid(name, dims, letters, values, cx, color, chosen) {
        const rows = dims.length === 2 ? dims[0] : 1, cols = dims.length ? dims[dims.length - 1] : 1;
        const w = 0.23 / cols, h = 0.29 / Math.max(rows, 2), left = cx - cols * w / 2, top = 0.73;
        label(name + (letters.length === 2 ? ' · ' + letters[0] + ' ↓ ' + letters[1] + ' →' : letters ? ' · ' + letters + ' →' : ' · scalar'), cx, 0.80, color);
        for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
          const k = r * cols + c, selected = chosen === k, x = left + c * w, y = top - (r + 1) * h;
          p.rect(X(x), Y(y), w * (b.xmax - b.xmin), h * (b.ymax - b.ymin), { color: selected ? color : C.grid, fill: color, fillAlpha: selected ? 0.26 : 0.04, width: selected ? 2.5 : 1 });
          label(values[k] === null ? '·' : textNumber(values[k]), x + w / 2, y + h / 2, selected ? color : C.text, 18);
        }
      }
      d.ex.data.forEach((a, i) => {
        const dims = shape(a), ix = current && current.cells[i], flat = ix ? (ix.length === 2 ? ix[0] * dims[1] + ix[1] : ix[0]) : -1;
        grid(d.ex.names[i], dims, d.terms[i], a.flat(), i ? 0.5 : 0.18, i ? C.orange : C.teal, flat);
      });
      if (d.ex.data.length === 1) label('one input: add its entries', 0.50, 0.62, C.dim, 13);
      if (!s.show) return;
      grid('output', d.dims, d.output, d.entries.map((v, i) => i < d.e || (i === d.e && d.n === v.parts.length) ? v.value : null), 0.82, C.yellow, d.e);
      label('keep ' + (d.output || 'no axes') + '   ·   sum ' + (d.summed.join(', ') || 'nothing'), 0.5, 0.38, C.yellow);
      d.entry.parts.forEach((part, k) => {
        const formula = part.values.map(v => v < 0 ? '(' + textNumber(v) + ')' : String(v)).join(' × ');
        label(formula + (part.values.length > 1 ? ' = ' + textNumber(part.value) : ''), 0.18 + k * 0.32, 0.27, k < d.n ? C.text : C.dim);
        if (k === d.n - 1) p.line(X(0.09 + k * 0.32), Y(0.23), X(0.27 + k * 0.32), Y(0.23), { color: C.yellow });
      });
      label('running sum = ' + textNumber(d.entry.parts.slice(0, d.n).reduce((a, v) => a + v.value, 0)), 0.5, 0.11, C.yellow, 20);
    },
    readouts: [
      { label: 'output shape', value: s => shapeText(calculation(s).dims) },
      { label: 'selected output index', value: s => '(' + calculation(s).entry.index.join(', ') + ')' },
      { label: 'multiplications per entry', value: s => { const d = calculation(s); return d.entry.parts.length * (d.ex.data.length - 1); }, digits: 0 },
      { label: 'terms added', value: s => { const d = calculation(s); return d.n + ' / ' + d.entry.parts.length; } },
      { label: 'running sum', value: s => { const d = calculation(s); return d.entry.parts.slice(0, d.n).reduce((a, p) => a + p.value, 0); }, digits: 0 }
    ],
    steps: [
      { title: 'Which axes will survive?', see: 'The teal array A and orange array B are the lesson’s matrix-product inputs. Their axes are labelled i, k and k, j. In ik,kj→ij, which letters remain after the arrow, and which letter disappears?', say: 'The output letters name the axes I keep.',
        enter(api) { api.set({ mode: 'mat', entry: 0, terms: 0, show: false }); } },
      { title: 'Pair matching values of k', see: 'The yellow grid keeps i and j as its axes. For its first entry, the highlighted input cells give 1 × 1 = 1. The grey products wait for the rest of the sum over k.', say: 'I hold the output indices fixed and step through the summed index.',
        enter(api) { api.set({ mode: 'mat', entry: 0, terms: 0, show: true }); api.animate({ terms: 1 }, 900, 'inOut'); } },
      { title: 'Finish one entry', see: 'The highlight moves through the same row of A and column of B. Their products are 1, 0 and 6; the running sum ends at 7. Only then is 7 written into the yellow output cell.', say: 'One plus zero plus six is seven.',
        enter(api) { api.set({ mode: 'mat', entry: 0, terms: 1, show: true }); api.animate({ terms: 3 }, 2200, 'inOut'); } },
      { title: 'Visit every output entry', see: 'The yellow selection moves in row order and leaves completed entries behind. The output is [[7, −1], [16, −1]], with shape (2, 2). Each entry needs 3 multiplications; k is summed and has no output axis.', say: 'The row and column indices survive; the contracted index does not.',
        enter(api) { api.set({ mode: 'mat', entry: 0, terms: 3, show: true }); api.animate({ entry: 3 }, 3000, 'inOut'); } },
      { title: 'An outer product keeps both letters', see: 'The inputs change to the lesson’s u = (1, 2, 3) and v = (4, 5). In i,j→ij, neither letter is summed. The yellow grid has shape (3, 2), and its last entry is 3 × 5 = 15.', say: 'Different letters, both kept, make an outer product.',
        enter(api) { api.set({ mode: 'outer', entry: 0, terms: 1, show: true }); api.animate({ entry: 5 }, 2500, 'inOut'); } },
      { title: 'One input can lose an axis', see: 'The teal M = [[1, 2], [3, 4]] comes from the lesson’s five-string exercise. In ij→j, i is summed, leaving column sums (4, 6). The selected column gives 2 + 4 = 6, with no multiplications needed.', say: 'A letter absent from the output is summed even with one input.',
        enter(api) { api.set({ mode: 'sum', entry: 1, terms: 0, show: true }); api.animate({ terms: 2 }, 1800, 'inOut'); } },
      { title: 'No output letters: a scalar', see: 'The inputs are now u = (1, 2, 3) and w = (1, 0, −1). In i,i→, the products 1, 0 and −3 add to −2. The yellow box holds a scalar of shape (), with no axis left.', say: 'The dot product sums the shared index and keeps no axis.',
        enter(api) { api.set({ mode: 'dot', entry: 0, terms: 0, show: true }); api.animate({ terms: 3 }, 2400, 'inOut'); } },
      { title: 'Letter order changes the calculation', see: 'The lesson’s P and Q now use ij,kj→ik, which reads Q by rows and computes P times Q transpose. Its last entry is 3 × 2 + 4 × 1 = 10; ij,jk→ik would give 7 there. The shape alone cannot catch this mistake: read the input letters, then keep exactly the letters after →.', say: 'The input letters choose the pairings, and the output letters choose the axes I keep.',
        enter(api) { api.set({ mode: 'trans', entry: 3, terms: 0, show: true }); api.animate({ terms: 2 }, 1800, 'inOut'); } }
    ],
    controls: [
      { key: 'mode', label: 'einsum string and lesson inputs', type: 'choice', options: Object.entries(examples).map(([key, ex]) => [key, ex.spec + ' · ' + ex.names.join(', ')]), change(api) { api.set({ entry: 0, terms: 0, show: true }); } },
      { key: 'entry', label: 'output slot, row order (clamped to shape)', min: 0, max: 5, step: 1, change(api) { api.set({ terms: 3, show: true }); } },
      { key: 'terms', label: 'terms added (clamped to this sum)', min: 0, max: 3, step: 1, change(api) { api.set({ show: true }); } }
    ],
    predict: [
      { q: 'For the lesson’s A and B, what is C[1, 0] in ik,kj→ij? Use row (4, 5, 6) and column (1, 0, 2).', answer: 16, tol: 0.01, digits: 0,
        explain: '4 × 1 + 5 × 0 + 6 × 2 = 4 + 0 + 12 = 16.', reveal(api) { api.set({ mode: 'mat', entry: 2, terms: 0, show: true }); api.animate({ terms: 3 }, 1800, 'inOut'); } },
      { q: 'For u = (1, 2, 3) and w = (1, 0, −1), what number does i,i→ return?', answer: -2, tol: 0.01, digits: 0,
        explain: '1 × 1 + 2 × 0 + 3 × (−1) = 1 + 0 − 3 = −2.', reveal(api) { api.set({ mode: 'dot', entry: 0, terms: 0, show: true }); api.animate({ terms: 3 }, 1800, 'inOut'); } }
    ]
  });
})();

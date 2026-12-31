/* Lesson 061: the address calculation connects a logical view to one fixed buffer. */
(function () {
  'use strict';
  const C = Viz.colors;
  function metadata(s) {
    const large = s.example === 'large', rows = large ? 4 : 2, cols = large ? 6 : 3;
    const variants = { original: { shape: [rows, cols], strides: [cols, 1], base: 0 }, reshape: { shape: [cols, rows], strides: [rows, 1], base: 0 },
      transpose: { shape: [cols, rows], strides: [1, cols], base: 0 }, slice: { shape: [2, 2], strides: [12, 3], base: 6 } };
    return variants[s.op] || variants.original;
  }
  function model(s) {
    const m = metadata(s), n = s.example === 'large' ? 24 : 6;
    const i = MathX.clamp(Math.round(s.i), 0, m.shape[0] - 1), j = MathX.clamp(Math.round(s.j), 0, m.shape[1] - 1);
    const address = m.base + i * m.strides[0] + j * m.strides[1], writes = JSON.parse(s.writes);
    const original = k => s.example === 'large' ? k : k + 1;
    return { ...m, n, i, j, address, original, value: k => Object.prototype.hasOwnProperty.call(writes, k) ? writes[k] : original(k) };
  }
  const reset = (api, patch) => api.set(Object.assign({ phase: 0, example: 'six', op: 'original', i: 1, j: 0, move: 1, trace: 0, writes: '{}', value: 40 }, patch));
  const addressList = s => { const m = model(s), out = []; for (let i = 0; i < m.shape[0]; i++) for (let j = 0; j < m.shape[1]; j++) out.push(m.base + i * m.strides[0] + j * m.strides[1]); return out; };
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { phase: 0, example: 'six', op: 'original', i: 1, j: 0, move: 1, trace: 0, writes: '{}', value: 40 },
    draw(p, s) {
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin, X = x => b.xmin + w * x, Y = y => b.ymin + h * y, m = model(s);
      const rect = (x, y, a, z, o) => p.rect(X(x), Y(y), a * w, z * h, o);
      const text = (t, x, y, c, size) => p.text(t, X(x), Y(y), { color: c || C.text, align: 'center', size: size || 13 });
      const cols = s.example === 'large' ? 6 : 3, rows = m.n / cols, cell = 0.86 / m.n;
      const center = (i, j, shape, left) => [left + (j + 0.5) * 0.34 / shape[1], 0.86 - (i + 0.5) * 0.28 / shape[0]];
      p.clear();
      text('buffer values · positions run left to right', 0.51, 0.30, C.blue);
      for (let k = 0; k < m.n; k++) {
        const selected = s.phase > 0 && k === m.address;
        rect(0.08 + k * cell, 0.35, cell, 0.08, { color: selected ? C.yellow : C.blue, fill: selected ? C.yellow : C.blue, fillAlpha: selected ? 0.3 : 0.1, width: selected ? 3 : 1 });
        text(Viz.fmt(m.value(k), 0), 0.08 + (k + 0.5) * cell, 0.39, C.text, m.n > 6 ? 10 : 16);
        text(String(k), 0.08 + (k + 0.5) * cell, 0.445, C.dim, m.n > 6 ? 10 : 12);
      }
      if (s.phase === 0) return;
      text('view: ' + s.op, 0.29, 0.95, C.teal);
      text('shape (' + m.shape + ') · strides (' + m.strides + ')', 0.29, 0.90, C.teal, 12);
      let selectedCenter = null;
      for (let i = 0; i < m.shape[0]; i++) for (let j = 0; j < m.shape[1]; j++) {
        const address = m.base + i * m.strides[0] + j * m.strides[1], dest = center(i, j, m.shape, 0.12), src = center(Math.floor(address / cols), address % cols, [rows, cols], 0.12);
        const at = dest.map((v, k) => MathX.lerp(src[k], v, s.move)), cw = MathX.lerp(0.34 / cols, 0.34 / m.shape[1], s.move), ch = MathX.lerp(0.28 / rows, 0.28 / m.shape[0], s.move);
        const chosen = i === m.i && j === m.j; if (chosen) selectedCenter = at;
        rect(at[0] - cw / 2, at[1] - ch / 2, cw, ch, { color: chosen ? C.yellow : C.teal, fill: C.teal, fillAlpha: 0.15, width: chosen ? 3 : 1 });
        text(Viz.fmt(m.value(address), 0), at[0], at[1], chosen ? C.yellow : C.text, m.n > 6 ? 12 : 16);
      }
      if (selectedCenter) p.arrow(X(selectedCenter[0]), Y(selectedCenter[1] - 0.14 / m.shape[0]), X(MathX.lerp(selectedCenter[0], 0.08 + (m.address + 0.5) * cell, s.trace)), Y(MathX.lerp(selectedCenter[1] - 0.14 / m.shape[0], 0.46, s.trace)), { color: C.yellow, width: 2 });
      text('offset = ' + m.base + ' + ' + m.i + ' × ' + m.strides[0] + ' + ' + m.j + ' × ' + m.strides[1] + ' = ' + m.address, 0.5, 0.255, C.yellow);
      if (s.phase >= 6) {
        text('a · same buffer', 0.77, 0.95, C.blue);
        for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) {
          const at = center(i, j, [rows, cols], 0.60), k = i * cols + j;
          rect(at[0] - 0.17 / cols, at[1] - 0.14 / rows, 0.34 / cols, 0.28 / rows, { color: k === m.address ? C.yellow : C.blue, fill: C.blue, fillAlpha: 0.15, width: 1 });
          text(Viz.fmt(m.value(k), 0), at[0], at[1], k === m.address ? C.yellow : C.text, m.n > 6 ? 12 : 16);
        }
        text('copy of a · separate storage', 0.51, 0.07, C.orange);
        for (let k = 0; k < m.n; k++) {
          rect(0.08 + k * cell, 0.13, cell, 0.08, { color: C.orange, fill: C.orange, fillAlpha: 0.1, width: 1 });
          text(String(m.original(k)), 0.08 + (k + 0.5) * cell, 0.17, C.text, m.n > 6 ? 10 : 16);
        }
      } else if (s.phase >= 4) {
        const walk = addressList(s);
        text('row-major walk through buffer positions' + (walk.length > 8 ? ' (first eight)' : ''), 0.53, 0.22, C.dim);
        text(walk.slice(0, 8).join(' → ') + (walk.length > 8 ? ' → …' : ''), 0.53, 0.14, C.teal, 14);
      }
    },
    readouts: [
      { label: 'selected (i, j), after bounds', value: s => { const m = model(s); return '(' + m.i + ', ' + m.j + ')'; } },
      { label: 'shape; element strides; base o', value: s => { const m = model(s); return '(' + m.shape + '); (' + m.strides + '); ' + m.base; } },
      { label: 'buffer position o + i s₀ + j s₁', value: s => model(s).address, digits: 0 },
      { label: 'value read through view', value: s => { const m = model(s); return m.value(m.address); }, digits: 0 },
      { label: 'same position in original a', value: s => { const m = model(s), c = s.example === 'large' ? 6 : 3; return '(' + Math.floor(m.address / c) + ', ' + m.address % c + ')'; } },
      { label: 'snapshot value at that position', value: s => { const m = model(s); return s.phase >= 6 ? m.original(m.address) : '—'; }, digits: 0 }
    ],
    steps: [
      { title: 'Where does an array keep its numbers?', see: 'The blue row is the lesson’s buffer [1, 2, 3, 4, 5, 6], with positions 0 through 5 written above it. Where do rows and columns come from if the stored numbers form one line?', say: 'the buffer stores values, and a view supplies the indexing rule.', enter(api) { reset(api); } },
      { title: 'An index names a buffer position', see: 'The teal view has shape (2, 3) and element strides (3, 1). Its yellow index (1, 0) reaches position 0 + 1 × 3 + 0 × 1 = 3, whose value is 4. The yellow arrow connects those two readings of the same stored entry.', say: 'start at the base, then add each index times its stride.', enter(api) { reset(api, { phase: 1 }); api.animate({ trace: 1 }, 1200, 'inOut'); } },
      { title: 'Reshape cuts the same sequence differently', see: 'The teal cells move into shape (3, 2), with strides (2, 1); the blue buffer stays fixed. Value 4 remains at position 3 and now has index (1, 1). The displayed cells are views of storage, so moving their layout moves no stored number.', say: 'reshape preserves the row-major sequence of entries.', enter(api) { reset(api, { phase: 2, op: 'reshape', j: 1, move: 0, trace: 1 }); api.animate({ move: 1 }, 1800, 'inOut'); } },
      { title: 'Transpose swaps axes and strides', see: 'Starting again from a, the teal view becomes shape (3, 2) with strides (1, 3). Its rows are [1, 4], [2, 5], [3, 6]. The yellow index (0, 1) still reads position 3, while the buffer stays fixed.', say: 'transpose swaps the axis lengths and their strides together.', enter(api) { reset(api, { phase: 3, op: 'transpose', i: 0, j: 1, move: 0, trace: 1 }); api.animate({ move: 1 }, 1800, 'inOut'); } },
      { title: 'Why flattening this transpose must copy', see: 'The teal walk now lists buffer positions 0, 3, 1, 4, 2, 5. Its jumps alternate between +3 and −2; a single axis with one fixed stride cannot follow them. Flattening this transpose in row-major order must copy, although other noncontiguous views can reshape without copying.', say: 'a one-axis view needs a constant step through storage.', enter(api) { reset(api, { phase: 4, op: 'transpose', i: 0, j: 1, trace: 1 }); } },
      { title: 'A stepped slice changes the base too', see: 'Switch to the lesson’s larger example: a holds 0 through 23 with shape (4, 6). The teal slice a[1::2, ::3] has shape (2, 2), base 6 and strides (12, 3); its entries are 6, 9, 18, 21. Its labels lift from their original grid places while this larger buffer stays fixed.', say: 'a slice changes the base and step lengths without copying the selected values.', enter(api) { reset(api, { phase: 5, example: 'large', op: 'slice', i: 1, j: 1, move: 0, trace: 1 }); api.animate({ move: 1 }, 1800, 'inOut'); } },
      { title: 'Prepare a write and a snapshot', see: 'Return to the six-value example: teal b is a.reshape(3, 2), and blue a reads the same buffer on the right. The orange row is a copy taken before the write. Both b[1, 1] and a[1, 0] currently read 4 at position 3.', say: 'an overlapping view shares storage, and a copy keeps its own snapshot.', enter(api) { reset(api, { phase: 6, op: 'reshape', j: 1, trace: 1 }); } },
      { title: 'One write, two views, one unchanged copy', see: 'Write b[1, 1] = 40, as in the lesson. Teal b, blue a and the shared buffer all show 40 at the same position; the orange copy still holds 4 there. The rule remains address(i, j) = o + i s₀ + j s₁: another view sees a write only if it includes that address.', say: 'the write changes one stored entry, which every overlapping view can read.', enter(api) { reset(api, { phase: 7, op: 'reshape', j: 1, trace: 0, writes: '{"3":40}' }); api.animate({ trace: 1 }, 1200, 'inOut'); } }
    ],
    controls: [
      { key: 'i', label: 'row i (clamped to the current shape)', min: 0, max: 5, step: 1, change(api) { api.set({ phase: Math.max(1, api.state.phase), trace: 1 }); } },
      { key: 'j', label: 'column j (clamped to the current shape)', min: 0, max: 5, step: 1, change(api) { api.set({ phase: Math.max(1, api.state.phase), trace: 1 }); } },
      { key: 'op', label: 'operation on a (slice uses the 24-value example)', type: 'choice', options: [['original', 'a'], ['reshape', 'a reshaped'], ['transpose', 'a transposed'], ['slice', 'a[1::2, ::3]']], change(api) { api.set({ writes: api.state.op === 'slice' && api.state.example !== 'large' ? '{}' : api.state.writes, example: api.state.op === 'slice' ? 'large' : api.state.example, phase: Math.max(1, api.state.phase), move: 1, trace: 1 }); } },
      { type: 'button', label: 'Reset six-value example', click(api) { reset(api, { phase: 1, trace: 1 }); } },
      { key: 'value', label: 'value to write', min: 0, max: 99, step: 1 },
      { type: 'button', label: 'Write through selected view; compare with copy', click(api) { const writes = JSON.parse(api.state.writes); writes[model(api.state).address] = Math.round(api.state.value); api.set({ phase: 7, writes: JSON.stringify(writes), trace: 1 }); } }
    ],
    predict: [
      { q: 'For the six-value buffer, the transpose has strides (1, 3) and base 0. Which buffer position does index (2, 1) name?', answer: 5, tol: 0.01, digits: 0, explain: '0 + 2 × 1 + 1 × 3 = 5; the value at position 5 is 6.', reveal(api) { reset(api, { phase: 3, op: 'transpose', i: 2, j: 1, trace: 1 }); } },
      { q: 'The slice a[1::2, ::3] has base 6 and strides (12, 3). Which buffer position does its index (1, 1) name?', answer: 21, tol: 0.01, digits: 0, explain: '6 + 1 × 12 + 1 × 3 = 21; the larger lesson buffer stores value 21 there.', reveal(api) { reset(api, { phase: 5, example: 'large', op: 'slice', i: 1, j: 1, trace: 1 }); } }
    ]
  });
})();

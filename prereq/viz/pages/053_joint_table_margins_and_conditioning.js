/* Lesson 053: one joint law, its margins, its conditional laws, and the product law. */
(function () {
  'use strict';
  const C = Viz.colors, J = [[2, 1, 3], [1, 3, 2]].map(r => r.map(v => v / 12));
  const px = J.map(r => r.reduce((a, b) => a + b, 0)), py = [0, 1, 2].map(y => J[0][y] + J[1][y]);
  const product = J.map((r, x) => r.map((v, y) => px[x] * py[y]));
  const table = s => J.map((r, x) => r.map((v, y) => MathX.lerp(v, product[x][y], s.blend)));
  const pick = s => MathX.clamp(Math.round(s.pick), 0, 5);
  function selected(s) {
    const k = pick(s), t = table(s), row = k < 2, cells = k === 5 ? [] : row ? [0, 1, 2].map(y => [k, y]) : [0, 1].map(x => [x, k - 2]);
    const masses = cells.map(([x, y]) => t[x][y]), total = masses.reduce((a, b) => a + b, 0);
    return { cells, masses, total, name: row ? 'X = ' + k : 'Y = ' + (k - 2), variable: row ? 'Y' : 'X' };
  }
  const reset = (api, patch) => api.set(Object.assign({ phase: 0, pick: 3, blend: 0, lift: 0, norm: 0, margins: 0 }, patch));
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { phase: 0, pick: 3, blend: 0, lift: 0, norm: 0, margins: 0 },
    draw(p, s) {
      const b = p.bounds(), w = b.xmax - b.xmin, h = b.ymax - b.ymin;
      const X = u => b.xmin + u * w, Y = v => b.ymin + v * h;
      const rect = (x, y, a, z, o) => p.rect(X(x), Y(y), a * w, z * h, o);
      const text = (t, x, y, c, size) => p.text(t, X(x), Y(y), { color: c || C.text, size: size || 13, align: 'center' });
      const t = table(s), sel = selected(s), compare = s.phase >= 6, cw = compare ? 0.095 : 0.19, left = 0.10, top = 0.82, ch = 0.15;
      p.clear();
      text('joint pₓ,ᵧ · rows X, columns Y', left + 1.5 * cw, 0.94, C.blue);
      for (let y = 0; y < 3; y++) text(String(y), left + (y + 0.5) * cw, 0.86, C.dim);
      for (let x = 0; x < 2; x++) {
        text(String(x), left - 0.04, top - (x + 0.5) * ch, C.dim);
        for (let y = 0; y < 3; y++) {
          const chosen = s.phase >= 2 && sel.cells.some(q => q[0] === x && q[1] === y);
          rect(left + y * cw, top - (x + 1) * ch, cw, ch, { color: chosen ? C.yellow : C.blue, fill: C.blue, fillAlpha: 0.12 + 2 * t[x][y], width: chosen ? 3 : 1 });
          text(Viz.fmt(t[x][y], 3), left + (y + 0.5) * cw, top - (x + 0.5) * ch);
        }
      }
      if (s.phase >= 1) {
        px.forEach((v, x) => rect(left + 3 * cw + 0.015, top - (x + 1) * ch + 0.02, 0.18 * v * s.margins, ch - 0.04, { color: C.teal, fill: C.teal }));
        py.forEach((v, y) => rect(left + y * cw + 0.01, 0.49 - 0.19 * v * s.margins, cw - 0.02, 0.19 * v * s.margins, { color: C.orange, fill: C.orange }));
        text('pₓ', left + 3 * cw + 0.06, 0.86, C.teal); text('pᵧ', left + 1.5 * cw, 0.36, C.orange);
      }
      if (compare) {
        text('product pₓpᵧ', 0.775, 0.94, C.purple);
        for (let x = 0; x < 2; x++) for (let y = 0; y < 3; y++) {
          rect(0.61 + y * 0.11, top - (x + 1) * ch, 0.11, ch, { color: C.purple, fill: C.purple, fillAlpha: 0.12 + 2 * product[x][y], width: 1 });
          text(Viz.fmt(product[x][y], 3), 0.665 + y * 0.11, top - (x + 0.5) * ch);
        }
        text('same margins', 0.775, 0.45, C.dim);
      }
      if (s.phase >= 2) {
        text('given ' + sel.name + (sel.total ? ' · ' + sel.variable + ' in order' : ' · undefined: mass is zero'), 0.5, 0.30, C.yellow);
        p.line(X(0.10), Y(0.08), X(0.94), Y(0.08), { color: C.dim, width: 1 });
        sel.cells.forEach(([x, y], k) => {
          const mass = sel.masses[k], value = mass * MathX.lerp(1, 1 / sel.total, s.norm), n = sel.cells.length;
          const dest = 0.16 + k * 0.72 / n, dx = MathX.lerp(left + y * cw, dest, s.lift), dy = MathX.lerp(top - (x + 1) * ch, 0.08, s.lift);
          rect(dx, dy, MathX.lerp(cw, 0.52 / n, s.lift), MathX.lerp(ch, 0.20 * value, s.lift), { color: C.yellow, fill: C.yellow, fillAlpha: 0.35 });
          if (s.lift > 0.99) text(sel.variable + '=' + k + ' : ' + Viz.fmt(value, 3), dest + 0.26 / n, 0.045, C.yellow, 12);
        });
      }
    },
    readouts: [
      { label: 'pₓ (row sums)', value: () => px.map(v => Viz.fmt(v, 3)).join(', ') },
      { label: 'pᵧ (column sums)', value: () => py.map(v => Viz.fmt(v, 3)).join(', ') },
      { label: 'selected mass', value: s => selected(s).total, digits: 3 },
      { label: 'displayed bar sum', value: s => { const q = selected(s); return q.total ? MathX.lerp(q.total, 1, s.norm) : 'undefined'; }, digits: 3 },
      { label: 'conditional masses', value: s => { const q = selected(s); return q.total ? q.masses.map(v => Viz.fmt(v / q.total, 3)).join(', ') : 'undefined'; } },
      { label: 'max |pₓ,ᵧ − pₓpᵧ|', value: s => Math.max(...table(s).flatMap((r, x) => r.map((v, y) => Math.abs(v - product[x][y])))), digits: 6 }
    ],
    steps: [
      { title: 'Can the margins tell us the whole table?', see: 'The blue cells are the lesson’s joint masses: rows name X and columns name Y. Brighter cells carry more mass; the printed decimals are rounded. Can row and column totals recover every cell?', say: 'a joint mass describes both values on the same outcome.', enter(api) { reset(api); } },
      { title: 'Add across and down', see: 'Teal bars at the right add each row; orange bars below add each column. The row masses are 1/2 and 1/2; the column masses are 1/4, 1/3 and 5/12. Bar lengths within each margin are proportional to mass; horizontal and vertical lengths use different scales.', say: 'sum out one variable to get the law of the other.', enter(api) { reset(api, { phase: 1 }); api.animate({ margins: 1 }, 1000, 'inOut'); } },
      { title: 'Pick a column and lift it out', see: 'Yellow outlines pick Y = 1. Its masses 1/12 and 3/12 move into bars below the table, on a common probability scale. Their sum is 1/3, so these bars are not yet a conditional law.', say: 'pick the column before changing its scale.', enter(api) { reset(api, { phase: 2, margins: 1 }); api.animate({ lift: 1 }, 1300, 'inOut'); } },
      { title: 'Renormalise the picked masses', see: 'The yellow bars grow together as each mass is divided by 1/3. At the end they are 1/4 and 3/4, which add to 1. Their ratio stays the same.', say: 'the probability of X equals one given Y equals one is three quarters.', enter(api) { reset(api, { phase: 3, margins: 1, lift: 1 }); api.animate({ norm: 1 }, 1500, 'inOut'); } },
      { title: 'Reverse the condition', see: 'Now the yellow outline picks the row X = 1. Dividing its masses by 1/2 gives 1/6, 1/2 and 1/3. Reversing the condition changes which total divides the cell.', say: 'the probability of Y equals one given X equals one is one half.', enter(api) { reset(api, { phase: 4, margins: 1, pick: 1, lift: 1 }); api.animate({ norm: 1 }, 1500, 'inOut'); } },
      { title: 'A zero mass cannot be a denominator', see: 'Try the absent value Y = 3. Its mass is 0, so there is no yellow conditional law to draw. Dividing by zero is undefined, rather than a row of zero probabilities.', say: 'a conditional law needs a condition with positive probability.', enter(api) { reset(api, { phase: 5, margins: 1, pick: 5, lift: 1, norm: 1 }); } },
      { title: 'Build the product of the margins', see: 'The purple table multiplies each row mass by each column mass; its columns use the same order as the blue table. Both tables have the same margins, but their cells differ. For example, the blue cell at (0, 0) is 1/6 while the product is 1/8, so the original variables are dependent.', say: 'the margins do not determine the joint law.', enter(api) { reset(api, { phase: 6, margins: 1, lift: 1, norm: 1 }); } },
      { title: 'Independence means agreement in every cell', see: 'The blend moves the blue table toward the purple product while keeping both margins fixed. At blend 1 every cell agrees: pₓ,ᵧ(x, y) = pₓ(x)pᵧ(y), and the largest cell difference is 0. The yellow conditional masses then equal the marginal masses of X.', say: 'independence means every joint mass equals the product of its margins.', enter(api) { reset(api, { phase: 7, margins: 1, lift: 1, norm: 1 }); api.animate({ blend: 1 }, 2500, 'inOut'); } }
    ],
    controls: [
      { key: 'pick', label: 'pick: 0,1 → X; 2,3,4,5 → Y=0,1,2,3', min: 0, max: 5, step: 1, change(api) { api.set({ phase: Math.max(3, api.state.phase), margins: 1, lift: 1, norm: 1 }); } },
      { key: 'norm', label: 'rescale picked masses: raw → conditional', min: 0, max: 1, step: 0.01, change(api) { api.set({ phase: Math.max(3, api.state.phase), margins: 1, lift: 1 }); } },
      { key: 'blend', label: 'blend: lesson table → product table', min: 0, max: 1, step: 0.01, change(api) { api.set({ phase: 7, margins: 1, lift: 1, norm: 1 }); } }
    ],
    predict: [
      { q: 'In the lesson table, P(X=1,Y=1)=3/12 and P(Y=1)=4/12. What is P(X=1 | Y=1)?', answer: 3 / 4, tol: 0.0005, digits: 3, explain: '(3/12) ÷ (4/12) = 3/4 = 0.750.', reveal(api) { reset(api, { phase: 3, margins: 1, lift: 1, norm: 1 }); } },
      { q: 'The largest original cell difference from the product table is 2/24. What is it halfway through the blend?', answer: 1 / 24, tol: 0.0000005, digits: 6, explain: 'Each difference is multiplied by 1 − 1/2, so (1/2) × (2/24) = 1/24, rounded to 0.041667.', reveal(api) { reset(api, { phase: 7, margins: 1, lift: 1, norm: 1, blend: 0.5 }); } }
    ]
  });
})();

/* Lesson 046: preserve both argument occurrences in q = x*x. */
(function () {
  'use strict';
  const C = Viz.colors, names = ['x', 'q', 'r', 's', 'L'];
  const xy = [[0, 0], [2.5, 1.4], [5, 2.8], [5, -1.4], [7.5, 0.7]];
  const forms = ['x', 'q = x × x', 'r = 3q', 's = q + x', 'L = r + s'];
  const num = v => Viz.fmt(v, 2).replace('-', '−');
  function table(s) {
    const x = s.x, q = x * x, values = [x, q, 3 * q, q + x, 4 * q + x];
    const parents = [[], [[0, x], [0, x]], [[1, 3]], [[1, 1], [0, 1]], [[2, 1], [3, 1]]];
    const adjoints = [0, 0, 0, 0, s.backward && s.progress >= 5 ? 1 : 0];
    for (let child = 4; s.backward && child >= 0 && s.progress + 1e-9 >= 10 - child; child--) {
      parents[child].forEach(([parent, local], slot) => {
        if (!(s.drop && child === 1 && slot === 1)) adjoints[parent] += adjoints[child] * local;
      });
    }
    return { values, parents, adjoints };
  }
  // Separate routes for the repeated argument, and a lower route for the direct x -> s use.
  function route(parent, child, slot) {
    if (parent === 0 && child === 1) return slot === 0
      ? [[0, 0.68], [0.3, 1.5], [1.5, 2.1], [2.0, 1.88]]
      : [[0.63, 0.25], [1.35, 0.3], [1.95, 1.02]];
    if (parent === 0 && child === 3) return [[0, -0.68], [0, -2.55], [5, -2.55], [5, -2.08]];
    const a = xy[parent], b = xy[child], d = Math.hypot(b[0] - a[0], b[1] - a[1]);
    return [[a[0] + 0.68 * (b[0] - a[0]) / d, a[1] + 0.68 * (b[1] - a[1]) / d],
      [b[0] - 0.68 * (b[0] - a[0]) / d, b[1] - 0.68 * (b[1] - a[1]) / d]];
  }
  function start(api, progress, end, drop) {
    api.set({ x: 2, progress, backward: progress >= 5, drop: !!drop });
    if (end !== undefined) api.animate({ progress: end }, end - progress > 2 ? 3500 : 1800, 'inOut');
  }
  Viz.page({
    view: { xmin: -1.2, xmax: 8.7, ymin: -3.2, ymax: 4.1, equal: true },
    state: { x: 2, progress: 0, backward: false, drop: false },
    draw(p, s) {
      const d = table(s), reverse = s.backward && s.progress >= 5;
      const active = reverse ? 10 - Math.ceil(s.progress) : Math.ceil(s.progress) - 1;
      p.clear();
      p.text(reverse ? 'Yellow: complete adjoints; grey: sums still pending' : 'Blue: stored values; grey: operations waiting', -0.7, 3.85, { color: C.dim, size: 12 });
      d.parents.forEach((parents, child) => parents.forEach(([parent, local], slot) => {
        const points = route(parent, child, slot), lost = s.drop && child === 1 && slot === 1;
        const lit = child === active, color = lost ? C.orange : lit ? (reverse ? C.yellow : C.blue) : C.dim;
        const path = reverse ? points.slice().reverse() : points;
        p.path(path, { color, width: lit ? 2 : 1, dash: reverse || lost ? [5, 4] : [] });
        const a = path[path.length - 2], b = path[path.length - 1];
        p.arrow(a[0], a[1], b[0], b[1], { color, width: lit ? 2 : 1, head: 7 });
        if (lit || lost) {
          const mid = child === 1 ? (slot === 0 ? [1.15, 2.35] : [1.25, 0.3])
            : child === 2 ? [3.2, 3.25] : child === 3 ? (parent === 0 ? [2.5, -2.55] : [3.9, 0.65])
              : parent === 2 ? [6.5, 2.8] : [6.75, -1.7];
          const label = lost ? 'omitted use' : reverse ? num(d.adjoints[child]) + ' × ' + num(local) + ' = ' + num(d.adjoints[child] * local) : 'local ' + num(local);
          const below = (child === 1 && slot === 1) || (child === 3 && parent === 0) || (child === 4 && parent === 3);
          p.text(label, mid[0], mid[1], { color, align: 'center', dy: below ? 18 : -15, size: 11 });
        }
      }));
      names.forEach((name, i) => {
        const known = s.progress + 1e-9 >= i + 1, complete = s.progress + 1e-9 >= [9, 8, 6, 6, 5][i];
        const color = reverse ? (complete ? C.yellow : C.dim) : (known ? C.blue : C.dim);
        p.circle(xy[i][0], xy[i][1], 0.65, { color, fill: C.bg, fillAlpha: 1, width: 2 });
        const label = reverse ? name + '̄ = ' + num(d.adjoints[i]) : known ? name + ' = ' + num(d.values[i]) : forms[i];
        p.text(label, xy[i][0], xy[i][1], { color, align: 'center', size: 12 });
      });
    },
    readouts: names.map((name, i) => ({
      label: name + ' (forward value; adjoint so far)',
      value: s => {
        const d = table(s);
        return s.progress < i + 1 ? 'waiting' : num(d.values[i]) + '; ' + (!s.backward || s.progress < 5 ? 'waiting' : num(d.adjoints[i]));
      }
    })).concat([
      { label: '∂L/∂x, after all contributions', value: s => !s.backward || s.progress < 9 ? 'sweep not finished' : s.drop ? 'incorrect: ' + num(table(s).adjoints[0]) : num(table(s).adjoints[0]) }
    ]),
    steps: [
      { title: 'How does each use affect the output?', see: 'Grey circles name the operations q = x × x, r = 3q, s = q + x and L = r + s. Grey arrows mark dependencies, including both uses of x in the product and the lower route directly to s. With x = 2, how can a backward sweep find the effect of x on L?',
        say: 'every use of a value needs its own edge.', enter(api) { start(api, 0); } },
      { title: 'Store the forward values', see: 'Blue circles fill from inputs to output, one node per beat. At x = 2 the stored values are q = 4, r = 12, s = 6 and L = 18. Labels on the active arrows give local derivatives, evaluated at these inputs.',
        say: 'the forward pass stores the values needed by the backward pass.', enter(api) { start(api, 0, 5); } },
      { title: 'Seed the output', see: 'Circle labels now show adjoints, the derivatives of L with respect to each node. The yellow output starts at bar_L = 1, while the grey accumulators start at zero. Read-outs keep the stored forward values beside the adjoints.',
        say: 'the output changes by one unit per unit of itself.', enter(api) { start(api, 5); } },
      { title: 'Send through the sum nodes', see: 'Yellow dashed arrows send the child’s adjoint times the edge’s local derivative backward. First L sends 1 to r and 1 to s; then s sends 1 to q and 1 directly to x. The grey sums at q and x are incomplete because other uses have not reported yet.',
        say: 'a partial adjoint must wait for every use to report.', enter(api) { start(api, 5, 7); } },
      { title: 'Add both contributions at the shared value', see: 'The arrow from r back to q contributes 1 × 3 = 3. The earlier contribution from s remains, so bar_q = 1 + 3 = 4, and q turns yellow. Adding both contributions accounts for both routes from q to L.',
        say: 'the adjoint of q is one plus three, which is four.', enter(api) { start(api, 7, 8); } },
      { title: 'Keep both argument positions', see: 'The two dashed arrows from q back to x each carry 4 × 2 = 8. The direct contribution from s was 1, so bar_x = 1 + 8 + 8 = 17. Both argument positions matter even though they hold the same value.',
        say: 'one plus eight plus eight gives the derivative seventeen.', enter(api) { start(api, 8, 9); } },
      { title: 'Lose an edge and the derivative changes', see: 'The orange dashed route marks a deliberately omitted use of x in q. The forward output is still 18, but this broken sweep gives bar_x = 1 + 8 = 9. A correct forward result does not validate a backward pass.',
        say: 'dropping a repeated argument loses a derivative contribution.', enter(api) { start(api, 10, undefined, true); } },
      { title: 'One backward sweep gives all the adjoints', see: 'Both product edges are restored, and the sweep finishes at x. The yellow circles give bar_L = bar_s = bar_r = 1, bar_q = 4 and bar_x = 17. Since L = 4x² + x, the direct check dL/dx = 8x + 1 agrees; move x or scrub progress to repeat the calculation.',
        say: 'multiply by the local derivative along each edge, and add the contributions from every use.', enter(api) { start(api, 9, 10); } }
    ],
    controls: [
      { key: 'x', label: 'input x', min: -2, max: 3, step: 0.25, digits: 2 },
      { key: 'progress', label: 'progress: forward 0–5, backward 5–10', min: 0, max: 10, step: 0.01, digits: 2, change(api) { api.set({ backward: api.state.progress >= 5 }); } },
      { key: 'drop', label: 'demonstrate bug: omit a repeated product edge', type: 'check' }
    ],
    predict: [
      { q: 'At x = 1, what is the forward output L = 3q + (q + x), with q = x × x?', answer: 5, tol: 0.005, digits: 0,
        explain: 'q = 1 × 1 = 1. Thus L = 3 × 1 + (1 + 1) = 5.', reveal(api) { api.set({ x: 1, drop: false, backward: false, progress: 0 }); api.animate({ progress: 5 }, 3500, 'inOut'); } },
      { q: 'At x = −1, what is dL/dx for L = 4x² + x?', answer: -7, tol: 0.005, digits: 0,
        explain: 'dL/dx = 8x + 1 = 8 × (−1) + 1 = −7. In the graph, 1 + 4 × (−1) + 4 × (−1) gives the same result.', reveal(api) { api.set({ x: -1, drop: false, backward: true, progress: 5 }); api.animate({ progress: 10 }, 3500, 'inOut'); } }
    ]
  });
})();

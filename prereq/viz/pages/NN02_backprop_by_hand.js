/* NN02: cached forward values, then one local chain-rule calculation at a time. */
(function () {
  'use strict';
  const C = Viz.colors, fmt = x => Viz.fmt(x, 6).replace(/-/g, '−');
  function network(mode) {
    const single = mode === 'single', x = single ? [2] : [2, -1], y = single ? 1 : 0;
    const W = single ? [[0]] : [[0.5, 0.2], [-0.3, 0.4]], b = single ? [0] : [0.1, -0.2];
    const v = single ? [3] : [0.6, -0.5], c = single ? 0 : 0.3;
    const a = W.map((row, j) => b[j] + row.reduce((sum, w, k) => sum + w * x[k], 0)), h = a.map(Math.tanh);
    const z = c + v.reduce((sum, w, j) => sum + w * h[j], 0), p = 1 / (1 + Math.exp(-z));
    const loss = Math.max(0, z) - y * z + Math.log1p(Math.exp(-Math.abs(z))), delta = p - y;
    const hidden = h.map((u, j) => delta * v[j] * (1 - u * u));
    const gW = W.map((row, j) => row.map((_, k) => hidden[j] * x[k])), gv = h.map(u => delta * u);
    const events = [{ node: '', edge: '', text: 'Which local products turn the loss into a weight gradient?', value: 0 }];
    const add = (node, edge, text, value, cache) => events.push({ node, edge, text, value, cache });
    a.forEach((u, j) => {
      const n = j + 1, terms = single ? '0 + 0 × 2' : j === 0 ? '0.1 + 0.5 × 2 + 0.2 × (−1)' : '−0.2 − 0.3 × 2 + 0.4 × (−1)';
      add('h' + n, '', 'a' + n + ' = ' + terms + ' ≈ ' + fmt(u), u, ['a' + n, u]);
      add('h' + n, '', 'h' + n + ' = tanh(a' + n + ') ≈ ' + fmt(h[j]), h[j], ['h' + n, h[j]]);
    });
    add('z', '', single ? 'z = 0 + 3 × 0 = 0' : 'z = 0.3 + 0.6 × h1 − 0.5 × h2 ≈ ' + fmt(z), z, ['z', z]);
    add('p', '', 'p = 1 / (1 + exp(−z)) ≈ ' + fmt(p), p, ['p', p]);
    add('loss', '', 'ℓ = −ln(' + (y ? 'p' : '1 − p') + ') ≈ ' + fmt(loss), loss, ['loss', loss]);
    add('loss', '', '∂ℓ/∂ℓ = 1', 1);
    const barp = -y / p + (1 - y) / (1 - p);
    add('', 'p-loss', '∂ℓ/∂p = −y/p + (1 − y)/(1 − p) ≈ ' + fmt(barp), barp);
    add('', 'z-p', 'δ = (∂ℓ/∂p) × p(1 − p) = p − y ≈ ' + fmt(delta), delta);
    h.forEach((u, j) => {
      const n = j + 1;
      add('', 'h' + n + '-z', '∂ℓ/∂h' + n + ' = δ × v' + n + ' ≈ ' + fmt(delta * v[j]), delta * v[j]);
      add('h' + n, '', 'δ' + n + ' = δ × v' + n + ' × (1 − h' + n + '²) ≈ ' + fmt(hidden[j]), hidden[j]);
    });
    h.forEach((u, j) => add('', 'h' + (j + 1) + '-z', '∂ℓ/∂v' + (j + 1) + ' = δ × h' + (j + 1) + ' ≈ ' + fmt(gv[j]), gv[j]));
    add('z', '', '∂ℓ/∂c = δ × 1 ≈ ' + fmt(delta), delta);
    W.forEach((row, j) => {
      row.forEach((_, k) => add('', 'x' + (k + 1) + '-h' + (j + 1), '∂ℓ/∂W' + (j + 1) + (k + 1) + ' = δ' + (j + 1) + ' × x' + (k + 1) + ' ≈ ' + fmt(gW[j][k]), gW[j][k]));
      add('h' + (j + 1), '', '∂ℓ/∂b' + (j + 1) + ' = δ' + (j + 1) + ' × 1 ≈ ' + fmt(hidden[j]), hidden[j]);
    });
    return { x, y, W, b, v, c, a, h, z, p, loss, delta, hidden, gW, gv, events };
  }
  const models = { pair: network('pair'), single: network('single') };
  const at = s => { const m = models[s.mode]; return [m, MathX.clamp(Math.round(s.frame), 0, m.events.length - 1)]; };
  const enter = (api, from, to, mode = 'pair', ms = 2400) => { api.set({ mode, frame: from }); api.animate({ frame: to }, ms, 'inOut'); };
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { mode: 'pair', frame: 0 },
    draw(p, s) {
      const [m, index] = at(s), e = m.events[index], bounds = p.bounds(), cache = {};
      const X = u => MathX.lerp(bounds.xmin, bounds.xmax, u), Y = u => MathX.lerp(bounds.ymin, bounds.ymax, u);
      // A combined hidden node displays a before h. The read-outs retain both cache values.
      m.events.slice(0, index + 1).forEach(t => { if (t.cache) cache[t.cache[0]] = t.cache[1]; });
      const positions = { x1: [0.09, 0.70], x2: [0.09, 0.30], h1: [0.37, 0.70], h2: [0.37, 0.30], z: [0.65, 0.50], p: [0.87, 0.50], loss: [0.87, 0.16] };
      if (s.mode === 'single') { positions.x1[1] = positions.h1[1] = 0.5; delete positions.x2; delete positions.h2; }
      const edges = m.W.flatMap((row, j) => row.map((_, k) => ['x' + (k + 1), 'h' + (j + 1)]));
      m.h.forEach((_, j) => edges.push(['h' + (j + 1), 'z'])); edges.push(['z', 'p'], ['p', 'loss']);
      p.clear();
      edges.forEach(([a, b]) => {
        const start = positions[a], end = positions[b], active = e.edge === a + '-' + b;
        p.arrow(X(MathX.lerp(start[0], end[0], 0.06)), Y(MathX.lerp(start[1], end[1], 0.06)), X(MathX.lerp(start[0], end[0], 0.94)), Y(MathX.lerp(start[1], end[1], 0.94)), { color: active ? C.yellow : C.dim, width: active ? 4 : 1, alpha: active ? 1 : 0.45 });
        if (active) {
          const label = a[0] === 'x' ? 'W' + b[1] + a[1] + ' = ' + m.W[Number(b[1]) - 1][Number(a[1]) - 1] : a[0] === 'h' ? 'v' + a[1] + ' = ' + m.v[Number(a[1]) - 1] : a === 'z' ? 'p(1 − p) ≈ ' + fmt(m.p * (1 - m.p)) : '∂ℓ/∂p ≈ ' + fmt(-m.y / m.p + (1 - m.y) / (1 - m.p));
          p.text(label.replace(/-/g, '−'), X((start[0] + end[0]) / 2), Y((start[1] + end[1]) / 2), { color: C.yellow, align: b === 'loss' ? 'right' : 'center', dx: b === 'loss' ? -16 : 0, dy: b === 'loss' ? 0 : 18, size: 12 });
        }
      });
      Object.entries(positions).forEach(([name, pos]) => {
        const active = e.node === name, isInput = name[0] === 'x';
        let key = name, value = cache[name];
        if (isInput) value = m.x[Number(name[1]) - 1];
        if (name[0] === 'h' && value === undefined) { key = 'a' + name[1]; value = cache[key]; }
        const label = (key === 'loss' ? 'ℓ' : key) + (value === undefined ? ' = ?' : ' = ' + (isInput ? value : fmt(value)));
        p.dot(X(pos[0]), Y(pos[1]), { color: active ? C.yellow : C.blue, r: active ? 10 : 6 });
        p.text(label, X(pos[0]), Y(pos[1]), { color: C.blue, align: 'center', dy: -24, size: 13 });
      });
      p.text(e.text, X(0.5), Y(0.90), { color: index ? C.yellow : C.text, align: 'center', size: MathX.clamp(p.w / 50, 11, 16) });
      p.text('y = ' + m.y + ' · parameters stay fixed · rounded display, unrounded products', X(0.5), Y(0.08), { color: C.dim, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'active result', value: s => { const [m, i] = at(s); return i ? fmt(m.events[i].value) : '?'; } },
      { label: 'a cache', value: s => { const [m, i] = at(s); return m.a.map((a, j) => i >= 2 * j + 1 ? fmt(a) : '?').join(', '); } },
      { label: 'h cache', value: s => { const [m, i] = at(s); return m.h.map((h, j) => i >= 2 * j + 2 ? fmt(h) : '?').join(', '); } },
      ...['z', 'p', 'loss'].map((key, j) => ({ label: key === 'loss' ? 'ℓ' : key, value: s => { const [m, i] = at(s); return i >= 2 * m.h.length + j + 1 ? fmt(m[key]) : '?'; } })),
      ...['∂ℓ/∂W₁', '∂ℓ/∂W₂', '∂ℓ/∂b', '∂ℓ/∂v', '∂ℓ/∂c'].map((label, j) => ({ label, value: s => { const [m, i] = at(s); return i === m.events.length - 1 ? [m.gW[0], m.gW[1] || [], m.hidden, m.gv, [m.delta]][j].map(fmt).join(', ') || '—' : '?'; } }))
    ],
    steps: [
      { title: 'Follow the dependence', see: 'How does a weight affect the loss at the far end? Blue nodes hold inputs or values still to be computed; grey arrows show dependence. The inputs are x = (2, −1), the target is y = 0, and the parameters stay fixed throughout the pass.', say: 'a weight affects the loss through the computations that follow it.', enter(api) { api.set({ mode: 'pair', frame: 0 }); } },
      { title: 'Fill the first hidden node', see: 'Yellow marks the calculation being filled. The first hidden node changes from preactivation a1 to activation h1; its cached preactivation remains below. Use the calculation slider to hold either line.', say: 'first form the weighted sum, then apply the activation function.', enter(api) { enter(api, 0, 2); } },
      { title: 'Fill the second hidden node', see: 'Yellow now visits the other hidden node. Its negative preactivation gives a negative tanh activation. The first hidden value remains fixed in blue.', say: 'both hidden values must be available before the output can be computed.', enter(api) { enter(api, 2, 4); } },
      { title: 'Finish the forward cache', see: 'Yellow visits the logit z, the probability p, and then the loss ℓ. Blue values accumulate in that order. Every displayed decimal is rounded after computing with the unrounded cache.', say: 'the forward pass stores the values that the backward pass will need.', enter(api) { enter(api, 4, 7); } },
      { title: 'Return from the loss', see: 'The yellow focus moves back from the loss through p to z. Multiplying the BCE derivative by the sigmoid slope gives δ = p − y. This cancellation belongs to this loss and output pairing.', say: 'the output error signal is the probability minus the target.', enter(api) { enter(api, 7, 10); } },
      { title: 'Carry the signal through each hidden node', see: 'Yellow traces each connecting weight, then the local tanh slope. The calculation is δj = δ vj (1 − hj²). An activation value and its slope play different roles.', say: 'a hidden signal is the downstream signal times the connecting weight times the local slope.', enter(api) { enter(api, 10, 14, 'pair', 3200); } },
      { title: 'Read every parameter gradient', see: 'Yellow visits each output weight, the output bias, and then the input weights and hidden biases. Each weight gets the signal at its head times the activation at its tail; each bias gets the signal alone. The gradient read-outs fill at the end, in row order for W; scrub the slider to inspect each product.', say: 'the derivative of the loss with respect to a weight is its head signal times its tail activation.', enter(api) { enter(api, 14, 23, 'pair', 4000); } },
      { title: 'A zero value does not mean a zero slope', see: 'Switch to the lesson’s single hidden unit: x = 2, W = b = c = 0, v = 3, y = 1. Here h = 0, so ∂ℓ/∂v = 0, but the tanh slope is 1 and ∂ℓ/∂W = −3. The same rule ∂ℓ/∂W = δ_hidden x still applies.', say: 'zero hidden activation stops the output weight gradient, but it does not stop the input weight gradient.', enter(api) { enter(api, 0, models.single.events.length - 1, 'single', 4000); } }
    ],
    controls: [
      { key: 'frame', label: 'local calculation (single-unit example ends sooner)', min: 0, max: 23, step: 1 },
      { key: 'mode', label: 'lesson example', type: 'choice', options: [['pair', 'two hidden units'], ['single', 'one hidden unit, h = 0']], change(api) { api.set({ frame: 0 }); } }
    ],
    predict: [
      { q: 'Single-unit example: p = 1/2, y = 1. What is the output signal δ?', answer: -0.5, tol: 0.0005, digits: 1, explain: 'δ = p − y = 1/2 − 1 = −1/2.', reveal(api) { enter(api, 5, 8, 'single'); } },
      { q: 'Single-unit example: δ = −1/2, v = 3, h = 0, x = 2. What is ∂ℓ/∂W?', answer: -3, tol: 0.0005, digits: 0, explain: 'δ_hidden = (−1/2) × 3 × (1 − 0²) = −3/2. Then ∂ℓ/∂W = (−3/2) × 2 = −3.', reveal(api) { enter(api, 8, models.single.events.length - 1, 'single'); } }
    ]
  });
})();

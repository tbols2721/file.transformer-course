/* DOC05: measured RMS in fixed, seeded, zero-bias networks, and the moment prediction. */
(function () {
  'use strict';
  const C = Viz.colors, L = 30;
  // Generate once. Layout W[j*n+i] stores one output column contiguously for the dot product.
  // Linear and ReLU are positively homogeneous: rescaling every W by sqrt(g) rescales H_l by g^(l/2).
  // Thus every slider value is an exact rescaling of this measured baseline, not a fresh random draw.
  function network(n, B, relu) {
    const rng = MathX.rng(0), bound = Math.sqrt(3 / n);
    const Ws = Array.from({ length: L }, () => Float64Array.from({ length: n * n }, () => (2 * rng() - 1) * bound));
    let H = new Float64Array(B * n);
    for (let k = 0; k < H.length; k += 2) {
      const radius = Math.sqrt(-2 * Math.log(1 - rng())), angle = 2 * Math.PI * rng();
      H[k] = radius * Math.cos(angle); H[k + 1] = radius * Math.sin(angle);
    }
    const rms = xs => Math.sqrt(MathX.mean(xs.map(x => x * x))), R = [rms(H)];
    for (const W of Ws) {
      const next = new Float64Array(H.length);
      for (let e = 0; e < B; e++) for (let j = 0; j < n; j++) {
        let z = 0; const h0 = e * n, w0 = j * n;
        for (let i = 0; i < n; i++) z += H[h0 + i] * W[w0 + i];
        next[h0 + j] = relu ? Math.max(0, z) : z;
      }
      H = next; R.push(rms(H));
    }
    return { n, B, R };
  }
  const data = { linear: network(128, 256, false), relu: network(256, 512, true) };
  const beta = s => Math.sqrt(s.gain * (s.activation === 'relu' ? 0.5 : 1));
  const depth = s => MathX.clamp(Math.round(s.depth), 0, L);
  const measured = (s, l) => data[s.activation].R[l] * s.gain ** (l / 2);
  const predicted = (s, l) => data[s.activation].R[0] * beta(s) ** l;
  const base = { activation: 'linear', gain: 1, depth: 0, prediction: false };
  function enter(api, extra, target) { api.set(Object.assign({}, base, extra)); if (target) api.animate(target, 2400, 'inOut'); }
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 }, state: Object.assign({}, base),
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin, X = u => b.xmin + u * W, Y = v => b.ymin + v * H;
      const n = MathX.clamp(Math.round(s.depth), 0, L), logs = Array.from({ length: L + 1 }, (_, l) => Math.log10(measured(s, l)));
      const preds = Array.from({ length: L + 1 }, (_, l) => Math.log10(predicted(s, l)));
      const lo = Math.floor(Math.min(-0.5, ...logs, ...preds)), hi = Math.ceil(Math.max(0.5, ...logs, ...preds));
      const x = l => X(0.13 + 0.78 * l / L), y = log => Y(0.15 + 0.70 * (log - lo) / (hi - lo));
      const spacing = Math.max(1, Math.ceil((hi - lo) / 4));
      for (let k = Math.ceil(lo / spacing) * spacing; k <= hi; k += spacing) {
        p.line(x(0) - W * 0.015, y(k), x(L) + W * 0.015, y(k), { color: k === 0 ? C.dim : C.grid, width: 1 });
        const exponent = String(k).split('').map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('');
        p.text(k === 0 ? '1' : '10' + exponent, X(0.10), y(k), { color: C.dim, align: 'right', size: 12 });
      }
      for (let l = 0; l <= n; l++) {
        p.rect(x(l) - W * 0.008, y(lo), W * 0.016, y(logs[l]) - y(lo), { fill: C.blue, fillAlpha: 0.65, color: C.blue, width: 0.5 });
      }
      if (s.prediction) p.path(preds.slice(0, n + 1).map((v, l) => [x(l), y(v)]), { color: C.yellow, width: 2 });
      p.text('RMS(Hₗ) · logarithmic axis', X(0.13), Y(0.93), { color: C.blue });
      p.text('input 0', x(0), Y(0.08), { color: C.dim, align: 'center', size: 12 });
      p.text('layer 30', x(L), Y(0.08), { color: C.dim, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'width n / examples B / seed', value: s => data[s.activation].n + ' / ' + data[s.activation].B + ' / 0' },
      { label: 'weight variance v = g/n', value: s => s.gain / data[s.activation].n, digits: 8 },
      { label: 'g = n Var(W)', value: s => s.gain, digits: 6 },
      { label: 'RMS gain β', value: s => beta(s), digits: 6 },
      { label: 'last visible layer l', value: s => depth(s), digits: 0 },
      { label: 'measured RMS(Hₗ)', value: s => measured(s, depth(s)).toExponential(6) },
      { label: 'predicted RMS(H₀) βˡ', value: s => s.prediction ? predicted(s, depth(s)).toExponential(6) : 'hidden' },
      { label: 'predicted ratio βˡ', value: s => s.prediction ? (beta(s) ** depth(s)).toExponential(6) : 'hidden' }
    ],
    steps: [
      { title: 'What survives a deep chain?', see: 'The blue bar is the measured root-mean-square size of the input. What happens when the same scale rule is repeated through 30 layers? Bars start at the lower log-axis bound; their tips give RMS, and the vertical range refits when the gain changes.',
        say: 'the size at depth depends on a product of local gains.', enter(api) { enter(api, {}); } },
      { title: 'A linear chain at critical gain', see: 'Blue bars now measure a fixed linear network: width 128, 256 normal-input examples, uniform weights, and zero biases. At g = n Var(W) = 1, the yellow prediction is level. The measured bars fluctuate because this is one seeded network, not an expectation over all networks.',
        say: 'the linear model predicts constant second moment when fan-in times weight variance is one.', enter(api) { enter(api, { prediction: true }, { depth: 30 }); } },
      { title: 'A small factor compounds', see: 'Keep the same linear network draws and set g = 1/3. The yellow RMS prediction falls as βˡ with β = √(1/3), while the second moment falls as (1/3)ˡ. At depth 4 the predicted RMS ratio is 1/9; the bars are measurements, so they need not equal that prediction.',
        say: 'a second-moment factor becomes its square root when we measure root mean square.', enter(api) { enter(api, { depth: 30, prediction: true, gain: 1 }, { gain: 1 / 3 }); } },
      { title: 'ReLU changes the critical gain', see: 'Switch to the lesson’s ReLU setup: width 256, 512 normal-input examples, and 30 layers. ReLU keeps half the second moment of a symmetric preactivation, so g = 1 gives β = √(1/2), not 1. The yellow line and blue bars fall; RMS here is not the centered standard deviation plotted in the lesson.',
        say: 'rectifying a symmetric input halves its second moment, not its variance.', enter(api) { enter(api, { activation: 'relu', depth: 30, prediction: true }); } },
      { title: 'Compensate for the lost half', see: 'The same ReLU weights expand to g = 2, or variance 2/256 = 1/128. Now β = √(g/2) = 1 and the yellow prediction is level; finite-network fluctuations remain in blue. The random draws stay fixed throughout the slider motion.',
        say: 'the ReLU critical weight variance is two divided by fan-in.', enter(api) { enter(api, { activation: 'relu', depth: 30, prediction: true }, { gain: 2 }); } },
      { title: 'Too small through the whole depth', see: 'Set the weight standard deviation to 0.01: g = 256 × 0.01² = 0.0256. The RMS gain is √(g/2), so repeated layers shrink the signal sharply. The logarithmic ticks change to keep even the last blue bar visible.',
        say: 'small losses in scale multiply through depth.', enter(api) { enter(api, { activation: 'relu', depth: 30, prediction: true, gain: 2 }, { gain: 0.0256 }); } },
      { title: 'Too large also compounds', see: 'At weight standard deviation 0.2, g = 256 × 0.2² = 10.24. The same ReLU draws now amplify the signal, and the yellow predicted line rises on the log axis. Signal size alone does not establish whether a training run succeeds.',
        say: 'a gain above one compounds into growth.', enter(api) { enter(api, { activation: 'relu', depth: 30, prediction: true, gain: 2 }, { gain: 10.24 }); } },
      { title: 'Name the quantity before choosing the gain', see: 'Back at g = 2, the ReLU prediction is RMS(Hₗ) = RMS(H₀) βˡ with β = √(g/2). For the linear choice, β = √g instead. The line predicts an ensemble second moment under independent symmetric weights and zero biases; a single network can drift, and this page does not model tanh saturation.',
        say: 'the critical gain depends on the activation and on which moment the formula propagates.', enter(api) { enter(api, { activation: 'relu', depth: 30, prediction: true, gain: 2 }); } }
    ],
    controls: [
      { key: 'gain', label: 'g = fan-in × weight variance', min: 0.0256, max: 10.24, step: 0.0001, digits: 4, change(api) { api.set({ depth: 30, prediction: true }); } },
      { key: 'activation', label: 'activation and lesson setup', type: 'choice', options: [['linear', 'linear · width 128 · 256 inputs'], ['relu', 'ReLU · width 256 · 512 inputs']], change(api) { api.set({ depth: 30, prediction: true }); } },
      { key: 'depth', label: 'layers revealed', min: 0, max: 30, step: 1 }
    ],
    predict: [
      { q: 'A linear chain has g = 1/3. After 4 layers, what is the predicted RMS ratio to its input?', answer: 1 / 9, tol: 0.000001, digits: 6,
        explain: 'The second-moment ratio is (1/3)⁴ = 1/81. Its square root is 1/9.', reveal(api) { enter(api, { gain: 1 / 3, depth: 4, prediction: true }); } },
      { q: 'A ReLU layer has width 256. What value of g = 256 Var(W) makes its predicted RMS gain equal to 1?', answer: 2, tol: 0.001, digits: 0,
        explain: '√(g/2) = 1 gives g/2 = 1, hence g = 2 and Var(W) = 1/128.', reveal(api) { enter(api, { activation: 'relu', gain: 2, depth: 30, prediction: true }); } }
    ]
  });
})();

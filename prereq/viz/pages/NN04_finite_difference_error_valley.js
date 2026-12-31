/* NN04: measured binary64 differences; the dashed powers are guides, not measured error. */
(function () {
  'use strict';
  const C = Viz.colors, smooth = t => 1 / (1 + t * t), relu = t => Math.max(0, t);
  const exact = -14000 / 22201; // exact derivative at the rational point 7/10, rounded once
  const sci = x => x.toExponential(3).replace(/-/g, '−');
  function result(s, exponent = s.logh) {
    const f = s.kind === 'smooth' ? smooth : relu, t = s.kind === 'smooth' ? 0.7 : s.t;
    const h = 10 ** exponent, forward = MathX.secantSlope(f, t, h), central = MathX.derivative(f, t, h);
    const truth = s.kind === 'smooth' ? exact : t === 0 ? null : t > 0 ? 1 : 0;
    return { f, t, h, forward, central, truth, ef: truth === null ? null : Math.abs(forward - truth), ec: truth === null ? null : Math.abs(central - truth) };
  }
  const sweep = MathX.linspace(-16, -1, 181).map(logh => ({ logh, ...result({ kind: 'smooth', logh, t: 0 }) }));
  const begin = (api, stage, logh, end = logh, kind = 'smooth', t = 0) => {
    api.set({ stage, logh, kind, t }); if (end !== logh) api.animate({ logh: end }, 3200, 'inOut');
  };
  Viz.page({
    view: { xmin: 0, xmax: 1, ymin: 0, ymax: 1, margin: 0 },
    state: { kind: 'smooth', logh: -1, t: 0, stage: 0 },
    draw(p, s) {
      const r = result(s), b = p.bounds(), X = u => MathX.lerp(b.xmin, b.xmax, u), Y = u => MathX.lerp(b.ymin, b.ymax, u);
      const stage = MathX.clamp(Math.round(s.stage), 0, 3), kink = s.kind !== 'smooth';
      p.clear();
      // Two panels mapped from the actual canvas bounds. The upper panel has linear axes.
      const extent = Math.max(r.h + Math.abs(r.t), 1e-6), lo = kink ? -1.5 * extent : 0.4, hi = kink ? 1.5 * extent : 1;
      const low = kink ? -0.2 * extent : 0.46, high = kink ? 1.6 * extent : 0.9;
      const px = x => X(0.13 + 0.77 * (x - lo) / (hi - lo)), py = y => Y(0.64 + 0.27 * (y - low) / (high - low));
      p.line(px(lo), py(0 < low ? low : 0), px(hi), py(0 < low ? low : 0), { color: C.dim, width: 1 });
      p.path(MathX.linspace(lo, hi, 121).map(t => [px(t), py(r.f(t))]), { color: C.blue, width: 3 });
      const tangentStart = kink && r.t > 0 ? 0 : lo;
      if (r.truth !== null) p.line(px(tangentStart), py(r.f(r.t) + r.truth * (tangentStart - r.t)), px(hi), py(r.f(r.t) + r.truth * (hi - r.t)), { color: C.pink, width: 1.5, dash: [5, 4] });
      if (stage >= 1) {
        p.line(px(r.t), py(r.f(r.t)), px(r.t + r.h), py(r.f(r.t + r.h)), { color: C.orange, width: 4 });
        p.dot(px(r.t + r.h), py(r.f(r.t + r.h)), { color: C.orange, r: 5 });
      }
      if (stage >= 2) {
        p.line(px(r.t - r.h), py(r.f(r.t - r.h)), px(r.t + r.h), py(r.f(r.t + r.h)), { color: C.teal, width: 2 });
        p.dot(px(r.t - r.h), py(r.f(r.t - r.h)), { color: C.teal, r: 5 });
      }
      p.dot(px(r.t), py(r.f(r.t)), { color: C.yellow, r: 4 });
      p.text(kink ? 'ReLU: max(0, t)' : 'f(t) = 1 / (1 + t²)', X(0.13), Y(0.96), { color: C.blue, size: 14 });
      p.text('t = ' + (kink ? sci(r.t) : '0.7'), px(r.t), Y(0.59), { color: C.yellow, align: 'center', size: 12 });
      if (stage === 0) return;
      if (kink) {
        // There is no derivative at zero, so do not invent an error curve there.
        const xx = u => X(0.13 + 0.77 * (u + 1.5) / 3), yy = u => Y(0.16 + 0.30 * u);
        p.line(xx(-1.5), yy(0), xx(1.5), yy(0), { color: C.dim, width: 1 });
        p.path([[-1.5, 0], [0, 0], null, [0, 1], [1.5, 1]].map(q => q && [xx(q[0]), yy(q[1])]), { color: C.pink, dash: [5, 4] });
        [0, 1].forEach(v => { p.dot(xx(0), yy(v), { color: C.bg, r: 4 }); p.dot(xx(0), yy(v), { color: C.pink, r: 4, ring: true }); });
        p.path(MathX.linspace(-1.5, 1.5, 101).map(u => [xx(u), yy(MathX.derivative(relu, u * r.h, r.h))]), { color: C.teal, width: 3 });
        const u = r.t / r.h;
        if (Math.abs(u) <= 1.5) p.dot(xx(u), yy(r.central), { color: C.yellow, r: 6 });
        p.text('left slope 0', xx(-1.5), yy(0), { color: C.pink, dy: -18, size: 12 });
        p.text('right slope 1', xx(1.5), yy(1), { color: C.pink, align: 'right', dy: -18, size: 12 });
        p.text(Math.abs(u) > 1.5 ? 't / h is beyond this panel: stencil stays on the right branch' : 'position t / h: −1.5 to +1.5', X(0.5), Y(0.07), { color: C.dim, align: 'center', size: 12 });
        return;
      }
      const xx = a => X(0.13 + 0.77 * (a + 16) / 15), yy = a => Y(0.16 + 0.34 * (a + 18) / 19);
      const point = (a, error) => error > 0 ? [xx(a), yy(MathX.clamp(Math.log10(error), -18, 1))] : null;
      const powers = { '-16': '10⁻¹⁶', '-8': '10⁻⁸', '-1': '10⁻¹', '0': '10⁰' };
      [-16, -8, -1].forEach(a => { p.line(xx(a), yy(-18), xx(a), yy(1), { color: C.grid, width: 1 }); p.text(powers[a], xx(a), yy(-18), { color: C.dim, align: 'center', dy: 15, size: 11 }); });
      [-16, 0].forEach(a => { p.line(xx(-16), yy(a), xx(-1), yy(a), { color: C.grid, width: 1 }); p.text(powers[a], xx(-16), yy(a), { color: C.dim, align: 'right', dx: -8, size: 11 }); });
      p.path(sweep.map(q => point(q.logh, q.ef)), { color: C.orange, width: 1.5 });
      if (stage >= 2) p.path(sweep.map(q => point(q.logh, q.ec)), { color: C.teal, width: 1.5 });
      if (stage >= 3) {
        // Short reference segments show powers only where those models are relevant.
        [[-4, -1, a => Math.abs((6 * 0.49 - 2) / 1.49 ** 3) / 2 * 10 ** a, C.orange], [-5, -1, a => Math.abs(24 * 0.7 * 0.51 / 1.49 ** 4) / 6 * 10 ** (2 * a), C.teal], [-15, -8, a => Number.EPSILON * smooth(0.7) / 10 ** a, C.dim]].forEach(([a, z, f, color]) => p.path(MathX.linspace(a, z, 30).map(t => point(t, f(t))), { color, width: 1, dash: [4, 5] }));
      }
      [r.ef, ...(stage >= 2 ? [r.ec] : [])].forEach((error, i) => { const q = point(s.logh, error); if (q) p.dot(q[0], q[1], { color: i ? C.teal : C.orange, r: 6, ring: true }); });
      p.text('|estimate − f′| · orange forward · teal central', X(0.13), Y(0.54), { color: C.text, size: 12 });
      p.text('step h → · logarithmic axes · zero errors omitted', X(0.5), Y(0.06), { color: C.dim, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'h', value: s => sci(result(s).h) },
      { label: 'f′(t)', value: s => { const r = result(s); return r.truth === null ? 'undefined at the kink' : Viz.fmt(r.truth, 6).replace(/-/g, '−'); } },
      { label: 'forward estimate', value: s => result(s).forward, digits: 6 },
      { label: 'central estimate', value: s => result(s).central, digits: 6 },
      { label: '|forward − f′|', value: s => { const r = result(s); return r.truth === null ? 'undefined' : sci(r.ef); } },
      { label: '|central − f′|', value: s => { const r = result(s); return r.truth === null ? 'undefined' : sci(r.ec); } }
    ],
    steps: [
      { title: 'How small should the step be?', see: 'The blue curve is the lesson’s f(t) = 1/(1 + t²), with the yellow point at t = 0.7. The pink dashed tangent has the true slope there. Can shrinking the secant step always improve a derivative estimate?', say: 'a smaller step reduces truncation, but floating point arithmetic also matters.', enter(api) { begin(api, 0, -1); } },
      { title: 'Use one side', see: 'The orange secant uses the point and its right neighbour. The lower orange curve measures absolute error in ordinary double precision over many step sizes; both axes are logarithmic. On its right arm the error approaches a power of h with exponent 1.', say: 'the leading forward difference error is proportional to the step when the second derivative is nonzero.', enter(api) { begin(api, 1, -1, -3); } },
      { title: 'Use both sides', see: 'The teal secant joins equal steps on either side of the fixed point. Its teal error curve falls faster along the right arm, with exponent 2, because the quadratic Taylor terms cancel. On the fixed upper scale the stencil points merge as h shrinks; the read-outs retain their slopes.', say: 'symmetry removes the leading error term, leaving a term proportional to h squared.', enter(api) { begin(api, 2, -1, -5); } },
      { title: 'Go past the valley', see: 'The highlighted points move left as h shrinks. Dashed guides have slopes 1, 2 and −1 from left-to-right log coordinates; the grey rounding guide is a scale model, not a bound. The measured curves are jagged and eventually rise, so the smallest step need not give the best check.', say: 'truncation falls and rounding grows, so I sweep the step rather than trust the smallest one.', enter(api) { begin(api, 3, -5, -16); } },
      { title: 'A kink has no derivative', see: 'The blue function is now ReLU at t = 0 with h = 0.0001; the upper view rescales to the stencil. The teal symmetric secant gives 0.500000, between the branch slopes 0 and 1, while the orange forward slope is 1. The lower teal ramp shows the central estimate against position divided by h; pink marks the actual branch slopes and leaves the kink open.', say: 'a symmetric difference at a kink can exist even though the derivative does not.', enter(api) { begin(api, 3, -4, -4, 'relu', 0); } },
      { title: 'A nearby smooth point can fail the check', see: 'Move to t = 0.00002, keeping h = 0.0001. The teal stencil still straddles zero and gives 0.600000, although the branch derivative at the yellow point is 1. This is a false alarm caused by crossing the kink.', say: 'the stencil must stay on the smooth branch whose derivative I am checking.', enter(api) { begin(api, 3, -4, -4, 'relu', 2e-5); } },
      { title: 'Match the stencil to the question', see: 'Shrink h to 0.000001 at the same point. Both ends now lie on the positive branch, and the central estimate is 1.000000; the point lies beyond the lower ramp’s displayed range. The smooth model A h² + B/h applies only on a smooth interval: first check the domain and kinks, then sweep h.', say: 'a gradient audit needs a valid smooth stencil and a range of step sizes.', enter(api) { begin(api, 3, -4, -6, 'relu', 2e-5); } }
    ],
    controls: [
      { key: 'logh', label: 'log₁₀ h (move left to shrink h)', min: -16, max: -1, step: 0.05, digits: 2, change(api) { api.set({ stage: 3 }); } },
      { key: 'kind', label: 'function', type: 'choice', options: [['smooth', '1/(1 + t²) at 0.7'], ['relu', 'ReLU near zero']], change(api) { api.set({ stage: 3, logh: api.state.kind === 'relu' ? -4 : -1 }); } },
      { key: 't', label: 'ReLU point t', type: 'choice', options: [['0', '0: the kink'], ['0.00002', '0.00002: positive branch']], change(api) { api.set({ t: Number(api.state.t) }); } }
    ],
    predict: [
      { q: 'In the smooth truncation model E(h) = A h² with A > 0, what is E(h)/E(h/2)?', answer: 4, tol: 0.0005, digits: 0, explain: 'E(h/2) = A h²/4. Dividing E(h) by E(h/2) gives 4; measured float errors only approach this ratio in the truncation regime.', reveal(api) { begin(api, 2, -2, -2 - Math.log10(2)); } },
      { q: 'For ReLU at t = 0.00002 with h = 0.0001, what central slope do the two endpoints give?', answer: 0.6, tol: 0.0005, digits: 1, explain: 'The endpoint values are 0.00012 and 0. Their difference divided by 0.0002 is 0.6, whereas the derivative at this positive point is 1.', reveal(api) { begin(api, 3, -4, -4, 'relu', 2e-5); } }
    ]
  });
})();

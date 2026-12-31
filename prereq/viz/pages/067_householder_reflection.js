/* Lesson 067: subtract the normal component twice; choose the target sign to avoid cancellation. */
(function () {
  'use strict';
  const C = Viz.colors, workedAngle = Math.atan2(4, 3) * 180 / Math.PI;
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1];
  const pair = v => '(' + v.map(x => Viz.fmt(x, 6).replace(/-/g, '−')).join(', ') + ')';
  const sci = x => x.toExponential(6).replace(/-/g, '−');
  function geometry(s) {
    const theta = s.angle * Math.PI / 180;
    const x = s.mode === 'mirror' ? [3, 1] : s.mode === 'tiny' ? [1, 2 ** -30] : s.angle === workedAngle ? [3, 4] : [5 * Math.cos(theta), 5 * Math.sin(theta)];
    const rho = Math.hypot(...x), sign = x[0] >= 0 ? 1 : -1, alpha = (s.same ? sign : -sign) * rho;
    const v = s.mode === 'mirror' ? [1, 2] : [x[0] - alpha, x[1]], vv = dot(v, v);
    const along = vv ? v.map(t => dot(v, x) / vv * t) : [0, 0];
    const foot = x.map((t, i) => t - along[i]), reflected = x.map((t, i) => t - 2 * along[i]);
    return { x, rho, alpha, v, vv, along, foot, reflected };
  }
  Viz.page({
    view: { xmin: -1.3, xmax: 1.3, ymin: -1.3, ymax: 1.3, equal: true },
    state: { mode: 'mirror', angle: workedAngle, same: false, stage: 0, travel: 0 },
    draw(p, s) {
      const d = geometry(s), b = p.bounds(), stage = MathX.clamp(Math.round(s.stage), 0, 3), t = MathX.clamp(s.travel, 0, 1);
      const scale = v => v.map(x => x / d.rho), x = scale(d.x), foot = scale(d.foot), out = scale(d.reflected), v = scale(d.v);
      const name = s.mode === 'mirror' ? 'z' : 'x', arrow = (a, z, color, extra) => p.arrow(...a, ...z, Object.assign({ color, width: 3 }, extra));
      p.clear().grid({ step: 0.5 }).axes({ ticks: false });
      p.text('geometry in units of ‖' + name + '‖', (b.xmin + b.xmax) / 2, b.ymax - 0.07 * (b.ymax - b.ymin), { color: C.dim, align: 'center' });
      if (stage >= 3) p.circle(0, 0, 1, { color: C.dim, dash: [3, 5], width: 1 });
      if (stage >= 1 && d.vv > 0) {
        const vn = Math.hypot(...v), n = v.map(z => z / vn), mirror = [-n[1], n[0]];
        p.line(-1.08 * mirror[0], -1.08 * mirror[1], 1.08 * mirror[0], 1.08 * mirror[1], { color: C.dim, dash: [7, 5], width: 2 });
        if (s.mode === 'mirror') arrow([0, 0], v, C.yellow);
        else {
          const target = [d.alpha / d.rho, 0], shift = mirror.map(z => 0.10 * z);
          const a = target.map((z, i) => z + shift[i]), z = x.map((z, i) => z + shift[i]);
          p.line(...target, ...a, { color: C.dim, width: 1, dash: [2, 3] });
          p.line(...x, ...z, { color: C.dim, width: 1, dash: [2, 3] });
          arrow(a, z, C.yellow, { width: 2 });
        }
      }
      if (stage >= 2) {
        p.line(...x, ...(stage >= 3 ? out : foot), { color: C.teal, dash: [3, 4], width: 1.5 });
        p.dot(...foot, { color: C.teal, r: 5 });
      }
      arrow([0, 0], x, C.blue);
      p.dot(...x, { color: C.blue, r: 5 });
      if (stage >= 3) {
        const moving = x.map((z, i) => MathX.lerp(z, out[i], t));
        arrow([0, 0], moving, C.orange);
        p.dot(...moving, { color: C.orange, r: 6, ring: t < 1 });
      }
      if (s.mode !== 'mirror' && stage >= 1) [-1, 1].forEach(z => p.dot(z, 0, { color: C.dim, ring: true, r: 9 }));
      const left = b.xmin + 0.08 * (b.xmax - b.xmin), bottom = b.ymin + 0.09 * (b.ymax - b.ymin);
      p.text(name + ' (input)', left, bottom + 0.10 * (b.ymax - b.ymin), { color: C.blue });
      if (stage >= 1) p.text(s.mode === 'mirror' ? 'v (normal) · grey line ⟂ v' : 'v (offset normal) · grey mirror ⟂ v', left, bottom + 0.05 * (b.ymax - b.ymin), { color: C.yellow });
      if (stage >= 2) p.text('teal dot: part in mirror', left, bottom, { color: C.teal });
      if (stage >= 3) p.text(t < 1 ? 'subtracting the normal part' : 'H' + name + ' (image)', b.xmax - 0.08 * (b.xmax - b.xmin), bottom, { color: C.orange, align: 'right' });
      if (d.vv === 0 && stage >= 1) p.text('v = 0: use the identity', 0, 0.35, { color: C.yellow, align: 'center' });
    },
    readouts: [
      { label: 'input z or x', value: s => s.mode === 'tiny' ? '(1, 2⁻³⁰)' : pair(geometry(s).x) },
      { label: 'normal v', value: s => s.stage >= 1 ? (s.mode === 'tiny' ? geometry(s).v.map(sci).join(', ') : pair(geometry(s).v)) : 'build the mirror next' },
      { label: '‖v‖', value: s => s.stage >= 1 ? sci(Math.hypot(...geometry(s).v)) : '—' },
      { label: 'lengths ‖input‖, ‖image‖', value: s => { const d = geometry(s); return s.stage >= 3 ? pair([d.rho, Math.hypot(...d.reflected)]) : Viz.fmt(d.rho, 6); } },
      { label: 'computed Hz or Hx', value: s => s.stage >= 3 ? (s.mode === 'tiny' ? geometry(s).reflected.map(sci).join(', ') : pair(geometry(s).reflected)) : 'subtract twice to reflect' },
      { label: 'axis target α; tail |(Hx)₂|', value: s => s.mode === 'mirror' ? 'fixed mirror: no axis target' : Viz.fmt(geometry(s).alpha, 6).replace(/-/g, '−') + '; ' + sci(Math.abs(geometry(s).reflected[1])) },
      { label: 'same-sign v₁ without cancellation', value: s => s.mode === 'tiny' ? sci(-(2 ** -60) / (1 + geometry(s).rho)) : 'for x = (1, t): −t²/(1 + ρ)' }
    ],
    steps: [
      { title: 'What does a mirror do to a vector?', see: 'The blue vector is the lesson’s z = (3, 1). How can one direction specify a mirror that changes z while preserving its length? Geometry is drawn in units of the input length; read-outs retain the original coordinates.', say: 'A reflection should change direction without changing length.',
        enter(api) { api.set({ mode: 'mirror', angle: workedAngle, same: false, stage: 0, travel: 0 }); } },
      { title: 'Subtract the normal part once', see: 'The yellow normal v = (1, 2) fixes the grey mirror line perpendicular to it. The teal dot (2, −1) is the part of z in the mirror; the segment from the blue tip to that dot removes the normal part (1, 2). One subtraction is a projection, not yet a reflection.', say: 'I remove the part along v once to reach the mirror.',
        enter(api) { api.set({ mode: 'mirror', angle: workedAngle, same: false, stage: 2, travel: 0 }); } },
      { title: 'Subtract the same part again', see: 'The orange construction tip moves from z through the teal dot to Hz = (1, −3). The grey circle contains both endpoints: their squared lengths are 10 and 10. Intermediate tips show the subtraction path; only its endpoint is the reflected vector.', say: 'Subtracting the normal part twice reflects the vector.',
        enter(api) { api.set({ mode: 'mirror', angle: workedAngle, same: false, stage: 3, travel: 0 }); api.animate({ travel: 1 }, 2600, 'inOut'); } },
      { title: 'Build a mirror for an axis target', see: 'Now the blue input is the lesson’s x = (3, 4), of length 5. Choose α = −5: the normal v = x − αe₁ = (8, 4) joins that target to x, and the orange image reaches (−5, 0). The yellow normal is drawn beside that segment with dotted endpoint guides to keep it visible. The grey rings mark the two possible axis targets.', say: 'The difference between x and its target is the mirror normal.',
        enter(api) { api.set({ mode: 'axis', angle: workedAngle, same: false, stage: 3, travel: 0 }); api.animate({ travel: 1 }, 2200, 'inOut'); } },
      { title: 'The other sign also works on paper', see: 'Keep x = (3, 4), but choose α = 5. The yellow normal becomes (−2, 4), and the orange image reaches (5, 0). Both targets have length 5; the sign switch chooses which mirror to build.', say: 'Both signs preserve the length and remove the second coordinate in exact arithmetic.',
        enter(api) { api.set({ mode: 'axis', angle: workedAngle, same: true, stage: 3, travel: 0 }); api.animate({ travel: 1 }, 2200, 'inOut'); } },
      { title: 'Watch the same-sign normal shrink', see: 'The angle moves toward the positive first axis while the input length stays 5. With the same-sign target, x and its target nearly coincide, so the yellow v becomes tiny and its first entry subtracts nearly equal numbers. Switch the sign to compare the long normal; at exact coincidence v = 0, so use the identity.', say: 'The same-sign normal shrinks as x approaches its target.',
        enter(api) { api.set({ mode: 'axis', angle: workedAngle, same: true, stage: 3, travel: 1 }); api.animate({ angle: 0.1 }, 3000, 'inOut'); } },
      { title: 'Rounding loses the small coordinate', see: 'Use the lesson’s x = (1, 2⁻³⁰) with the same-sign target. The stored norm is 1, so v₁ computes as 0 and the image’s second coordinate is −2⁻³⁰ instead of 0. That miss is too small to see at this scale; the read-outs show it and the nonzero rationalized v₁.', say: 'A computed zero can hide a small nonzero exact coordinate.',
        enter(api) { api.set({ mode: 'tiny', angle: workedAngle, same: true, stage: 3, travel: 1 }); } },
      { title: 'Choose the sign that adds magnitudes', see: 'For the same tiny-tail input, the opposite sign forms v₁ = 1 + 1 = 2 in stored arithmetic and the computed image is (−1, 0). The yellow normal spans the picture again. The lesson’s rule α = −sgn(x₁)‖x‖ makes v = x − αe₁ avoid the cancelling first-coordinate difference, with sgn(0) taken as +1.', say: 'Choose alpha opposite in sign to the first coordinate, then subtract the normal component twice.',
        enter(api) { api.set({ mode: 'tiny', angle: workedAngle, same: false, stage: 3, travel: 0 }); api.animate({ travel: 1 }, 2000, 'inOut'); } }
    ],
    controls: [
      { key: 'mode', label: 'lesson example', type: 'choice', options: [['mirror', 'z = (3, 1), fixed v = (1, 2)'], ['axis', 'axis target, ‖x‖ = 5'], ['tiny', 'x = (1, 2⁻³⁰), rounding example']], change(api) { api.set({ stage: 3, travel: 1 }); } },
      { key: 'angle', label: 'angle of x (degrees; selects axis example)', min: -180, max: 180, step: 0.1, digits: 1, change(api) { api.set({ mode: 'axis', stage: 3, travel: 1 }); } },
      { key: 'same', label: 'same-sign target (axis examples only)', type: 'check', change(api) { api.set({ travel: 1 }); } }
    ],
    predict: [
      { q: 'Reflect z = (3, 1) using v = (1, 2). What is the second coordinate of Hz?', answer: -3, tol: 0.001, digits: 0,
        explain: 'vᵀz = 5 and vᵀv = 5, so the coefficient is 2 × 5/5 = 2. The second coordinate is 1 − 2 × 2 = −3.', reveal(api) { api.set({ mode: 'mirror', angle: workedAngle, same: false, stage: 3, travel: 0 }); api.animate({ travel: 1 }, 1800, 'inOut'); } },
      { q: 'For x = (3, 4), choose the opposite-sign target. What is the first coordinate v₁ of v = x − αe₁?', answer: 8, tol: 0.001, digits: 0,
        explain: '‖x‖ = √(3² + 4²) = 5, so α = −5. Then v₁ = 3 − (−5) = 8.', reveal(api) { api.set({ mode: 'axis', angle: workedAngle, same: false, stage: 3, travel: 1 }); } }
    ]
  });
})();

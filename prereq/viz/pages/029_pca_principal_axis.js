/* Lesson 029: its three centered rows, with sample and per-observation variances kept distinct. */
(function () {
  'use strict';
  const colors = Viz.colors, C = [[-2, -2], [0, 2], [2, 0]], m = C.length, M = MathX.mat2;
  const S = [0, 1].map(i => [0, 1].map(j => C.reduce((sum, row) => sum + row[i] * row[j], 0) / (m - 1)));
  const eigen = M.eig(S), q1 = eigen.vectors[0], best = Math.atan2(q1[1], q1[0]) * 180 / Math.PI;
  const total = C.reduce((sum, row) => sum + row[0] ** 2 + row[1] ** 2, 0) / m;
  const direction = s => [Math.cos(s.phi * Math.PI / 180), Math.sin(s.phi * Math.PI / 180)];
  const scores = s => C.map(row => row[0] * direction(s)[0] + row[1] * direction(s)[1]);
  const kept = s => MathX.variance(scores(s));
  const mse = s => {
    const v = direction(s), z = scores(s);
    return MathX.mean(C.map((row, i) => (row[0] - z[i] * v[0]) ** 2 + (row[1] - z[i] * v[1]) ** 2));
  };
  const base = { phi: 0, line: false, drop: 0, partition: false, compare: false, explore: false };
  const enter = (api, values, target) => { api.set(Object.assign({}, base, values)); if (target) api.animate(target, 1800, 'inOut'); };

  Viz.page({
    view: { xmin: -3.8, xmax: 3.8, ymin: -4.2, ymax: 3.8, equal: true },
    state: Object.assign({}, base),
    draw(p, s) {
      p.clear().grid({ step: 1 }).axes({ step: 1, ticks: false, xlabel: 'feature 0', ylabel: 'feature 1' });
      const v = direction(s), z = scores(s), L = 3.05;
      if (s.line) {
        p.line(-L * v[0], -L * v[1], L * v[0], L * v[1], { color: colors.teal, width: 2 });
        p.arrow(0, 0, ...v, { color: colors.teal, width: 2 });
        p.text('v', L * v[0], L * v[1], { color: colors.teal, dx: 12, dy: 14 });
      }
      if (s.drop > 0) C.forEach((row, i) => {
        const foot = [z[i] * v[0], z[i] * v[1]], moving = row.map((x, j) => MathX.lerp(x, foot[j], s.drop));
        p.line(...row, ...moving, { color: colors.orange, dash: [4, 4], width: 1.4 });
        // Rings distinguish projected points from observations when they coincide.
        p.dot(...moving, { color: colors.teal, r: 8, ring: true });
      });
      C.forEach((row, i) => {
        p.dot(...row, { color: colors.blue, r: 4 });
        p.text('c' + ['₀', '₁', '₂'][i], ...row, { color: colors.blue, dx: i === 0 ? -12 : 12, dy: -14, align: i === 0 ? 'right' : 'left' });
      });
      p.dot(0, 0, { color: colors.dim, r: 3 });
      if (s.partition) {
        const width = 5.6, split = width * kept(s) / total;
        p.rect(-2.8, -3.5, split, 0.25, { fill: colors.teal, fillAlpha: 0.7, width: 0 });
        p.rect(-2.8 + split, -3.5, width - split, 0.25, { fill: colors.orange, fillAlpha: 0.7, width: 0 });
        p.text('kept + lost = total', 0, -3.85, { color: colors.dim, align: 'center' });
      }
      if (s.compare) {
        p.arrow(0, 0, ...q1, { color: colors.yellow, width: 4, head: 9 });
        p.text('q₁', ...q1, { color: colors.yellow, dx: -18, dy: -18, align: 'right' });
      }
    },
    readouts: [
      { label: 'angle φ (degrees)', value: s => s.phi, digits: 3 },
      { label: 'variance of Cv (divide by m)', value: s => s.drop ? kept(s) : 'project first', digits: 6 },
      { label: 'perpendicular MSE (divide by m)', value: s => s.drop ? mse(s) : 'project first', digits: 6 },
      { label: 'sum = total variance (divide by m)', value: s => s.drop ? kept(s) + mse(s) : 'project first', digits: 6 },
      { label: 'lesson: vᵀSv (divide by m − 1)', value: s => s.drop ? kept(s) * m / (m - 1) : 'project first', digits: 6 },
      { label: 'q₁ angle; λ₁', value: s => s.compare ? Viz.fmt(best, 3) + '°; ' + Viz.fmt(eigen.values[0], 6) : 'compare in the last step' },
      { label: 'your line’s angle error (degrees)', value: s => s.compare ? Math.acos(MathX.clamp(Math.abs(Math.cos((s.phi - best) * Math.PI / 180)), 0, 1)) * 180 / Math.PI : 'compare in the last step', digits: 3 }
    ],
    steps: [
      { title: 'Which line keeps the most variation?', see: 'The blue dots are the lesson’s centered rows c₀ = (−2, −2), c₁ = (0, 2), c₂ = (2, 0). Their mean is the grey origin. Which line through that mean keeps the most variation when the points are projected onto it?',
        say: 'Which line through the mean keeps the most variation?', enter(api) { enter(api, {}); } },
      { title: 'Choose a unit direction', see: 'The teal line goes through the origin in direction v = (1, 0). The short teal arrow has unit length and chooses the positive direction along the line. The data stay fixed while the angle slider turns this line.',
        say: 'The direction has length one; the data stay fixed.', enter(api) { enter(api, { line: true }); } },
      { title: 'Drop perpendiculars onto the line', see: 'Teal rings move from the blue observations to their projections, joined by orange perpendicular segments. At the end the scores Cv are −2, 0, 2, and each ring is the score times v. The blue point on the line stays inside its teal ring because its perpendicular distance is zero.',
        say: 'A score is a signed coordinate; its projected point is that score times the unit direction.',
        enter(api) { enter(api, { line: true }, { drop: 1 }); } },
      { title: 'Kept variation and lost variation', see: 'The bar splits the total squared distance from the mean into teal projection and orange perpendicular parts. Dividing both parts by m = 3 gives projection variance plus perpendicular MSE equal to 16/3. The lesson instead divides by m − 1 = 2: its sample projected variance vᵀSv and discarded share sum to trace(S) = 8. Both conventions choose the same best line.',
        say: 'Use the same denominator for the kept and lost parts before adding them.', enter(api) { enter(api, { line: true, drop: 1, partition: true }); } },
      { title: 'Turn to the hand calculation', see: 'The teal line turns to v = (3/5, 4/5); the orange perpendiculars and the bar change with it. The lesson’s sample projected variance is now 148/25 = 5.920000. With the common divisor m, the read-outs are 3.946667 kept and 1.386667 lost, rounded from 296/75 and 104/75.',
        say: 'Turning the line changes how much variation is kept, but does not change the total.',
        enter(api) { enter(api, { line: true, drop: 1, partition: true }, { phi: Math.atan2(4, 3) * 180 / Math.PI }); } },
      { title: 'A poor direction loses more', see: 'The teal line turns to φ = 135 degrees, where its sample projected variance is 2. The orange share grows: the perpendicular MSE is 4. The blue data have not changed; choosing a direction can discard much of their variation.',
        say: 'A poor direction keeps less and loses more.', enter(api) { enter(api, { phi: 90, line: true, drop: 1, partition: true }, { phi: 135 }); } },
      { title: 'Find your best line, then compare with q₁', see: 'Use φ to maximize the teal share and minimize the orange share; write down your best angle. Then press Compare my line: the yellow unit arrow reveals q₁, the top eigenvector of S, and the read-outs compare your angle with its line. PCA chooses q₁ because vᵀSv ≤ λ₁, with equality along that principal axis. Opposite directions describe the same line.',
        say: 'The first principal axis maximizes projected variance and minimizes perpendicular error.',
        enter(api) { enter(api, { phi: 20, line: true, drop: 1, partition: true, explore: true }); } }
    ],
    controls: [
      { key: 'phi', label: 'line angle φ (degrees)', min: 0, max: 180, step: 0.1, digits: 3,
        change(api) { api.set({ line: true, drop: 1, partition: true }); } },
      { type: 'button', label: 'Compare my line (last step)', click(api) { if (api.state.explore) api.set({ compare: true }); } }
    ],
    predict: [
      { q: 'Before projecting: for v = (1, 0), the scores of the three rows are −2, 0, 2. What is their sample variance, dividing by m − 1?', answer: 4, tol: 0.005, digits: 0,
        explain: 'The mean is 0. The sample variance is (4 + 0 + 4)/(3 − 1) = 4.',
        reveal(api) { enter(api, { line: true, drop: 1, partition: true }); } },
      { q: 'Before turning: for v = (3/5, 4/5), the squared scores sum to 296/25 and the total squared size is 16. What is the perpendicular MSE, dividing by m = 3?', answer: 104 / 75, tol: 0.000005, digits: 6,
        explain: 'The lost squared size is 16 − 296/25 = 104/25. Divide by 3 to get 104/75, which rounds to 1.386667.',
        reveal(api) { enter(api, { phi: Math.atan2(4, 3) * 180 / Math.PI, line: true, drop: 1, partition: true }); } }
    ]
  });
})();

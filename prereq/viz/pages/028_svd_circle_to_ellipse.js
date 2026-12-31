/* Lesson 028: A = [[3, 0], [4, 5]], with the lesson's signs for its singular vectors. */
(function () {
  'use strict';
  const C = Viz.colors, M = MathX.mat2, A = [[3, 0], [4, 5]], svd = M.svd(A);
  const v1 = [svd.V[0][0], svd.V[1][0]], v2 = [svd.V[0][1], svd.V[1][1]];
  const turnV = -Math.atan2(v1[1], v1[0]), turnU = Math.atan2(svd.U[1][0], svd.U[0][0]);
  const circle = MathX.linspace(0, 2 * Math.PI, 181).map(t => [Math.cos(t), Math.sin(t)]);
  // These factors both have determinant +1. Interpolate their angles, not their matrix entries.
  const transform = s => {
    const a = MathX.clamp(s.progress, 0, 1), b = MathX.clamp(s.progress - 1, 0, 1), c = MathX.clamp(s.progress - 2, 0, 1);
    const D = [[MathX.lerp(1, svd.s[0], b), 0], [0, MathX.lerp(1, svd.s[1], b)]];
    return M.mul(M.rotation(c * turnU), M.mul(D, M.rotation(a * turnV)));
  };
  const enter = (api, progress, vectors, probe, end) => {
    api.set({ progress, vectors, probe }); if (end !== undefined) api.animate({ progress: end }, 2200, 'inOut');
  };

  Viz.page({
    view: { xmin: -1.8, xmax: 1.8, ymin: -1.8, ymax: 1.8, equal: true },
    state: { progress: 0, vectors: false, probe: false },
    draw(p, s) {
      const T = transform(s), radius = MathX.lerp(1.8, 8, MathX.clamp(s.progress - 1, 0, 1));
      p.setView({ xmin: -radius, xmax: radius, ymin: -radius, ymax: radius, equal: true });
      p.clear().grid({ step: radius > 3 ? 2 : 0.5 }).axes({ step: radius > 3 ? 2 : 0.5 });
      p.path(circle.map(v => M.apply(T, v)), { color: C.blue, width: 3 });
      const heading = s.progress === 0 ? 'unit circle' : s.progress < 1 ? 'applying Vᵀ' : s.progress === 1 ? 'after Vᵀ' : s.progress < 2 ? 'applying Σ' : s.progress === 2 ? 'after ΣVᵀ' : s.progress < 3 ? 'applying U' : 'after A = UΣVᵀ';
      p.text(heading, -0.92 * radius, 0.91 * radius, { color: C.blue, dy: -8 });
      if (s.vectors) [v1, v2].forEach((v, i) => {
        const q = M.apply(T, v), color = i === 0 ? C.teal : C.orange;
        const name = s.progress === 0 ? ['v₁', 'v₂'][i] : s.progress === 1 ? ['e₁', 'e₂'][i] : s.progress === 2 ? ['σ₁e₁', 'σ₂e₂'][i] : s.progress === 3 ? ['σ₁u₁', 'σ₂u₂'][i] : ['image of v₁', 'image of v₂'][i];
        p.arrow(0, 0, ...q, { color, width: 2.5 }); p.dot(...q, { color, r: 4 });
        const left = q[0] < -0.1 || q[0] > radius * 0.55;
        p.text(name, ...q, { color, dx: left ? -12 : 12, dy: i === 0 ? -15 : 16, align: left ? 'right' : 'left' });
      });
      if (s.probe) {
        const q = M.apply(T, [1, 0]); p.arrow(0, 0, ...q, { color: C.purple, dash: [5, 4] });
        p.text(s.progress === 3 ? 'Ax = (3, 4)' : 'image of x', ...q, { color: C.purple, dx: 12, dy: 12 });
      }
    },
    readouts: [
      { label: 'A', value: () => '[[3, 0], [4, 5]]' },
      { label: 'σ₁ (long half-axis)', value: s => s.progress >= 2 ? svd.s[0] : 'stretch first', digits: 6 },
      { label: 'σ₂ (short half-axis)', value: s => s.progress >= 2 ? svd.s[1] : 'stretch first', digits: 6 },
      { label: 'σ₁σ₂', value: s => s.progress >= 2 ? svd.s[0] * svd.s[1] : 'predict first', digits: 6 },
      { label: '|det A|', value: s => s.progress >= 3 ? Math.abs(M.det(A)) : 'finish the moves', digits: 6 },
      { label: 'det Vᵀ, det U', value: () => Viz.fmt(M.det(svd.V), 0) + ', ' + Viz.fmt(M.det(svd.U), 0) },
      { label: 'current length of image of x', value: s => s.probe ? Math.hypot(...M.apply(transform(s), [1, 0])) : 'add x in the last step', digits: 6 }
    ],
    steps: [
      { title: 'What does A do to a circle?', see: 'The blue curve is the unit circle of input vectors for A = [[3, 0], [4, 5]]. What shape will these vectors trace after A acts on them? The grid uses equal horizontal and vertical scales.',
        say: 'What does this matrix do to all unit input vectors?', enter(api) { enter(api, 0, false, false); } },
      { title: 'Mark the special input directions', see: 'The teal arrow is v₁ = (1, 1)/√2; the orange arrow is v₂ = (−1, 1)/√2. These perpendicular unit vectors are the right singular vectors of A. Their images under A will also be perpendicular.',
        say: 'The right singular vectors are perpendicular input directions with perpendicular images.', enter(api) { enter(api, 0, true, false); } },
      { title: 'Vᵀ turns the directions onto the axes', see: 'The blue circle turns with its marked teal and orange arrows through 45 degrees clockwise. Vᵀ sends v₁ to the horizontal unit vector e₁ and v₂ to the vertical unit vector e₂. Here det Vᵀ = 1, so this move is a rotation; determinant −1 would mean a reflection.',
        say: 'V transpose changes to the input singular vector coordinates without changing lengths.', enter(api) { enter(api, 0, true, false, 1); } },
      { title: 'Σ stretches the axes', see: 'The blue circle stretches into an ellipse: the teal half-axis grows to σ₁ = 3√5 and the orange half-axis to σ₂ = √5. The view widens during the stretch; the grid numbers still measure the same units on both axes. No turning occurs in this move.',
        say: 'Sigma stretches the horizontal and vertical coordinates by the singular values.', enter(api) { enter(api, 1, true, false, 2); } },
      { title: 'U turns the ellipse into place', see: 'U rotates the blue ellipse anticlockwise while keeping its half-axis lengths fixed. The teal arrow ends at σ₁u₁ = (3, 9)/√2, and the orange arrow at σ₂u₂ = (−3, 1)/√2. Here det U = 1, so this move also is a rotation; an orthogonal factor with determinant −1 would reflect.',
        say: 'U sets the output directions without changing the singular values.', enter(api) { enter(api, 2, true, false, 3); } },
      { title: 'The factors rebuild the original map', see: 'The purple arrow adds the image of x = (1, 0): Ax = (3, 4), of length 5, between the two singular values. Thus not every unit input gets the longest stretch. The blue ellipse is A = UΣVᵀ acting on the circle, with area multiplied by σ₁σ₂ = |det A| = 15.',
        say: 'A equals U sigma V transpose; the singular values give the longest and shortest stretches.', enter(api) { enter(api, 3, true, true); } }
    ],
    controls: [
      { key: 'progress', label: 'moves: 0 start, 1 Vᵀ, 2 Σ, 3 U', min: 0, max: 3, step: 0.01, digits: 2,
        change(api) { api.set({ vectors: true }); } },
      { key: 'probe', label: 'follow the unit input x = (1, 0)', type: 'check' }
    ],
    predict: [
      { q: 'Before the stretch: AᵀA has eigenvalues 45 and 5. What is σ₁σ₂?', answer: 15, tol: 0.005, digits: 0,
        explain: '√45 × √5 = √225 = 15. The determinant check is 3 × 5 − 0 × 4 = 15.', reveal(api) { enter(api, 1, true, false, 2); } },
      { q: 'Before following x = (1, 0): what is the length of Ax for A = [[3, 0], [4, 5]]?', answer: 5, tol: 0.005, digits: 0,
        explain: 'Ax is the first column, (3, 4). Its length is √(3² + 4²) = √25 = 5.', reveal(api) { enter(api, 3, true, true); } }
    ]
  });
})();

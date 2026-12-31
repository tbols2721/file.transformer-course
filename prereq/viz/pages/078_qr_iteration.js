/* Lesson 078: positive-diagonal QR, the swap failure, and a fixed shift. */
(function () {
  'use strict';
  const C = Viz.colors, M = MathX.mat2, N = 8;
  const index = s => MathX.clamp(Math.round(s.k), 0, N);
  const initial = name => name === 'swap' ? [[0, 1], [1, 0]] : [[2, 1], [1, 2]];
  function factor(A, shift) {
    const B = A.map((row, i) => row.map((v, j) => v - (i === j ? shift : 0)));
    const rho = Math.hypot(B[0][0], B[1][0]), c = B[0][0] / rho, s = B[1][0] / rho;
    const sign = -s * B[0][1] + c * B[1][1] < 0 ? -1 : 1;
    const Q = [[c, -sign * s], [s, sign * c]], R = M.mul(M.transpose(Q), B);
    R[1][0] = 0; // the exact QR zero, not a deflation of A
    const next = M.mul(R, Q).map((row, i) => row.map((v, j) => v + (i === j ? shift : 0)));
    return { Q, R, next };
  }
  function run(name, shifted) {
    const out = [initial(name)];
    for (let k = 0; k < N; k++) out.push(factor(out[k], shifted ? 0.9 : 0).next);
    return out;
  }
  const data = { normal: [run('normal', false), run('normal', true)], swap: [run('swap', false), run('swap', true)] };
  const series = s => data[s.example][s.shifted ? 1 : 0], current = s => series(s)[index(s)];
  const ratio = s => s.shifted ? (s.example === 'swap' ? 1 / 19 : 1 / 21) : s.example === 'swap' ? 1 : 1 / 3;
  function grid(p, A, x, y, w, h, name, color, focus) {
    p.text(name, x + w / 2, y + h, { align: 'center', dy: -18, color });
    A.forEach((row, i) => row.forEach((v, j) => {
      const col = focus && i === 1 && j === 0 ? C.yellow : color;
      p.rect(x + j * w / 2, y + (1 - i) * h / 2, w / 2, h / 2, { color: focus && i === 1 && j === 0 ? C.yellow : C.grid, fill: col, fillAlpha: 0.08 + 0.65 * Math.min(1, Math.abs(v) / 3), width: 1 });
      p.text(Math.abs(v) > 0 && Math.abs(v) < 0.0005 ? v.toExponential(1) : Viz.fmt(v, 3), x + (j + 0.5) * w / 2, y + (1.5 - i) * h / 2, { align: 'center', mono: true, size: 14 });
    }));
  }
  Viz.page({
    view: { xmin: 0, xmax: 16, ymin: 0, ymax: 10, margin: 0 },
    state: { k: 0, example: 'normal', shifted: false, phase: 'bare' },
    draw(p, s) {
      p.clear();
      const b = p.bounds(), W = b.xmax - b.xmin, H = b.ymax - b.ymin, X = u => b.xmin + W * u, Y = v => b.ymin + H * v;
      const k = MathX.clamp(Math.round(s.k), 0, series(s).length - 1), A = series(s)[k];
      grid(p, A, X(0.05), Y(0.30), W * 0.35, H * 0.43, 'Aₖ · k = ' + k, C.blue, true);
      p.text(s.shifted ? 'Aₖ − 0.9I = QₖRₖ' : 'Aₖ = QₖRₖ', X(0.225), Y(0.91), { color: C.dim, align: 'center', size: 13 });
      p.text(s.shifted ? 'Aₖ₊₁ = RₖQₖ + 0.9I' : 'Aₖ₊₁ = RₖQₖ', X(0.225), Y(0.18), { align: 'center', size: 13 });
      if (s.phase === 'factor') {
        const f = factor(A, s.shifted ? 0.9 : 0);
        grid(p, f.Q, X(0.55), Y(0.56), W * 0.37, H * 0.28, 'Qₖ', C.blue, false);
        grid(p, f.R, X(0.55), Y(0.13), W * 0.37, H * 0.28, 'Rₖ', C.blue, false);
      } else if (s.phase === 'trace') {
        const x = j => X(0.55 + 0.38 * j / N), y = v => Y(0.18 + 0.64 * (Math.log10(Math.max(v, 1e-12)) + 12) / 12.5);
        p.text('|(Aₖ)₂₁| · log scale', X(0.74), Y(0.93), { color: C.yellow, align: 'center', size: 13 });
        [0, -6, -12].forEach(e => { p.line(x(0), y(10 ** e), x(N), y(10 ** e), { color: C.grid, width: 1 }); p.text(({ 0: '1', '-6': '10⁻⁶', '-12': '10⁻¹²' })[e], x(0), y(10 ** e), { color: C.dim, align: 'right', dx: -6, size: 11 }); });
        [0, N].forEach(j => p.text(String(j), x(j), Y(0.12), { color: C.dim, align: 'center', size: 12 }));
        p.text('step k', X(0.74), Y(0.05), { color: C.dim, align: 'center', size: 12 });
        const lines = s.shifted ? [0, 1] : [0];
        lines.forEach(which => {
          const points = data[s.example][which].slice(0, k + 1).map((a, j) => [x(j), y(Math.abs(a[1][0]))]);
          p.path(points, { color: which ? C.orange : C.teal, width: 2 });
          points.forEach(v => p.dot(...v, { color: which ? C.orange : C.teal, r: 3 }));
        });
        p.dot(x(k), y(Math.abs(A[1][0])), { color: C.yellow, r: 6, ring: true });
      }
    },
    readouts: [
      { label: 'step k', value: s => index(s), digits: 0 },
      { label: 'diagonal of Aₖ', value: s => [current(s)[0][0], current(s)[1][1]].map(v => Viz.fmt(v, 6)).join(', ') },
      { label: '|(Aₖ)₂₁|', value: s => Math.abs(current(s)[1][0]).toExponential(6) },
      { label: 'trace; determinant', value: s => Viz.fmt(M.trace(current(s)), 6) + '; ' + Viz.fmt(M.det(current(s)), 6) },
      { label: 'limiting ratio r', value: s => ratio(s), digits: 6 },
      { label: 'measured ratio to previous', value: s => index(s) ? Viz.fmt(Math.abs(current(s)[1][0] / series(s)[index(s) - 1][1][0]), 6) : '—' },
      { label: 'limiting log₁₀ slope', value: s => Math.log10(ratio(s)), digits: 6 },
      { label: 'eigenvalues (fixed)', value: s => s.example === 'swap' ? '1, −1' : '3, 1' }
    ],
    steps: [
      { title: 'Can the diagonal reveal the eigenvalues?', see: 'The blue grid is A = [[2,1],[1,2]]; brighter cells have larger entry magnitudes. Yellow highlights the entry below the diagonal. Can repeated changes of orthonormal basis make that entry shrink?', say: 'I want to see the eigenvalues on the diagonal while keeping the same linear map.', enter(api) { api.set({ k: 0, example: 'normal', shifted: false, phase: 'bare' }); } },
      { title: 'Factor the matrix', see: 'The new blue grids are Q above and R below, the factors in A = QR. Q has orthonormal columns and R is upper triangular; their displayed entries are rounded. Multiplying in this order reconstructs the starting matrix on the left.', say: 'Q times R gives back A, so that order alone makes no progress.', enter(api) { api.set({ k: 0, example: 'normal', shifted: false, phase: 'factor' }); } },
      { title: 'Reverse the product', see: 'One step gives A₁ = RQ = QᵀAQ, a similarity. The diagonal becomes (2.800000, 1.200000) and the below-diagonal entry becomes 0.600000. Trace 4 and determinant 3 stay fixed; the teal trace starts recording the coupling magnitude.', say: 'Reversing the factors changes the entries and preserves the eigenvalues.', enter(api) { api.set({ k: 0, example: 'normal', shifted: false, phase: 'trace' }); api.animate({ k: 1 }, 1000, 'inOut'); } },
      { title: 'The ratio becomes visible', see: 'The teal coupling trace approaches a straight line on the logarithmic axis. Its successive ratio approaches r = 1/3; the slope on this base-ten axis approaches log₁₀(r), not r itself. This symmetric, invertible example has distinct eigenvalue magnitudes and the required starting overlap; the first ratio is not yet the limiting one.', say: 'The theorem’s eigenvalue ratio controls the eventual decay in this example.', enter(api) { api.set({ k: 1, example: 'normal', shifted: false, phase: 'trace' }); api.animate({ k: 8 }, 3200, 'inOut'); } },
      { title: 'Equal magnitudes: the swap does not decay', see: 'Replace A by [[0,1],[1,0]], whose eigenvalues are 1 and −1. With the lesson’s positive-diagonal QR convention the grid stays fixed and the teal trace stays at 1. Their equal magnitudes remove the strict-gap hypothesis; normality alone does not force decay.', say: 'Equal eigenvalue magnitudes can leave a symmetric matrix unchanged by QR iteration.', enter(api) { api.set({ k: 0, example: 'swap', shifted: false, phase: 'trace' }); api.animate({ k: 8 }, 3200, 'inOut'); } },
      { title: 'Subtract a fixed shift, then restore it', see: 'Return to [[2,1],[1,2]] and use the lesson’s fixed shift 0.9. Orange shows shifted QR beside the teal unshifted run: the limiting ratio changes from 1/3 to 1/21. Adding the shift back preserves the original eigenvalues 3 and 1.', say: 'A fixed shift changes the distances that set the ratio, while restoring the shift preserves the eigenvalues.', enter(api) { api.set({ k: 0, example: 'normal', shifted: true, phase: 'trace' }); api.animate({ k: 8 }, 3200, 'inOut'); } },
      { title: 'Read the claim with its conditions', see: 'For this start, the diagonal approaches (3,1) and the shifted coupling falls faster. The switch compares the same fixed shift with no shift; the matrix choice lets you test the swap too. Aₖ₊₁ = QₖᵀAₖQₖ is the identity behind both runs, but similarity by itself is no convergence theorem.', say: 'I separate preservation of eigenvalues from convergence of the entries.', enter(api) { api.set({ k: 8, example: 'normal', shifted: true, phase: 'trace' }); } }
    ],
    controls: [
      { key: 'k', label: 'QR steps completed', min: 0, max: N, step: 1, change(api) { api.set({ phase: 'trace' }); } },
      { key: 'example', label: 'starting matrix', type: 'choice', options: [['normal', '[[2,1],[1,2]] · eigenvalues 3, 1'], ['swap', '[[0,1],[1,0]] · eigenvalues 1, −1']], change(api) { api.set({ phase: 'trace' }); } },
      { key: 'shifted', label: 'fixed shift σ = 0.9', type: 'check', change(api) { api.set({ phase: 'trace' }); } }
    ],
    predict: [
      { q: 'For the lesson’s first unshifted step, RQ = [[14,3],[3,6]]/5. What is its below-diagonal entry?', answer: 3 / 5, tol: 0.000001, digits: 6, explain: 'The lower-left entry is 3/5 = 0.600000; reversing the factors gives this entry instead of the original 1.', reveal(api) { api.set({ k: 1, example: 'normal', shifted: false, phase: 'trace' }); } },
      { q: 'For eigenvalues 3 and 1 with shift 0.9, what is the ratio of the nearer distance to the farther distance?', answer: 1 / 21, tol: 0.00005, digits: 6, explain: '(1 − 0.9)/(3 − 0.9) = 0.1/2.1 = 1/21, displayed as 0.047619. It is the limiting coupling ratio for this start.', reveal(api) { api.set({ k: 0, example: 'normal', shifted: true, phase: 'trace' }); api.animate({ k: 8 }, 2400, 'inOut'); } }
    ]
  });
})();

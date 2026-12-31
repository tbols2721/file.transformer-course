/* Lesson 052: the synthetic inspection table, drawn as areas. */
(function () {
  'use strict';
  const C = Viz.colors;
  const base = { prior: 0.01, hit: 0.9, false_alarm: 0.05, cut: 0, defect: 0, sound: 0, posterior: false };
  const areas = s => [s.prior * s.hit, s.prior * (1 - s.hit), (1 - s.prior) * s.false_alarm, (1 - s.prior) * (1 - s.false_alarm)];
  const evidence = s => areas(s)[0] + areas(s)[2];
  const posterior = s => evidence(s) > 0 ? areas(s)[0] / evidence(s) : 'undefined: P(F) = 0';
  const complete = { cut: 1, defect: 1, sound: 1, posterior: true };
  const explore = api => api.set(complete);

  Viz.page({
    view: { xmin: -0.08, xmax: 1.08, ymin: -0.57, ymax: 1.2, equal: true },
    state: Object.assign({}, base),
    draw(p, s) {
      p.clear();
      p.rect(0, 0, 1, 1, { fill: C.dim, fillAlpha: 0.09, width: 0 });
      if (s.defect > 0 && s.prior * s.hit > 0) p.rect(0, 0, s.prior, s.hit, { fill: C.teal, fillAlpha: 0.85 * s.defect, width: 0 });
      if (s.sound > 0 && (1 - s.prior) * s.false_alarm > 0) p.rect(s.prior, 0, 1 - s.prior, s.false_alarm, { fill: C.orange, fillAlpha: 0.85 * s.sound, width: 0 });
      p.rect(0, 0, 1, 1, { color: C.blue, width: 0.8 });
      if (s.cut > 0) {
        p.line(s.prior, 0, s.prior, s.cut, { color: C.dim, width: 0.6 });
        // External labels keep the rare-defect column at its true width.
        p.line(s.prior / 2, 1, 0.12, 1.08, { color: C.dim, width: 0.6 });
        p.text('D: defective', 0.03, 1.13, { color: C.text, size: 13 });
        p.text('Dᶜ: sound', 0.97, 1.13, { color: C.dim, size: 13, align: 'right' });
      } else p.text('whole population: area 1', 0.5, 1.13, { color: C.blue, align: 'center' });
      if (s.defect > 0) p.text('D ∩ F: flagged defects', 0, -0.09, { color: C.teal, size: 12 });
      if (s.sound > 0) p.text('Dᶜ ∩ F: flagged sound items', 0, -0.18, { color: C.orange, size: 12 });
      if (s.posterior && evidence(s) > 0) {
        const q = posterior(s);
        if (q > 0) p.rect(0, -0.39, q, 0.10, { fill: C.teal, fillAlpha: 0.85, width: 0 });
        if (q < 1) p.rect(q, -0.39, 1 - q, 0.10, { fill: C.orange, fillAlpha: 0.85, width: 0 });
        p.rect(0, -0.39, 1, 0.10, { color: C.yellow, width: 1 });
        p.text('within F: P(D|F) = ' + Viz.fmt(q, 6), 0.5, -0.48, { color: C.yellow, align: 'center', size: 12 });
      } else if (s.posterior) p.text('P(F) = 0: no conditional share', 0.5, -0.35, { color: C.yellow, align: 'center', size: 12 });
    },
    readouts: [
      { label: 'P(D ∩ F): teal area', value: s => areas(s)[0], digits: 6 },
      { label: 'P(D ∩ Fᶜ): unshaded in D', value: s => areas(s)[1], digits: 6 },
      { label: 'P(Dᶜ ∩ F): orange area', value: s => areas(s)[2], digits: 6 },
      { label: 'P(Dᶜ ∩ Fᶜ): unshaded in Dᶜ', value: s => areas(s)[3], digits: 6 },
      { label: 'P(F): total evidence area', value: evidence, digits: 6 },
      { label: 'P(D|F): share of evidence in D', value: posterior, digits: 6 }
    ],
    steps: [
      { title: 'Which group does a flag select?', see: 'The blue boundary encloses a unit square: the whole population of 2000 items, with total probability 1. Can a rule that flags most defects still produce mostly sound items among its flags? The read-outs give the model probabilities; the next steps reveal their areas.',
        say: 'a flag changes the group in which I count.', enter(api) { api.set(base); } },
      { title: 'Cut by the base rate', see: 'The grey cut puts defective items D in the narrow left column and sound items Dᶜ in the rest. The widths are P(D) = 1/100 and P(Dᶜ) = 99/100. The defect column keeps its true width; the label sits outside it.',
        say: 'one item in a hundred is defective before inspection.',
        enter(api) { api.set(base); api.animate({ cut: 1 }, 900, 'inOut'); } },
      { title: 'Flag within the defective column', see: 'The teal rectangle reveals the flagged defects D ∩ F. Its height is P(F|D) = 9/10, so its area is (1/100) × (9/10) = 18/2000. The grey remainder above it contains the missed defects.',
        say: 'width times conditional height gives the probability of both events.',
        enter(api) { api.set(Object.assign({}, base, { cut: 1 })); api.animate({ defect: 1 }, 900, 'inOut'); } },
      { title: 'Flag within the sound column', see: 'The orange rectangle reveals flagged sound items Dᶜ ∩ F. Its height is only 1/20, but its wide column gives area (99/100) × (1/20) = 99/2000. Both colours together are F, with area 117/2000; the orange part is larger.',
        say: 'many sound items can supply more flags than the rare defects.',
        enter(api) { api.set(Object.assign({}, base, { cut: 1, defect: 1 })); api.animate({ sound: 1 }, 900, 'inOut'); } },
      { title: 'Keep the flags and renormalise', see: 'The yellow outline below encloses a new strip for flagged items only; its whole width now means P(F|F) = 1. Its teal share is P(D|F) = 18/117 = 2/13, approximately 0.153846. This strip has a new scale: each coloured area was divided by P(F).',
        say: 'among flagged items, two in thirteen are defective.',
        enter(api) { api.set(Object.assign({}, base, complete)); } },
      { title: 'Change only the base rate', see: 'Watch the cut move to P(D) = 1/2 while the conditional heights stay at 9/10 and 1/20. The final teal area is 9/20 and the orange area is 1/40. The posterior becomes 18/19, approximately 0.947368, under this fixed-rate model.',
        say: 'the same conditional flag rates can give a different posterior in a different population.',
        enter(api) { api.set(Object.assign({}, base, complete)); api.animate({ prior: 0.5 }, 2200, 'inOut'); } },
      { title: 'No flags means no denominator', see: 'Both conditional flag rates are now 0, so neither column has a shaded piece. The probability P(F) is 0 and P(D|F) is undefined. An empty evidence group cannot be renormalised.',
        say: 'a zero evidence probability leaves the conditional probability undefined.',
        enter(api) { api.set(Object.assign({}, base, complete, { hit: 0, false_alarm: 0 })); } },
      { title: 'Bayes is a share of the evidence area', see: 'The lesson model returns, with a small teal share inside the yellow evidence strip. For P(F) > 0, P(D|F) = P(F|D)P(D) / [P(F|D)P(D) + P(F|Dᶜ)P(Dᶜ)]. Use the sliders to change the column width or either conditional height; grey regions are unflagged items.',
        say: 'the posterior is the defective flagged area divided by all flagged area.',
        enter(api) { api.set(Object.assign({}, base, complete)); } }
    ],
    controls: [
      { key: 'prior', label: 'base rate P(D)', min: 0, max: 1, step: 0.001, digits: 3, change: explore },
      { key: 'hit', label: 'conditional flag rate P(F|D)', min: 0, max: 1, step: 0.01, digits: 2, change: explore },
      { key: 'false_alarm', label: 'conditional flag rate P(F|Dᶜ)', min: 0, max: 1, step: 0.01, digits: 2, change: explore }
    ],
    predict: [
      { q: 'Before looking: at P(D) = 1/100, P(F|D) = 9/10 and P(F|Dᶜ) = 1/20, what is P(F) as a decimal?', answer: 117 / 2000, tol: 0.00005, digits: 6,
        explain: 'Add the two areas: (1/100) × (9/10) + (99/100) × (1/20) = (18 + 99)/2000 = 0.058500.',
        reveal(api) { api.set(Object.assign({}, base, complete)); } },
      { q: 'Keep the conditional flag rates 9/10 and 1/20, but set P(D) = 1/2. What is P(D|F), as a decimal?', answer: 18 / 19, tol: 0.0005, digits: 6,
        explain: 'The areas are 9/20 and 1/40. Divide: (9/20)/(9/20 + 1/40) = 18/19, approximately 0.947368.',
        reveal(api) { api.set(Object.assign({}, base, complete, { prior: 0.5 })); } }
    ]
  });
})();

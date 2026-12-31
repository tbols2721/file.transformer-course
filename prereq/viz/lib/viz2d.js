/* viz2d.js: the drawing surface and the page controller shared by every moving picture.

   Viz.Plot2D   a canvas with world coordinates: grid, axes, lines, arrows, dots, text, function graphs.
   Viz.page     builds the side panel (steps, controls, read-outs, predict-first questions, the Python
                check) and redraws the picture when anything changes.

   Classic script, no modules, no dependencies: a page opens from the file system with a double-click. */
(function (global) {
  'use strict';

  const colors = {
    bg: '#0f1218', panel: '#171b24', grid: '#252c39', gridMinor: '#1a202b', axis: '#8b96a8',
    text: '#e6e9ef', dim: '#9aa4b5', blue: '#58a6ff', teal: '#3fc1a5', yellow: '#f2cc60',
    orange: '#f0883e', red: '#ff6b6b', pink: '#f778ba', purple: '#b392f0', green: '#7ee787', white: '#ffffff'
  };
  const ease = {
    linear: t => t,
    inOut: t => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2,
    out: t => 1 - Math.pow(1 - t, 3)
  };
  const lerp = (a, b, t) => a + (b - a) * t;
  function fmt(x, digits) {
    if (typeof x !== 'number') return String(x);
    if (!isFinite(x)) return String(x);
    const d = digits === undefined ? 3 : digits; let s = x.toFixed(d);
    if (parseFloat(s) === 0) s = (0).toFixed(d);
    return s;
  }
  function niceStep(span, target) {            // a tick spacing of the form 1, 2 or 5 times a power of ten
    const raw = span / (target || 8), p = Math.pow(10, Math.floor(Math.log10(raw))), r = raw / p;
    return (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * p;
  }

  class Plot2D {
    constructor(canvas, view) {
      this.canvas = canvas; this.ctx = canvas.getContext('2d');
      this.view = Object.assign({ xmin: -5, xmax: 5, ymin: -3, ymax: 3, equal: false, margin: 34 }, view || {});
      this.resize();
    }
    resize() {
      const dpr = global.devicePixelRatio || 1, r = this.canvas.getBoundingClientRect();
      const w = Math.max(200, r.width), h = Math.max(150, r.height);
      if (w === this.w && h === this.h && dpr === this.dpr) return;      // same box: nothing to redo (and the canvas is not cleared)
      this.w = w; this.h = h; this.dpr = dpr;
      this.canvas.width = Math.round(this.w * dpr); this.canvas.height = Math.round(this.h * dpr);
      this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      this._fit();
    }
    _fit() {
      const v = this.view, m = v.margin, iw = this.w - 2 * m, ih = this.h - 2 * m;
      let kx = iw / (v.xmax - v.xmin), ky = ih / (v.ymax - v.ymin);
      if (v.equal) kx = ky = Math.min(kx, ky);
      this.kx = kx; this.ky = ky;
      this.ox = m + (iw - kx * (v.xmax - v.xmin)) / 2;      // left edge of the view rectangle, in pixels
      this.oy = m + (ih - ky * (v.ymax - v.ymin)) / 2;      // bottom gap of the view rectangle, in pixels
    }
    setView(v) { Object.assign(this.view, v); this._fit(); return this; }
    sx(x) { return this.ox + (x - this.view.xmin) * this.kx; }
    sy(y) { return this.h - this.oy - (y - this.view.ymin) * this.ky; }
    wx(px) { return this.view.xmin + (px - this.ox) / this.kx; }
    wy(py) { return this.view.ymin + (this.h - this.oy - py) / this.ky; }
    bounds() { return { xmin: this.wx(0), xmax: this.wx(this.w), ymin: this.wy(this.h), ymax: this.wy(0) }; }

    clear(color) { const c = this.ctx; c.save(); c.fillStyle = color || colors.bg; c.fillRect(0, 0, this.w, this.h); c.restore(); return this; }
    _stroke(o, def) {
      const c = this.ctx; c.strokeStyle = (o && o.color) || def || colors.text; c.lineWidth = (o && o.width) || 2;
      c.setLineDash((o && o.dash) || []); c.globalAlpha = o && o.alpha !== undefined ? o.alpha : 1; c.lineJoin = 'round'; c.lineCap = 'round';
    }
    grid(o) {
      o = o || {}; const b = this.bounds(), c = this.ctx;
      // One step for both directions (o.step, or one chosen from the horizontal range), so that a picture with equal
      // scales gets square cells. When the two scales differ so much that the lines of one direction would be closer
      // than 14 pixels, that direction gets a step chosen from its own range instead.
      const base = o.step || niceStep(b.xmax - b.xmin, 10);
      const roomy = (st, lo, hi, px) => (px * st / (hi - lo) >= 14 ? st : niceStep(hi - lo, 10));
      const stepX = roomy(o.stepX || base, b.xmin, b.xmax, this.w), stepY = roomy(o.stepY || base, b.ymin, b.ymax, this.h);
      c.save(); c.lineWidth = 1; c.setLineDash([]); c.globalAlpha = 1;
      const lines = (sx, sy, color) => {
        c.strokeStyle = color; c.beginPath();
        for (let x = Math.ceil(b.xmin / sx) * sx; x <= b.xmax + 1e-9; x += sx) { const px = Math.round(this.sx(x)) + 0.5; c.moveTo(px, 0); c.lineTo(px, this.h); }
        for (let y = Math.ceil(b.ymin / sy) * sy; y <= b.ymax + 1e-9; y += sy) { const py = Math.round(this.sy(y)) + 0.5; c.moveTo(0, py); c.lineTo(this.w, py); }
        c.stroke();
      };
      if (o.minor) lines(stepX / o.minor, stepY / o.minor, colors.gridMinor);
      lines(stepX, stepY, o.color || colors.grid);
      c.restore(); return this;
    }
    axes(o) {
      o = o || {}; const b = this.bounds(), c = this.ctx, col = o.color || colors.axis;
      const step = o.step || niceStep(b.xmax - b.xmin, 10);
      c.save(); c.strokeStyle = col; c.fillStyle = col; c.lineWidth = 1.5; c.setLineDash([]); c.globalAlpha = 1;
      const y0 = Math.round(this.sy(0)) + 0.5, x0 = Math.round(this.sx(0)) + 0.5;
      c.beginPath(); c.moveTo(0, y0); c.lineTo(this.w, y0); c.moveTo(x0, 0); c.lineTo(x0, this.h); c.stroke();
      if (o.ticks !== false) {
        c.font = '12px ui-monospace, Menlo, Consolas, monospace'; c.textAlign = 'center'; c.textBaseline = 'top';
        let digits = 0; while (digits < 4 && Math.abs(step * Math.pow(10, digits) - Math.round(step * Math.pow(10, digits))) > 1e-9) digits++;   // decimals that show the step exactly
        for (let x = Math.ceil(b.xmin / step) * step; x <= b.xmax + 1e-9; x += step) {
          if (Math.abs(x) < step / 2) continue; const px = this.sx(x);
          c.beginPath(); c.moveTo(px, y0 - 3); c.lineTo(px, y0 + 3); c.stroke(); c.fillText(fmt(x, digits), px, y0 + 5);
        }
        c.textAlign = 'right'; c.textBaseline = 'middle';
        for (let y = Math.ceil(b.ymin / step) * step; y <= b.ymax + 1e-9; y += step) {
          if (Math.abs(y) < step / 2) continue; const py = this.sy(y);
          c.beginPath(); c.moveTo(x0 - 3, py); c.lineTo(x0 + 3, py); c.stroke(); c.fillText(fmt(y, digits), x0 - 6, py);
        }
      }
      if (o.xlabel) { c.textAlign = 'right'; c.textBaseline = 'bottom'; c.font = 'italic 14px Georgia, serif'; c.fillText(o.xlabel, this.w - 8, y0 - 6); }
      if (o.ylabel) { c.textAlign = 'left'; c.textBaseline = 'top'; c.font = 'italic 14px Georgia, serif'; c.fillText(o.ylabel, x0 + 8, 6); }
      c.restore(); return this;
    }
    line(x1, y1, x2, y2, o) {
      const c = this.ctx; c.save(); this._stroke(o);
      c.beginPath(); c.moveTo(this.sx(x1), this.sy(y1)); c.lineTo(this.sx(x2), this.sy(y2)); c.stroke(); c.restore(); return this;
    }
    path(points, o) {                          // points: [[x, y], ...]; o.close, o.fill
      if (!points.length) return this; const c = this.ctx; c.save(); this._stroke(o);
      c.beginPath(); let pen = false;
      for (const p of points) {
        if (!p || !isFinite(p[0]) || !isFinite(p[1])) { pen = false; continue; }
        const px = this.sx(p[0]), py = this.sy(p[1]);
        if (pen) c.lineTo(px, py); else { c.moveTo(px, py); pen = true; }
      }
      if (o && o.close) c.closePath();
      if (o && o.fill) { c.fillStyle = o.fill; c.globalAlpha = o.fillAlpha !== undefined ? o.fillAlpha : 0.35; c.fill(); c.globalAlpha = o.alpha !== undefined ? o.alpha : 1; }
      if (!(o && o.width === 0)) c.stroke();
      c.restore(); return this;
    }
    fn(f, o) {                                 // the graph of y = f(x); breaks the curve where f is not finite or leaves the screen far
      o = o || {}; const b = this.bounds(), a = o.from !== undefined ? o.from : b.xmin, z = o.to !== undefined ? o.to : b.xmax;
      const n = o.samples || 400, pts = [], span = b.ymax - b.ymin;
      for (let i = 0; i <= n; i++) {
        const x = a + (z - a) * i / n, y = f(x);
        pts.push(isFinite(y) && y > b.ymin - 4 * span && y < b.ymax + 4 * span ? [x, y] : null);
      }
      return this.path(pts, o);
    }
    rect(x, y, w, h, o) {                      // corner (x, y), width w to the right, height h upward (h may be negative)
      const c = this.ctx; c.save(); this._stroke(o);
      const px = this.sx(x), py = this.sy(y + h), pw = w * this.kx, ph = h * this.ky;
      if (o && o.fill) { c.fillStyle = o.fill; c.globalAlpha = o.fillAlpha !== undefined ? o.fillAlpha : 0.35; c.fillRect(px, py, pw, ph); c.globalAlpha = o.alpha !== undefined ? o.alpha : 1; }
      if (!(o && o.width === 0)) c.strokeRect(px, py, pw, ph);
      c.restore(); return this;
    }
    arrow(x1, y1, x2, y2, o) {
      const c = this.ctx, ax = this.sx(x1), ay = this.sy(y1), bx = this.sx(x2), by = this.sy(y2);
      const len = Math.hypot(bx - ax, by - ay); if (len < 0.5) return this;
      const head = Math.min((o && o.head) || 11, len * 0.6), ux = (bx - ax) / len, uy = (by - ay) / len;
      c.save(); this._stroke(o); c.fillStyle = c.strokeStyle;
      c.beginPath(); c.moveTo(ax, ay); c.lineTo(bx - ux * head * 0.8, by - uy * head * 0.8); c.stroke();
      c.setLineDash([]); c.beginPath(); c.moveTo(bx, by);
      c.lineTo(bx - ux * head - uy * head * 0.45, by - uy * head + ux * head * 0.45);
      c.lineTo(bx - ux * head + uy * head * 0.45, by - uy * head - ux * head * 0.45); c.closePath(); c.fill();
      c.restore(); return this;
    }
    dot(x, y, o) {
      const c = this.ctx, r = (o && o.r) || 5; c.save(); c.globalAlpha = o && o.alpha !== undefined ? o.alpha : 1;
      c.beginPath(); c.arc(this.sx(x), this.sy(y), r, 0, 2 * Math.PI);
      if (o && o.ring) { c.strokeStyle = o.color || colors.text; c.lineWidth = 2; c.stroke(); } else { c.fillStyle = (o && o.color) || colors.text; c.fill(); }
      c.restore(); return this;
    }
    circle(x, y, radius, o) {                  // a circle with a radius in world units (drawn as an ellipse if the scales differ)
      const c = this.ctx; c.save(); this._stroke(o);
      c.beginPath(); c.ellipse(this.sx(x), this.sy(y), Math.abs(radius * this.kx), Math.abs(radius * this.ky), 0, 0, 2 * Math.PI);
      if (o && o.fill) { c.fillStyle = o.fill; c.globalAlpha = o.fillAlpha !== undefined ? o.fillAlpha : 0.25; c.fill(); c.globalAlpha = 1; }
      c.stroke(); c.restore(); return this;
    }
    text(str, x, y, o) {                       // o.dx, o.dy are pixel offsets; o.align: left | center | right
      const c = this.ctx; c.save(); c.globalAlpha = o && o.alpha !== undefined ? o.alpha : 1;
      c.fillStyle = (o && o.color) || colors.text; c.font = ((o && o.italic) ? 'italic ' : '') + ((o && o.size) || 14) + 'px ' + ((o && o.mono) ? 'ui-monospace, Menlo, Consolas, monospace' : 'system-ui, sans-serif');
      c.textAlign = (o && o.align) || 'left'; c.textBaseline = (o && o.baseline) || 'middle';
      c.fillText(str, this.sx(x) + ((o && o.dx) || 0), this.sy(y) + ((o && o.dy) || 0)); c.restore(); return this;
    }
    // Many separate line pieces at once, for example the output of MathX.contourSegments: [[[x1, y1], [x2, y2]], ...].
    segments(segs, o) {
      const c = this.ctx; c.save(); this._stroke(o); c.beginPath();
      for (const g of segs) { c.moveTo(this.sx(g[0][0]), this.sy(g[0][1])); c.lineTo(this.sx(g[1][0]), this.sy(g[1][1])); }
      c.stroke(); c.restore(); return this;
    }
    // Calls cb(x, y, phase) in world coordinates while the pointer is down; phase is 'down', 'move' or 'up'.
    onDrag(cb) {
      const el = this.canvas; let down = false;
      const at = e => { const r = el.getBoundingClientRect(); return [this.wx(e.clientX - r.left), this.wy(e.clientY - r.top)]; };
      // Capture keeps the drag alive when the pointer leaves the canvas. A browser may refuse it (for example for a
      // pointer made by a script); the drag must still start, so a refusal is ignored.
      el.addEventListener('pointerdown', e => { down = true; try { el.setPointerCapture(e.pointerId); } catch (err) { /* no capture */ } const p = at(e); cb(p[0], p[1], 'down'); });
      el.addEventListener('pointermove', e => { if (!down) return; const p = at(e); cb(p[0], p[1], 'move'); });
      const up = e => { if (!down) return; down = false; const p = at(e); cb(p[0], p[1], 'up'); };
      el.addEventListener('pointerup', up); el.addEventListener('pointercancel', up);
      el.style.touchAction = 'none'; el.style.cursor = 'crosshair';
    }
  }

  function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }

  /* Viz.page(cfg): one moving picture.
       cfg.state       starting values of the picture's parameters (plain numbers, strings, booleans)
       cfg.view        {xmin, xmax, ymin, ymax, equal} for a 2D stage (<canvas id="stage">)
       cfg.draw(plot, state, api)          redraws a 2D stage
       cfg.scene3d     {orbit, setup(scene, state, api), update(scene, state, api)} for a 3D stage (<div id="stage3d">)
       cfg.steps       [{title, see, say, enter(api)}]   the guided walk, in order
       cfg.controls    [{key, label, min, max, step, digits} | {key, label, type: 'check'} |
                        {key, label, type: 'choice', options: [[value, text], ...]} | {type: 'button', label, click(api)}]
       cfg.readouts    [{label, value(state) -> number or text, digits}]
       cfg.predict     [{q, answer(state) -> number or text, tol, unit, explain, reveal(api)}]
       cfg.tick(state, dt, api)            called every frame while state.playing is true (a Play button is added)
       cfg.init(api)                       called once before the first step, for example to register api.plot.onDrag
     api: {state, set(values), animate(targets, ms, easeName) -> Promise, redraw(), plot, scene, goto(stepIndex),
           tell(title, see, say)}
     api.tell replaces the text of the step panel. A button or a revealed answer that shows a different example from
     the current step calls it, so that the words beside the picture describe the picture. The next step entered
     writes its own text again, and Back then returns to the step the reader was on. A revealed answer that neither
     enters a step nor calls tell gets a standard note. */
  function page(cfg) {
    const state = Object.assign({}, cfg.state || {});
    const canvas = document.querySelector('#stage'), holder3d = document.querySelector('#stage3d');
    const plot = canvas && cfg.draw ? new Plot2D(canvas, cfg.view) : null;
    let scene = null, dirty = true, anims = [], last = 0, stepIndex = -1, entries = 0, tells = 0, away = false;
    // No motion: every animation jumps to its end. On when the address ends in ?still=1, or when the system asks for reduced motion.
    const still = (typeof location !== 'undefined' && /[?&]still=1\b/.test(location.search || '')) ||
      (typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches);
    const syncers = [];
    const api = {
      state, plot, scene: null,
      redraw() { dirty = true; },
      // set() stops any animation of the keys it sets. A stopped animation never resolves, so a chain of .then() steps stops with it.
      set(values) { const keys = Object.keys(values); anims = anims.filter(a => { a.keys = a.keys.filter(k => !keys.includes(k)); return a.keys.length; }); Object.assign(state, values); syncers.forEach(f => f()); dirty = true; },
      animate(targets, ms, easeName) {
        const keys = Object.keys(targets); anims = anims.filter(a => { a.keys = a.keys.filter(k => !keys.includes(k)); return a.keys.length; });
        return new Promise(resolve => {
          const from = {}; keys.forEach(k => { from[k] = state[k]; });
          anims.push({ keys: keys.slice(), from, to: targets, t0: performance.now(), ms: still ? 1 : (ms || 1200), ease: ease[easeName || 'inOut'], resolve });
        });
      },
      goto(i) { enterStep(i); },
      tell(title, see, say) { tells++; leaveStep(title, see, say); }
    };

    // ---- side panel --------------------------------------------------------------------------
    const stepsBox = document.querySelector('#steps'), ctrlBox = document.querySelector('#controls'),
      readBox = document.querySelector('#readouts'), predBox = document.querySelector('#predict'), pyBox = document.querySelector('#py');
    let stepTitle, stepSee, stepSay, stepCount, backBtn, nextBtn;
    const steps = cfg.steps || [];
    if (stepsBox && steps.length) {
      stepsBox.appendChild(el('h2', '', 'Step by step'));
      stepTitle = stepsBox.appendChild(el('div', 'viz-step-title'));
      stepSee = stepsBox.appendChild(el('p', 'viz-step-see'));
      stepSay = stepsBox.appendChild(el('p', 'viz-step-say'));
      const nav = stepsBox.appendChild(el('div', 'viz-nav'));
      backBtn = nav.appendChild(el('button', '', '← Back')); nextBtn = nav.appendChild(el('button', 'primary', 'Next →'));
      stepCount = nav.appendChild(el('span', 'count'));
      backBtn.addEventListener('click', back);
      nextBtn.addEventListener('click', () => enterStep(stepIndex + 1));
      document.addEventListener('keydown', e => {
        if (e.target && /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)) return;
        if (e.key === 'ArrowRight') enterStep(stepIndex + 1); else if (e.key === 'ArrowLeft') back();
      });
    }
    function writeStep(title, see, say) {
      if (!stepTitle) return;
      stepTitle.textContent = title; stepSee.textContent = see || '';
      stepSay.innerHTML = ''; if (say) { stepSay.style.display = ''; stepSay.appendChild(el('b', '', 'Say it aloud: ')); stepSay.appendChild(document.createTextNode(say)); } else stepSay.style.display = 'none';
    }
    // While the panel shows words that are not the current step's (after tell, or after a revealed answer), Back
    // returns to the current step; otherwise it goes to the step before.
    function leaveStep(title, see, say) { if (!stepTitle) return; writeStep(title, see, say); away = true; backBtn.disabled = false; }
    function back() { enterStep(away ? stepIndex : stepIndex - 1); }
    function enterStep(i) {
      if (!steps.length || i < 0 || i >= steps.length) return;
      stepIndex = i; away = false; const s = steps[i];
      anims = [];                                   // entering a step stops every animation of the step before
      entries++; writeStep((i + 1) + '. ' + s.title, s.see, s.say);
      stepCount.textContent = 'step ' + (i + 1) + ' of ' + steps.length;
      backBtn.disabled = i === 0; nextBtn.disabled = i === steps.length - 1;
      if (s.enter) s.enter(api);
      syncers.forEach(f => f()); dirty = true;
    }

    if (ctrlBox && cfg.controls && cfg.controls.length) {
      ctrlBox.appendChild(el('h2', '', 'Try it'));
      cfg.controls.forEach(c => {
        const box = ctrlBox.appendChild(el('div', 'viz-control'));
        if (c.type === 'button') {
          const b = box.appendChild(el('button', '', c.label)); b.addEventListener('click', () => { c.click(api); dirty = true; }); return;
        }
        const label = box.appendChild(el('label')); label.appendChild(el('span', '', c.label)); const val = label.appendChild(el('span', 'val'));
        let input;
        if (c.type === 'check') {
          input = el('input'); input.type = 'checkbox'; label.insertBefore(input, label.firstChild); label.style.justifyContent = 'flex-start'; label.style.gap = '8px';
          input.addEventListener('change', () => { state[c.key] = input.checked; if (c.change) c.change(api); dirty = true; });
          syncers.push(() => { input.checked = !!state[c.key]; });
        } else if (c.type === 'choice') {
          input = box.appendChild(el('select'));
          c.options.forEach(o => { const op = el('option', '', o[1]); op.value = o[0]; input.appendChild(op); });
          input.addEventListener('change', () => { state[c.key] = input.value; if (c.change) c.change(api); dirty = true; });
          syncers.push(() => { input.value = state[c.key]; });
        } else {
          input = box.appendChild(el('input')); input.type = 'range'; input.min = c.min; input.max = c.max; input.step = c.step || 'any';
          const digits = c.digits !== undefined ? c.digits : (c.step && c.step >= 1 ? 0 : 2);
          input.addEventListener('input', () => { anims = anims.filter(a => !a.keys.includes(c.key)); state[c.key] = parseFloat(input.value); val.textContent = fmt(state[c.key], digits); if (c.change) c.change(api); dirty = true; });
          syncers.push(() => { input.value = state[c.key]; val.textContent = fmt(Number(state[c.key]), digits); });
        }
      });
      if (cfg.tick) {
        const box = ctrlBox.appendChild(el('div', 'viz-control')), b = box.appendChild(el('button', '', 'Play'));
        b.addEventListener('click', () => { state.playing = !state.playing; dirty = true; });
        syncers.push(() => { b.textContent = state.playing ? 'Pause' : 'Play'; });
      }
    }

    const readRows = [];
    if (readBox && cfg.readouts) cfg.readouts.forEach(r => {
      const row = readBox.appendChild(el('div')); row.appendChild(el('span', 'k', r.label)); const v = row.appendChild(el('span', 'v')); readRows.push([r, v]);
    });

    if (predBox && cfg.predict && cfg.predict.length) {
      predBox.appendChild(el('h2', '', 'Predict first, then look'));
      cfg.predict.forEach(q => {
        const box = predBox.appendChild(el('div', 'viz-q')); box.appendChild(el('p', '', q.q));
        const input = box.appendChild(el('input')); input.type = 'text'; input.placeholder = 'your answer';
        const btn = box.appendChild(el('button', '', 'Commit')); btn.style.marginLeft = '6px';
        const ans = box.appendChild(el('div', 'answer'));
        const commit = () => {
          if (!input.value.trim()) return;
          const truth = typeof q.answer === 'function' ? q.answer(state) : q.answer; let ok;
          if (typeof truth === 'number') { const tol = q.tol !== undefined ? q.tol : 0.01 * Math.max(1, Math.abs(truth)); ok = Math.abs(parseFloat(input.value) - truth) <= tol; }
          else ok = input.value.trim().toLowerCase() === String(truth).toLowerCase();
          ans.innerHTML = ''; ans.appendChild(el('span', ok ? 'ok' : 'no', ok ? 'Yes. ' : 'Not quite. '));
          ans.appendChild(document.createTextNode('The answer is ' + (typeof truth === 'number' ? fmt(truth, q.digits !== undefined ? q.digits : 3) : truth) + (q.unit ? ' ' + q.unit : '') + '. ' + (q.explain || '')));
          box.classList.add('revealed'); input.disabled = true; btn.disabled = true;
          if (q.reveal) {
            const before = entries + tells; q.reveal(api);
            // The picture has changed and the step's words have not: say what the picture shows now.
            if (entries + tells === before) leaveStep('Answer shown', 'The picture now shows the answer to the question you just committed. Its explanation is under that question, in "Predict first, then look". Press Back to return to the step you were on, or Next to go on.', '');
          }
          dirty = true;
        };
        btn.addEventListener('click', commit); input.addEventListener('keydown', e => { if (e.key === 'Enter') commit(); });
      });
    }

    const pyData = document.querySelector('#py-check');
    if (pyBox && pyData) { try { const d = JSON.parse(pyData.textContent); pyBox.textContent = d.code + '\n\n# prints:\n' + d.out.split('\n').map(l => '# ' + l).join('\n'); } catch (e) { pyBox.textContent = 'py-check is not valid JSON'; } }

    // ---- frame loop --------------------------------------------------------------------------
    function frame(now) {
      const dt = last ? Math.min(0.1, (now - last) / 1000) : 0; last = now;
      if (anims.length) {
        anims = anims.filter(a => {
          // A frame's time stamp can be a little earlier than the moment an animation was started (the stamp is taken
          // when the frame begins, the click is handled after that), so the fraction is kept from going below 0:
          // a negative fraction, divided by the 1 ms of still mode, would throw the value far outside its range.
          const t = Math.max(0, Math.min(1, (now - a.t0) / a.ms)), e = a.ease(t);
          a.keys.forEach(k => { state[k] = lerp(a.from[k], a.to[k], e); });
          if (t >= 1) { a.keys.forEach(k => { state[k] = a.to[k]; }); a.resolve(); return false; }
          return true;
        });
        syncers.forEach(f => f()); dirty = true;
      }
      if (cfg.tick && state.playing) { cfg.tick(state, dt, api); syncers.forEach(f => f()); dirty = true; }
      if (dirty) {
        dirty = false;
        if (plot) cfg.draw(plot, state, api);
        if (scene && cfg.scene3d.update) { cfg.scene3d.update(scene, state, api); scene.render(); }
        readRows.forEach(([r, v]) => { const x = r.value(state); v.textContent = typeof x === 'number' ? fmt(x, r.digits) : x; });
      }
      global.requestAnimationFrame(frame);
    }
    const onResize = () => { if (plot) plot.resize(); if (scene) scene.resize(); dirty = true; };
    global.addEventListener('resize', onResize);
    // The stage's box also changes when the window does not: the read-outs strip under the picture appears after the
    // stage was first measured, and a scroll bar can appear. Without this the picture would be drawn for the old box and
    // stretched into the new one, and a drag would be read at the wrong place.
    if (typeof global.ResizeObserver === 'function') {
      const watch = new global.ResizeObserver(onResize);
      if (canvas) watch.observe(canvas); if (holder3d) watch.observe(holder3d);
    }

    function start() { if (cfg.init) cfg.init(api); syncers.forEach(f => f()); if (steps.length) enterStep(0); global.requestAnimationFrame(frame); }
    if (holder3d && cfg.scene3d) {
      global.Viz3D.create(holder3d, cfg.scene3d).then(s => {
        scene = s; api.scene = s; s.onChange = () => { dirty = true; };
        if (cfg.scene3d.setup) cfg.scene3d.setup(s, state, api);
        // The camera distance is fitted to what the page built, in its starting state (see Scene3D.fit), unless orbit.fit is false.
        if (!(cfg.scene3d.orbit && cfg.scene3d.orbit.fit === false)) { if (cfg.scene3d.update) cfg.scene3d.update(s, state, api); s.fit(cfg.scene3d.orbit && cfg.scene3d.orbit.tight); }
        start();
      }).catch(err => { holder3d.appendChild(el('div', 'viz-msg', String(err.message || err))); start(); });
    } else start();
    return api;
  }

  global.Viz = { colors, ease, lerp, fmt, niceStep, Plot2D, page };
})(typeof globalThis !== 'undefined' ? globalThis : this);

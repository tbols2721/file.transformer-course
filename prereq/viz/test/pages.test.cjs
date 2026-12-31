// Every page script is run here without a browser: its configuration is captured, then every step is entered,
// every control is moved to both ends, the picture is drawn with a recording surface, and every read-out and
// predict-first answer is evaluated. A page that throws, or that produces a number that is not finite, fails.
// Run from the repository root: node --test prereq/viz/test/
const test = require('node:test'), assert = require('node:assert'), fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const ROOT = path.join(__dirname, '..'), PAGES = path.join(ROOT, 'pages');
const read = f => fs.readFileSync(path.join(ROOT, f), 'utf8');

function recorder(extra) {                     // an object that accepts any method call and returns itself
  const calls = { n: 0, bad: [] };
  const target = Object.assign({ calls }, extra || {});
  const proxy = new Proxy(target, {
    get(t, k) {
      if (k in t) return t[k];
      if (typeof k === 'symbol') return undefined;
      return (...args) => {
        calls.n++;
        const flat = JSON.stringify(args, (key, v) => (typeof v === 'number' && !isFinite(v) ? '!!' + v : v));
        if (flat && flat.includes('!!') && k !== 'path' && k !== 'fn') calls.bad.push(String(k) + flat.slice(0, 120));
        return proxy;
      };
    },
    set(t, k, v) { t[k] = v; return true; }
  });
  return proxy;
}
function load(js) {
  let captured = null;
  const sandbox = { console, Math, JSON, performance: { now: () => 0 }, requestAnimationFrame: () => 0, devicePixelRatio: 1, document: undefined };
  sandbox.globalThis = sandbox; vm.createContext(sandbox);
  vm.runInContext(read('lib/mathx.js'), sandbox); vm.runInContext(read('lib/viz2d.js'), sandbox);
  sandbox.Viz.page = cfg => { captured = cfg; return {}; };
  sandbox.Viz3D = { VERSION: 'test', heightColor: () => [0, 0, 0] };
  vm.runInContext(fs.readFileSync(path.join(PAGES, js), 'utf8'), sandbox, { filename: js });
  return captured;
}
function exercise(cfg, name) {
  const state = Object.assign({}, cfg.state || {});
  const view = Object.assign({ xmin: -5, xmax: 5, ymin: -3, ymax: 3 }, cfg.view || {});
  const plot = recorder({ view, w: 900, h: 600, sx: x => x * 50 + 450, sy: y => 300 - y * 50, wx: p => (p - 450) / 50, wy: p => (300 - p) / 50,
    bounds: () => ({ xmin: view.xmin, xmax: view.xmax, ymin: view.ymin, ymax: view.ymax }) });
  const scene = recorder({ orbit: {}, w: 900, h: 600 });
  const told = [];                                                                         // what a page wrote into the step panel with api.tell
  const api = { state, plot, scene, redraw() {}, goto() {}, set(v) { Object.assign(state, v); },
    tell(title, see, say) { assert.ok(title && see && see.length > 20, name + ': api.tell needs a title and a sentence about the picture'); told.push([title, see, say || '']); },
    animate(targets) { Object.assign(state, targets); return Promise.resolve(); } };   // an animation jumps to its end
  const drawAll = where => {
    if (cfg.draw) cfg.draw(plot, state, api);
    if (cfg.scene3d && cfg.scene3d.update) cfg.scene3d.update(scene, state, api);
    (cfg.readouts || []).forEach(r => { const v = r.value(state); assert.ok(typeof v === 'string' || (typeof v === 'number' && isFinite(v)), name + ': read-out "' + r.label + '" is ' + v + ' ' + where); });
    assert.deepStrictEqual(plot.calls.bad.concat(scene.calls.bad), [], name + ': a drawing call got a number that is not finite ' + where);
  };
  if (cfg.scene3d && cfg.scene3d.setup) cfg.scene3d.setup(scene, state, api);
  if (cfg.init) cfg.init(api);
  drawAll('at the start');
  assert.ok(cfg.steps && cfg.steps.length >= 4, name + ': at least four steps');
  cfg.steps.forEach((s, i) => {
    assert.ok(s.title && s.see && s.say, name + ': step ' + (i + 1) + ' needs title, see and say');
    if (s.enter) s.enter(api); drawAll('after entering step ' + (i + 1));
  });
  for (let i = cfg.steps.length - 1; i >= 0; i--) { if (cfg.steps[i].enter) cfg.steps[i].enter(api); drawAll('after going back to step ' + (i + 1)); }
  // A step must not depend on the steps before it: entered from a fresh page, it must give the same picture state as when reached in order.
  const snap = () => JSON.stringify(Object.keys(state).sort().map(k => [k, typeof state[k] === 'number' ? Math.round(state[k] * 1e9) / 1e9 : state[k]]));
  const inOrder = []; Object.keys(state).forEach(k => delete state[k]); Object.assign(state, cfg.state || {});
  cfg.steps.forEach(s => { if (s.enter) s.enter(api); inOrder.push(snap()); });
  cfg.steps.forEach((s, i) => {
    if (i === 0 || !s.enter) return;
    cfg.steps[cfg.steps.length - 1].enter && cfg.steps[cfg.steps.length - 1].enter(api); if (cfg.steps[0].enter) cfg.steps[0].enter(api); s.enter(api);
    assert.strictEqual(snap(), inOrder[i], name + ': step ' + (i + 1) + ' gives a different picture when it is reached by jumping than when it is reached in order; its enter() must set every state value it relies on');
  });
  assert.ok(cfg.controls && cfg.controls.length >= 1, name + ': at least one control');
  cfg.controls.forEach(c => {
    if (c.type === 'button') { c.click(api); drawAll('after button ' + c.label); return; }
    assert.ok(c.key in state, name + ': control "' + c.label + '" names a state key that does not exist: ' + c.key);
    const values = c.type === 'check' ? [true, false] : c.type === 'choice' ? c.options.map(o => o[0]) : [c.min, c.max, (c.min + c.max) / 2];
    const before = state[c.key];
    values.forEach(v => { state[c.key] = v; if (c.change) c.change(api); drawAll('with ' + c.key + ' = ' + v); });
    state[c.key] = before;
  });
  if (cfg.tick) { state.playing = true; for (let i = 0; i < 120; i++) cfg.tick(state, 1 / 60, api); drawAll('after two seconds of play'); }
  assert.ok(cfg.predict && cfg.predict.length >= 2, name + ': at least two predict-first questions');
  cfg.predict.forEach(q => {
    const a = typeof q.answer === 'function' ? q.answer(state) : q.answer;
    assert.ok(typeof a === 'string' || (typeof a === 'number' && isFinite(a)), name + ': the answer to "' + q.q.slice(0, 40) + '" is ' + a);
    assert.ok(q.explain && q.explain.length > 10, name + ': a predict-first question needs an explanation');
    if (q.reveal) { q.reveal(api); drawAll('after a reveal'); }
  });
  assert.ok(plot.calls.n + scene.calls.n > 20, name + ': the picture draws something');
  return told;
}
// VIZ_ONLY=043_riemann_sums,045_surface_gradient limits the run to those pages.
const ONLY = (process.env.VIZ_ONLY || '').split(',').map(s => s.trim()).filter(Boolean);
for (const js of fs.readdirSync(PAGES).filter(f => f.endsWith('.js') && f !== 'manifest.js' && (!ONLY.length || ONLY.includes(f.slice(0, -3)))).sort()) {
  test('page ' + js, () => { const cfg = load(js); assert.ok(cfg, js + ' must call Viz.page'); exercise(cfg, js); });
}
// Page 007 has a button and two revealed answers that show an example other than the current step's. Each must
// replace the step's words with words about the picture it shows (found by the third review of lesson 007, 2026-12-09).
if (!ONLY.length || ONLY.includes('007_two_sides_and_the_sign_flip')) test('page 007 says what its button and its revealed answers show', () => {
  const told = exercise(load('007_two_sides_and_the_sign_flip.js'), '007');
  assert.strictEqual(told.length, 3, 'the button and the two reveals each call api.tell once');
  const [button, first, second] = told;
  assert.ok(/−3x ≥ 12/.test(button[0]) && /y = −3x/.test(button[1]) && /\(−∞, −4\]/.test(button[1]) && /x ≤ −4/.test(button[1]), 'the button describes −3x ≥ 12 and its solution');
  assert.ok(/3x \+ 2 = 11/.test(first[0]) && /x = 3/.test(first[1]), 'the first reveal describes 3x + 2 = 11');
  assert.ok(/−3x ≥ 12/.test(second[0]) && /y = −4/.test(second[1]) && !/starts as/.test(second[1]), 'the second reveal describes the finished picture');
  // the numbers the words claim: 12 / (−3) = −4, and at x = −4 the original reads 12 ≥ 12
  assert.strictEqual(12 / -3, -4); assert.strictEqual(-3 * -4, 12);
});

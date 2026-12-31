/* walk_all.js: a tool for checking every page at once, in a real browser. Load it into the gallery
   (prereq/viz/index.html), from the browser's console:

       var s = document.createElement('script'); s.src = 'tools/walk_all.js'; document.body.appendChild(s);

   It opens each page of the gallery in a frame, at two window shapes (wider than tall, so the steps sit beside the
   picture; taller than wide, so they sit under it), with ?still=1, and for each one:
     - waits until the page has shown its first step (a page whose script failed never does);
     - presses Next through every step and then Back to the first, and reads the step counter at both ends;
     - compares the size the picture was drawn for with the size of the box it is shown in (they must agree, or the
       picture is stretched and a drag is read at the wrong place);
     - collects every script error the page raises while this happens.
   A page redraws its picture for a new box size when the browser paints the next frame. A browser paints no frame
   for a window that is hidden or covered, so the size comparison is made only after two frames have been painted.
   When none arrives within a second and a half, the comparison is not made and the page is listed under
   "unpainted" in place of a fault: bring the window to the front and run the tool again for those pages.
   window.__walk is a promise of {pages, checks, faults, unpainted}: faults is a list of short lines, empty when all
   is well; unpainted is the list of checks whose size comparison could not be made.
   This looks at behaviour, not at whether a picture is right: that still needs eyes (see contact_sheet.js). */
window.__walk = (async function () {
  'use strict';
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const shapes = [['wide', 1400, 800], ['tall', 1000, 1200]];
  const faults = [], unpainted = []; let checks = 0;
  // true once the frame's window has painted twice; false when it has not within 1.5 s (hidden or covered window)
  const painted = win => new Promise(done => {
    let finished = false;
    const end = value => { if (!finished) { finished = true; done(value); } };
    win.requestAnimationFrame(() => win.requestAnimationFrame(() => end(true)));
    setTimeout(() => end(false), 1500);
  });
  const frame = document.createElement('iframe');
  frame.style.cssText = 'position:fixed;left:0;top:0;border:0;opacity:0.02;pointer-events:none;z-index:-1';
  document.body.appendChild(frame);
  for (const page of window.VIZ_PAGES) {
    const stem = page.file.replace(/\.html$/, '');
    for (const [shape, w, h] of shapes) {
      checks++;
      const say = msg => faults.push(stem + ' (' + shape + '): ' + msg);
      frame.style.width = w + 'px'; frame.style.height = h + 'px';
      const loaded = new Promise(r => { frame.onload = r; });
      frame.src = 'pages/' + page.file + '?still=1';
      await loaded;
      const win = frame.contentWindow, doc = frame.contentDocument, errors = [];
      win.addEventListener('error', e => errors.push(String(e.message || e)));
      win.addEventListener('unhandledrejection', e => errors.push('rejected: ' + String(e.reason)));
      let title = null;
      for (let t = 0; t < 100 && !(title && title.textContent); t++) { await sleep(100); title = doc.querySelector('.viz-step-title'); }
      if (!(title && title.textContent)) { say('never showed its first step'); continue; }
      const next = doc.querySelector('.viz-nav .primary'), back = doc.querySelector('.viz-nav button:not(.primary)');
      const count = () => doc.querySelector('.viz-nav .count').textContent.replace('step ', '').replace(' of ', '/');
      const n = parseInt(count().split('/')[1], 10);
      for (let i = 1; i < n; i++) { next.click(); await sleep(60); }
      if (count() !== n + '/' + n) say('after Next through every step the counter reads ' + count());
      await sleep(250);
      const canvas = doc.querySelector('#stage') || doc.querySelector('#stage3d canvas');
      if (!canvas) { say('no picture'); continue; }
      const wasPainted = await painted(win);          // measure only after the page had the chance to redraw
      const box = canvas.getBoundingClientRect(), dpr = win.devicePixelRatio || 1;
      if (!wasPainted) unpainted.push(stem + ' (' + shape + ')');
      else if (Math.abs(canvas.width - box.width * dpr) > 1.5 || Math.abs(canvas.height - box.height * dpr) > 1.5)
        say('drawn for ' + canvas.width + 'x' + canvas.height + ' but shown in ' + Math.round(box.width * dpr) + 'x' + Math.round(box.height * dpr));
      if (box.width < 300 || box.height < 200) say('the picture is only ' + Math.round(box.width) + 'x' + Math.round(box.height));
      const side = shape === 'wide' ? 'grid' : 'block', got = win.getComputedStyle(doc.querySelector('.viz-main')).display;
      if (got !== side) say('layout is ' + got + ', expected ' + side);
      for (let i = 1; i < n; i++) { back.click(); await sleep(30); }
      if (count() !== '1/' + n) say('after Back to the start the counter reads ' + count());
      await sleep(80);
      errors.forEach(e => say('script error: ' + e.slice(0, 160)));
    }
  }
  frame.remove();
  return { pages: window.VIZ_PAGES.length, checks, faults, unpainted };
})();

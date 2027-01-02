// LoWSP project page: shared timeline for the animated figures.
// Every figure is a pure function draw(t), so it can be played, paused, scrubbed
// and jumped between chapters. A figure rewinds when it has left the screen, so it plays
// from the start every time the reader scrolls back to it. A figure paused by hand stays put.
(() => {
  'use strict';
  const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
  const smooth = x => { x = clamp(x); return x * x * (3 - 2 * x); };
  const outCubic = x => 1 - Math.pow(1 - clamp(x), 3);
  const outBack = x => { x = clamp(x); const c = 1.55; return 1 + (c + 1) * Math.pow(x - 1, 3) + c * Math.pow(x - 1, 2); };
  const lerp = (a, b, k) => a + (b - a) * k;
  const seg = (t, a, b) => clamp((t - a) / (b - a));
  const rng = seed => () => (seed = (seed * 16807) % 2147483647) / 2147483647;

  // Monotone cubic through [time, value] keys: smooth motion that never overshoots.
  function track(keys) {
    const n = keys.length, d = [], m = [];
    for (let i = 0; i < n - 1; i++) d.push((keys[i + 1][1] - keys[i][1]) / (keys[i + 1][0] - keys[i][0]));
    for (let i = 0; i < n; i++) {
      if (i === 0 || i === n - 1) m.push(0);
      else m.push(d[i - 1] * d[i] <= 0 ? 0 : 2 * d[i - 1] * d[i] / (d[i - 1] + d[i]));
    }
    return t => {
      if (t <= keys[0][0]) return keys[0][1];
      if (t >= keys[n - 1][0]) return keys[n - 1][1];
      let i = 0; while (t > keys[i + 1][0]) i++;
      const h = keys[i + 1][0] - keys[i][0], s = (t - keys[i][0]) / h, s2 = s * s, s3 = s2 * s;
      return (2 * s3 - 3 * s2 + 1) * keys[i][1] + (s3 - 2 * s2 + s) * h * m[i]
        + (3 * s2 - 2 * s3) * keys[i + 1][1] + (s3 - s2) * h * m[i + 1];
    };
  }

  const ICON = {
    play: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 2.6v10.8a.6.6 0 0 0 .9.5l8.6-5.4a.6.6 0 0 0 0-1L5.4 2.1a.6.6 0 0 0-.9.5z"/></svg>',
    pause: '<svg viewBox="0 0 16 16" aria-hidden="true"><rect x="3.4" y="2.4" width="3.3" height="11.2" rx="1"/><rect x="9.3" y="2.4" width="3.3" height="11.2" rx="1"/></svg>',
    again: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.2a5.8 5.8 0 1 0 5.7 6.9h-1.8A4.05 4.05 0 1 1 8 3.95c1.1 0 2.1.45 2.85 1.2L8.9 7.1h5V2.1l-1.8 1.8A5.8 5.8 0 0 0 8 2.2z"/></svg>'
  };

  /* options: root, bar, caption, chapters [{name, text, start}], end, hold, loop, draw(t) */
  function player(o) {
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const { chapters, end, draw } = o;
    let t = reduced.matches ? end : 0, held = 0, active = -1;
    let playing = !reduced.matches, stopped = false, visible = false, last = 0, raf = 0, dog = 0;

    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'tl-play';
    const rail = document.createElement('div');
    rail.className = 'tl-rail'; rail.setAttribute('role', 'group'); rail.setAttribute('aria-label', 'Animation steps');
    const steps = chapters.map((c, i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'tl-step';
      b.style.flexGrow = ((chapters[i + 1] ? chapters[i + 1].start : end) - c.start).toFixed(2);
      b.innerHTML = '<span class="tl-bar"><i></i></span><span class="tl-name"></span>';
      b.lastChild.textContent = c.name;
      rail.append(b);
      return { b, fill: b.querySelector('i'), a: c.start, z: chapters[i + 1] ? chapters[i + 1].start : end };
    });
    o.bar.classList.add('tl'); o.bar.append(btn, rail);

    function paint() {
      let k = 0;
      steps.forEach((s, i) => { s.fill.style.transform = `scaleX(${seg(t, s.a, s.z).toFixed(4)})`; if (t >= s.a) k = i; });
      if (k !== active) {
        active = k;
        steps.forEach((s, i) => i === k ? s.b.setAttribute('aria-current', 'step') : s.b.removeAttribute('aria-current'));
        if (o.caption) o.caption.textContent = chapters[k].text;
      }
      draw(t);
    }
    function face() {
      const ended = t >= end && !playing;
      btn.innerHTML = playing ? ICON.pause : ended ? ICON.again : ICON.play;
      btn.setAttribute('aria-label', playing ? 'Pause animation' : ended ? 'Replay animation' : 'Play animation');
    }
    function tick(now) {
      const dt = Math.min(80, Math.max(0, now - last)) / 1000; last = now;
      if (t < end) { t = Math.min(end, t + dt); paint(); if (t >= end && !o.loop) { playing = false; face(); stop(); return; } }
      else { held += dt; if (held >= (o.hold || 0)) { held = 0; t = 0; paint(); } }
      next();
    }
    // requestAnimationFrame, with a timer behind it for viewers that throttle it.
    function next() {
      stop();
      raf = requestAnimationFrame(n => { clearTimeout(dog); tick(n); });
      dog = setTimeout(() => { cancelAnimationFrame(raf); tick(performance.now()); }, 200);
    }
    function stop() { cancelAnimationFrame(raf); clearTimeout(dog); }
    function sync() { stop(); face(); if (playing && visible && !document.hidden) { last = performance.now(); next(); } }
    function seek(x) { t = clamp(x, 0, end); held = 0; paint(); face(); }

    btn.addEventListener('click', () => { if (!playing && t >= end) seek(0); playing = !playing; stopped = !playing; sync(); });
    steps.forEach(s => s.b.addEventListener('click', e => {
      if (e.detail === 0) { seek(s.a + .001); playing = true; sync(); }       // keyboard
    }));
    // Click a step to play from its start, or drag along the rail to scrub.
    let drag = null;
    const at = x => {
      for (const s of steps) { const r = s.b.getBoundingClientRect(); if (x <= r.right || s === steps[steps.length - 1]) return s.a + clamp((x - r.left) / r.width) * (s.z - s.a); }
      return end;
    };
    rail.addEventListener('pointerdown', e => { if (e.button) return; drag = { x: e.clientX, moved: false, was: playing }; });
    addEventListener('pointermove', e => {
      if (!drag) return;
      if (!drag.moved && Math.abs(e.clientX - drag.x) < 5) return;
      drag.moved = true; playing = false; sync(); seek(at(e.clientX));
    });
    const drop = e => {
      if (!drag) return;
      const d = drag; drag = null;
      if (d.moved) { playing = d.was && t < end; sync(); return; }
      if (e.type === 'pointercancel') return;
      const s = steps.find(q => q.b.contains(e.target));
      if (s) { seek(s.a + .001); playing = true; sync(); }
    };
    addEventListener('pointerup', drop); addEventListener('pointercancel', drop);
    rail.addEventListener('keydown', e => {
      const k = { ArrowRight: .5, ArrowLeft: -.5 }[e.key];
      if (k) { e.preventDefault(); playing = false; sync(); seek(t + k); }
    });

    document.addEventListener('visibilitychange', sync);
    reduced.addEventListener('change', () => { if (reduced.matches) { playing = false; seek(end); sync(); } });
    const need = o.threshold || .3;
    new IntersectionObserver(es => {
      const e = es[es.length - 1], now = e.intersectionRatio >= need - .01;
      if (e.intersectionRatio === 0 && !stopped && !reduced.matches) { playing = true; if (t > 0) seek(0); }   // gone: rewind
      if (visible !== now) { visible = now; sync(); }
    }, { threshold: [0, need] }).observe(o.root);
    paint(); face();
    return { redraw: () => draw(t), get time() { return t; }, get playing() { return playing; }, seek, go(x) { seek(x); playing = true; sync(); }, pause() { playing = false; sync(); } };
  }

  // Calls fn(width) now and whenever the width of node changes.
  function onWidth(node, fn) {
    let w = 0;
    const run = () => { const n = Math.round(node.clientWidth); if (n && n !== w) { w = n; fn(n); } };
    new ResizeObserver(run).observe(node); run();
  }
  const NS = 'http://www.w3.org/2000/svg';
  const svgEl = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.append(n);
    return n;
  };
  window.LoWSP = { player, track, clamp, smooth, outCubic, outBack, lerp, seg, rng, onWidth, svgEl };
})();

// Hero animation: weight-space programming seen from the residual stream.
// The 64 decoder blocks of Qwen2.5-VL-32B lie along the stream. Each block owns two
// matrices that write into it: the attention output (up) and the MLP down projection (down).
// Scores, kept matrices and edits are synthetic and serve as an illustration only.
(() => {
  'use strict';
  const host = document.getElementById('streamFig');
  if (!host || !window.LoWSP) return;
  const { player, clamp, smooth, outCubic, outBack, lerp, seg, rng, onWidth, svgEl } = window.LoWSP;

  const BLOCKS = 64, N = 128, PASSES = 5;
  const INK = '#2b2f36', MUTED = '#6b7280', OPEN = '#a9c4f2', SLATE = '#8a94a3', FROZEN = '#dde2e8',
    KEEP = '#2a6fdb', FINAL = '#173f8a', FALSE = '#d1502b', TRUE = '#0c8a78';

  // Kept matrices sit in the middle-to-late blocks, in line with the layer-wise finding.
  const PICK = [[30, 1], [33, 0], [36, 1], [38, 0], [41, 1], [43, 0], [45, 1], [47, 0], [49, 1], [52, 0], [54, 1], [57, 0], [59, 1], [61, 0]];
  const kept = new Set(PICK.map(([b, m]) => 2 * b + m));
  const rand = rng(11);
  const mats = Array.from({ length: N }, (_, i) => {
    const block = i >> 1, last = block === BLOCKS - 1;
    const r = rand(), score = kept.has(i) ? .8 + .2 * r : last ? .46 + .1 * r : .1 + .26 * block / 63 + .24 * r;
    return { i, block, down: i & 1, last, kept: kept.has(i), score, jitter: rand() };
  });
  const CUT = .72, H0 = .42;

  // One group of edits per forward pass. Both programmers edit three or four matrices each time.
  const EDITS_LOCAL = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13]].map(g => g.map(k => 2 * PICK[k][0] + PICK[k][1]));
  EDITS_LOCAL[4].push(126, 127);
  const EDITS_OPEN = [[16, 19, 22], [93, 96, 99], [42, 45, 48], [115, 118, 121], [66, 69, 72]];
  const passOf = list => { const m = new Map(); list.forEach((g, p) => g.forEach(i => m.set(i, p))); return m; };
  const passLocal = passOf(EDITS_LOCAL), passOpen = passOf(EDITS_OPEN);

  const T = { score: 2.3, local: 7.4, prog: 11.6, end: 19.6 };
  const P0 = T.prog + .25, PD = 1.45;
  const chapters = [
    { name: 'Network', start: 0, text: 'Video and question flow through 64 decoder layers. Each layer has two matrices that write into the residual stream, which leaves 128 places to edit.' },
    { name: 'Score', start: T.score, text: 'LoWSP compares false affirmations with true affirmations. A tall bar marks a matrix that writes very differently along the hallucination direction d for the two groups.' },
    { name: 'Localize', start: T.local, text: 'The matrices with the highest scores stay editable, together with the two matrices of the final layer. All other matrices are frozen.' },
    { name: 'Program', start: T.prog, text: 'Both programmers now get the same five forward passes. The unlocalized one still has to find where to edit, whereas LoWSP spends every pass on how to edit.' }
  ];

  let g = null;
  function build(W) {
    const compact = W < 640;
    const L = compact ? 34 : 122, R = compact ? 16 : 72, up = compact ? 46 : 72, dn = up * .86, head = 30, gap = compact ? 48 : 52;
    const step = (W - L - R) / BLOCKS, bw = Math.max(2, step * .64);
    const y1 = head + up + 6, y2 = y1 + dn + gap + head + up, H = y2 + dn + 58;
    host.textContent = '';
    const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, width: W, height: H, 'aria-hidden': 'true' }, host);
    const X = b => L + (b + .5) * step;
    const text = (parent, x, y, s, cls, anchor) => { const n = svgEl('text', { x, y, class: cls || '', 'text-anchor': anchor || 'start' }, parent); n.textContent = s; return n; };

    function lane(y, name, ours) {
      const G = svgEl('g', {}, svg), top = y - up - 6;
      const title = text(G, 0, top - 14, '', 'st-title');
      const a = svgEl('tspan', {}, title); a.textContent = name;
      const status = svgEl('tspan', { class: 'st-status', dx: 10 }, title);
      // input frames, stream and answer
      if (!compact) {
        for (let k = 2; k >= 0; k--) svgEl('rect', { x: 6 + k * 6, y: y - 15 - k * 4, width: 30, height: 21, rx: 2.5, fill: k ? '#eef1f5' : '#fff', stroke: '#9aa4b2', 'stroke-width': 1.1 }, G);
        svgEl('path', { d: `M17 ${y - 9.5}l8 5-8 5z`, fill: '#6b7280' }, G);
        text(G, 6, y + 24, 'video +', 'st-small'); text(G, 6, y + 38, 'question', 'st-small');
        text(G, W - R + 22, y + 4.5, 'answer', 'st-small');
        text(G, L - 12, y - up * .5, '', 'st-math', 'end').innerHTML = 'W<tspan class="st-sub" dy="4">O</tspan>';
        text(G, L - 12, y + dn * .62, '', 'st-math', 'end').innerHTML = 'W<tspan class="st-sub" dy="4">down</tspan>';
      } else {
        svgEl('rect', { x: 1, y: y - 9, width: 24, height: 18, rx: 2.5, fill: '#fff', stroke: '#9aa4b2', 'stroke-width': 1.1 }, G);
        svgEl('path', { d: `M10 ${y - 4.5}l7 4.5-7 4.5z`, fill: '#6b7280' }, G);
      }
      const x0 = compact ? 27 : 52, x1 = W - R + (compact ? 6 : 10);
      svgEl('path', { d: `M${x0} ${y}H${x1}`, stroke: '#cfd6df', 'stroke-width': 5, 'stroke-linecap': 'round' }, G);
      svgEl('path', { d: `M${x1 - 1} ${y - 5}l7 5-7 5z`, fill: '#cfd6df' }, G);
      const bars = mats.map(m => svgEl('rect', { x: (X(m.block) - bw / 2).toFixed(2), width: bw.toFixed(2), rx: Math.min(2, bw / 3).toFixed(2) }, G));
      const marks = mats.map(m => (ours ? passLocal : passOpen).has(m.i) ? svgEl('path', { d: 'M0-4.6L4.6 0 0 4.6-4.6 0z', class: 'st-mark' }, G) : null);
      const comet = c => { const q = svgEl('g', {}, G); q.dots = Array.from({ length: 9 }, (_, k) => svgEl('circle', { r: (4.4 - k * .38).toFixed(2), fill: c, opacity: (1 - k / 9).toFixed(2) }, q)); return q; };
      const c0 = comet(INK), cf = ours ? comet(FALSE) : null, ct = ours ? comet(TRUE) : null;
      // programmer window
      const win = svgEl('g', { class: 'st-win' }, G);
      win.box = svgEl('rect', { y: y - up - 9, height: up + dn + 18, rx: 7 }, win);
      win.tag = text(win, 0, y + dn + 25, compact ? 'programmer' : 'LLM programmer', 'st-tag', 'middle');
      // pass counter
      const pips = svgEl('g', {}, G); pips.dots = [];
      for (let k = 0; k < PASSES; k++) {
        const cx = W - 6 - (PASSES - 1 - k) * 15;
        svgEl('circle', { cx, cy: top - 19, r: 4.6, class: 'st-pip' }, pips);
        pips.dots.push(svgEl('circle', { cx, cy: top - 19, r: 4.6, fill: INK }, pips));
      }
      if (!compact) text(pips, W - 6 - PASSES * 15 - 2, top - 14.5, 'forward passes', 'st-small', 'end');
      return { G, y, top, status, bars, marks, c0, cf, ct, win, pips };
    }
    const open = lane(y1, 'Unlocalized WSP', false), ours = lane(y2, 'LoWSP (ours)', true);

    // threshold and its label, group key, final-block label, block axis
    const cut = svgEl('g', { class: 'st-cut' }, svg);
    const cutUp = svgEl('path', {}, cut), cutDn = svgEl('path', {}, cut);
    const key = svgEl('g', {}, svg), ky = ours.top - 14;
    const tail = compact ? '' : ' affirmations';
    text(key, W, ky, '', 'st-small', 'end').innerHTML = `<tspan fill="${FALSE}">●</tspan> false${tail}<tspan fill="${TRUE}" dx="14">●</tspan> true${tail}`;
    const fin = svgEl('g', {}, svg);
    if (!compact) { text(fin, W - R + 14, ours.y - 40, 'final', 'st-small st-fin'); text(fin, W - R + 14, ours.y - 25, 'layer', 'st-small st-fin'); }
    const ay = y2 + dn + 50;
    text(svg, X(0), ay, 'layer 1', 'st-small', 'middle').setAttribute('text-anchor', compact ? 'start' : 'middle');
    text(svg, X(63), ay, 'layer 64', 'st-small', 'middle').setAttribute('text-anchor', compact ? 'end' : 'middle');
    g = { W, L, R, X, step, up, dn, open, ours, cut, cutUp, cutDn, key, fin, bw, x0: compact ? 27 : 52, x1: W - R + 8 };
  }

  const mix = (a, b, k) => {
    k = clamp(k); const p = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)); const u = p(a), v = p(b);
    return `rgb(${u.map((c, i) => Math.round(lerp(c, v[i], k))).join(',')})`;
  };
  const show = (n, o) => n.setAttribute('opacity', clamp(o).toFixed(3));
  function comet(q, f, y, fade) {
    show(q, fade); if (fade <= 0) return;
    const x = lerp(g.x0, g.x1, f);
    q.dots.forEach((d, k) => { d.setAttribute('cx', Math.max(g.x0, x - k * 5).toFixed(1)); d.setAttribute('cy', y); });
  }
  function bar(l, m, h, fill, mark) {
    const full = m.down ? g.dn : g.up, px = Math.max(1.5, h * full), r = l.bars[m.i];
    r.setAttribute('y', (m.down ? l.y + 5 : l.y - 5 - px).toFixed(2));
    r.setAttribute('height', px.toFixed(2)); r.setAttribute('fill', fill);
    const k = l.marks[m.i];
    if (k) {
      k.setAttribute('transform', `translate(${g.X(m.block).toFixed(1)} ${(m.down ? l.y + 5 + px : l.y - 5 - px).toFixed(1)}) scale(${mark.toFixed(3)})`);
      show(k, mark > .01 ? 1 : 0);
    }
  }
  function windowAt(l, list, t) {
    const o = seg(t, P0 - .35, P0) ; show(l.win, o); if (!o) return;
    const span = q => { const b = list[q].map(i => i >> 1); return [Math.min(...b), Math.max(...b)]; };
    const p = clamp(Math.floor((t - P0) / PD), 0, PASSES - 1), into = smooth(seg(t, P0 + p * PD - .1, P0 + p * PD + .38));
    const a = span(Math.max(0, p - 1)), b = span(p);
    const x0 = lerp(g.X(a[0]), g.X(b[0]), into) - g.step * .9 - 3, x1 = lerp(g.X(a[1]), g.X(b[1]), into) + g.step * .9 + 3;
    l.win.box.setAttribute('x', x0.toFixed(1)); l.win.box.setAttribute('width', (x1 - x0).toFixed(1));
    const half = l.win.tag.textContent.length * 3.7;
    l.win.tag.setAttribute('x', clamp((x0 + x1) / 2, half, g.W - half).toFixed(1));
  }
  const setText = (n, s) => { if (n.textContent !== s) n.textContent = s; };

  function draw(t) {
    if (!g) return;
    const { open, ours, up, dn } = g;
    // intro pulse and the pulses of the five evaluation passes
    let f = seg(t, .3, 2.1), a = f > 0 && f < 1 ? 1 : 0;
    const p = Math.floor((t - P0) / PD);
    if (p >= 0 && p < PASSES) { f = seg(t, P0 + p * PD + .55, P0 + p * PD + 1.32); a = f > 0 && f < 1 ? 1 : 0; }
    comet(open.c0, f, open.y, a); comet(ours.c0, f, ours.y, a);
    // the two groups run through the stream and reveal the scores
    const run = seg(t, T.score + .3, T.score + 4.3), on = run > 0 && run < 1 ? 1 : 0;
    comet(ours.cf, run, ours.y - 4, on); comet(ours.ct, run, ours.y + 4, on);
    show(g.key, seg(t, T.score, T.score + .4) * (1 - seg(t, T.local - .1, T.local + .3)));

    const level = lerp(1.12, CUT, smooth(seg(t, T.local + .2, T.local + 1.7)));
    const cutOn = seg(t, T.local, T.local + .3) * (1 - seg(t, T.local + 2.5, T.local + 2.9));
    show(g.cut, cutOn);
    const x0 = g.L - 4, x1 = g.W - g.R + 4;
    g.cutUp.setAttribute('d', `M${x0} ${(ours.y - 5 - level * up).toFixed(1)}H${x1}`);
    g.cutDn.setAttribute('d', `M${x0} ${(ours.y + 5 + level * dn).toFixed(1)}H${x1}`);
    show(g.fin, seg(t, T.local + 2.8, T.local + 3.2) * (1 - seg(t, T.prog, T.prog + .3)));

    const head = lerp(g.x0, g.x1, run);
    for (const m of mats) {
      const born = outBack(seg(t, .05 + m.block * .012, .5 + m.block * .012));
      // unlocalized lane: every matrix stays open and unranked
      const eo = passOpen.has(m.i) ? outBack(seg(t, P0 + passOpen.get(m.i) * PD + .22, P0 + passOpen.get(m.i) * PD + .55)) : 0;
      bar(open, m, H0 * born, OPEN, eo);
      // LoWSP lane
      const reach = run >= 1 ? 1 : run <= 0 ? 0 : clamp((head - g.X(m.block)) / 46);
      let h = lerp(H0 * born, m.score, outBack(reach)), c = mix(OPEN, SLATE, reach), e = 0;
      if (t > T.local) {
        if (m.kept) { const k = clamp((m.score - level) / .035); c = mix(SLATE, KEEP, k); h = m.score * (1 + .1 * Math.sin(Math.PI * k)); }
        else if (m.last) { const k = seg(t, T.local + 2.6, T.local + 3.1); c = mix(SLATE, FINAL, k); h = m.score * (1 + .16 * Math.sin(Math.PI * k)); }
        else { const k = outCubic(seg(t, T.local + 1.8 + m.jitter * .5, T.local + 2.5 + m.jitter * .5)); c = mix(SLATE, FROZEN, k); h = lerp(m.score, .09, k); }
        if (passLocal.has(m.i)) { const s = P0 + passLocal.get(m.i) * PD; e = outBack(seg(t, s + .22, s + .55)); }
      }
      bar(ours, m, h, c, e);
    }
    windowAt(open, EDITS_OPEN, t); windowAt(ours, EDITS_LOCAL, t);
    const pipOn = seg(t, T.prog, T.prog + .3);
    [open, ours].forEach(l => {
      show(l.pips, pipOn);
      l.pips.dots.forEach((d, k) => d.setAttribute('r', (4.6 * outBack(seg(t, P0 + k * PD + 1.25, P0 + k * PD + 1.45))).toFixed(2)));
    });
    setText(open.status, '128 editable');
    setText(ours.status, t < T.score ? '128 editable' : t < T.local ? 'scoring' : t < T.local + 2.6 ? 'keeping the top scores' : '16 editable, 112 frozen');
  }

  onWidth(host, w => { build(w); if (tl) tl.redraw(); });
  var tl = player({
    root: host, bar: document.getElementById('streamBar'), caption: document.getElementById('streamCaption'),
    chapters, end: T.end, hold: 2.8, loop: true, draw
  });
})();

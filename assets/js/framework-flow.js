// Framework overview (Figure 2 of the paper) as one continuous flow.
// The whole diagram is on screen from the start. Data travels along the connectors,
// and every stage lights up and works when the data reaches it. Three arrangements
// of the same stages keep the text readable without any scrolling.
(() => {
  'use strict';
  const host = document.getElementById('flowFig');
  if (!host || !window.LoWSP) return;
  const { player, clamp, smooth, outCubic, outBack, lerp, seg, onWidth, svgEl } = window.LoWSP;
  const INK = '#2b2f36', MUTED = '#6b7280', LINE = '#d5dae1', FALSE = '#d1502b', TRUE = '#0c8a78', DIR = '#173f8a', PURPLE = '#7b5cc4', KEEP = '#12917d';
  const HUES = ['#e8b73c', '#5a8fd6', '#d9623f', '#46a57c', '#8672cf', '#46a57c', '#8672cf', '#e58ab5', '#4fb3cc', '#a5c24c'];

  /* ---------- timeline ---------- */
  const T = { find: 5.2, local: 13.8, prog: 19.4, ans: 29.6, end: 35.4 };
  const LOOP = T.prog + 1, PASS = 1.72, PASSES = 5;
  const chapters = [
    { name: 'Read', start: 0, text: 'The video and the question pass through the frozen Video-MLLM. LoWSP reads the hidden state of the last prompt token, before the first answer token is generated.' },
    { name: 'Discover', start: T.find, text: 'The five layers with the highest AUROC are selected, and PCA compresses each of them to k components. A linear probe gives the hallucination score p(x), and its coefficients map back to a direction d of a layer in the hidden space.' },
    { name: 'Localize', start: T.local, text: 'Every output matrix is scored by the standardized gap between false affirmations (FA) and true affirmations (TA) along the direction d of a reference layer. The top-scored matrices and the two matrices of the final layer stay editable.' },
    { name: 'Program', start: T.prog, text: 'Each candidate edit is written into the localized matrices and tested on the development set, with at most five forward passes. If no edit passes every check, the original weights are kept.' },
    { name: 'Answer', start: T.ans, text: 'At inference, the weight-edited model answers directly. The probe, PCA and the programmer are no longer needed.' }
  ];
  // Outcome of the checks after each pass (illustration): FAR lower, BA higher, answers kept.
  const CHECKS = [[0, 0, 1], [1, 0, 1], [1, 1, 0], [1, 0, 1], [1, 1, 1]];
  const at = { A: 0, B: .9, C: 3.4, D: T.find, E: 7.4, F: 9.5, G: 11.7, H: T.local + .7, I: T.local + 1.4, J: T.prog + .5, K: T.prog + .8, N: T.ans + .8, L: T.ans + 1.4, M: T.ans + 3 };

  /* ---------- three arrangements: stage centers, connector corners, label places ---------- */
  const LAYOUTS = {
    wide: {
      W: 1120, H: 456, dir: 1,
      pos: { A: [56, 122], B: [190, 122], C: [309, 122], D: [346, 292], E: [408, 122], F: [524, 122], G: [680, 122], H: [680, 280], I: [916, 276], J: [860, 122], K: [1055, 122], N: [340, 416], L: [596, 416], M: [794, 416] },
      edges: { AB: [[111, 122], [127, 122]], BC: [[253, 122], [278, 122]], CE: [[340, 122], [371, 122]], DE: [[408, 240], [408, 170]], EF: [[444, 122], [469, 122]], FG: [[578, 122], [602, 122]], GH: [[680, 179], [680, 226]], HI: [[772, 280], [803, 280]], IJ: [[876, 236], [876, 171]], JB: [[860, 74], [860, 36], [190, 36], [190, 70]], JK: [[929, 108], [990, 108]], KJ: [[991, 138], [930, 138]], KL: [[1055, 176], [1055, 372], [596, 372], [596, 386]], NL: [[416, 416], [492, 416]], LM: [[700, 416], [757, 416]] },
      tags: { JB: [525, 26, 'middle'], DE: [418, 236, 'start'], GH: [697, 208, 'start'], JK: [959, 98, 'middle'], KJ: [959, 158, 'middle'], KL: [916, 363, 'middle'], note: [22, 412, 'start'], probe: [524, 184, 'middle'] }
    },
    mid: {
      W: 700, H: 676, dir: 1,
      pos: { A: [58, 84], B: [205, 84], C: [336, 84], D: [372, 252], E: [448, 84], F: [588, 84], G: [588, 250], H: [588, 408], I: [350, 404], J: [96, 402], K: [96, 556], N: [330, 632], L: [506, 556], M: [660, 632] },
      edges: { AB: [[113, 84], [142, 84]], BC: [[268, 84], [305, 84]], CE: [[367, 84], [411, 84]], DE: [[448, 202], [448, 132]], EF: [[484, 84], [533, 84]], FG: [[588, 131], [588, 193]], GH: [[588, 307], [588, 354]], HI: [[495, 406], [452, 406]], IJ: [[238, 406], [166, 406]], JB: [[96, 354], [96, 204], [205, 204], [205, 137]], JK: [[80, 450], [80, 501]], KJ: [[112, 502], [112, 451]], KL: [[160, 556], [402, 556]], NL: [[406, 632], [470, 632], [470, 587]], LM: [[542, 586], [542, 632], [623, 632]] },
      tags: { JB: [105, 226, 'start'], DE: [439, 176, 'end'], GH: [571, 334, 'end'], JK: [72, 480, 'end'], KJ: [120, 480, 'start'], KL: [281, 546, 'middle'], note: [34, 630, 'start'], probe: [578, 152, 'end'] }, short: 1
    },
    slim: {
      W: 350, H: 1100, dir: -1,
      pos: { A: [62, 78], B: [262, 78], C: [312, 268], D: [264, 426], E: [206, 268], F: [80, 268], G: [94, 424], H: [175, 580], I: [180, 732], J: [89, 868], K: [276, 868], N: [96, 1072], L: [175, 996], M: [268, 1072] },
      edges: { AB: [[117, 78], [199, 78]], BC: [[312, 130], [312, 249]], CE: [[283, 268], [243, 268]], DE: [[206, 376], [206, 317]], EF: [[170, 268], [135, 268]], FG: [[80, 315], [80, 367]], GH: [[110, 481], [110, 527]], HI: [[175, 658], [175, 686]], IJ: [[89, 782], [89, 820]], JB: [[21, 868], [7, 868], [7, 188], [236, 188], [236, 131]], JK: [[158, 854], [211, 854]], KJ: [[212, 884], [159, 884]], KL: [[276, 922], [276, 944], [175, 944], [175, 965]], NL: [[96, 1052], [96, 1027]], LM: [[268, 1026], [268, 1051]] },
      tags: { JB: [18, 206, 'start'], DE: [216, 358, 'start'], GH: [127, 509, 'start'], JK: [185, 845, 'middle'], KJ: [185, 902, 'middle'], KL: [268, 937, 'end'], note: null, probe: [90, 335, 'start'] }, short: 1
    }
  };

  let g = null;
  const add = (p, tag, a) => svgEl(tag, a, p);
  const text = (p, x, y, s, c, anchor = 'middle', fill) => { const n = add(p, 'text', { x, y, class: c, 'text-anchor': anchor }); if (fill) n.setAttribute('fill', fill); n.textContent = s; return n; };
  const rich = (p, x, y, html, c, anchor = 'middle') => { const n = text(p, x, y, '', c, anchor); n.innerHTML = html; return n; };
  const box = (p, w, h, fill, stroke, r = 9) => add(p, 'rect', { x: -w / 2, y: -h / 2, width: w, height: h, rx: r, fill, stroke, 'stroke-width': 1.5 });
  const sub = (s, up) => `<tspan class="fl-sub${/^[mK]$/.test(s) ? ' fl-si' : ''}" dy="${up ? -6 : 4}">${s}</tspan>`;
  const STEP = '<tspan class="fl-sub" dy="-5">(<tspan class="fl-it">t</tspan>)</tspan>';                 // step of the programmer
  // Shrinks a formula that is wider than its box, so that it never touches the border whatever font is used.
  const fit = (n, max) => { n.removeAttribute('transform'); const b = n.getBBox(), k = Math.min(1, max / b.width), x = b.x + b.width / 2, y = b.y + b.height / 2; if (k < 1) n.setAttribute('transform', `translate(${x} ${y}) scale(${k.toFixed(3)}) translate(${-x} ${-y})`); return n; };
  const show = (n, o) => n.setAttribute('opacity', clamp(o).toFixed(3));

  /* ---------- stages, drawn around their own center ---------- */
  const STAGE = {
    A(p) {                                                       // video and question
      add(p, 'rect', { x: -54, y: -33, width: 108, height: 58, rx: 5, fill: '#22262d' });
      const f = [0, 1, 2].map(k => add(p, 'image', { href: `assets/img/clip-${k + 1}.jpg`, x: -50.5 + k * 34.2, y: -29, width: 32.6, height: 50, preserveAspectRatio: 'xMidYMid slice' }));
      const on = add(p, 'rect', { y: -29, width: 32.6, height: 50, fill: 'none', stroke: '#f0b429', 'stroke-width': 2.4, rx: 2 });
      rich(p, 0, 43, 'video <tspan class="fl-it">V</tspan>', 'fl-s'); rich(p, 0, 62, 'question <tspan class="fl-it">Q</tspan>: “Does', 'fl-s'); text(p, 0, 77, 'the person sit', 'fl-s'); text(p, 0, 92, 'down?”', 'fl-s');
      return t => { const k = Math.floor(clamp(t / 3) * 2.99); on.setAttribute('x', -50.5 + k * 34.2); f.forEach((n, i) => show(n, t > 3.2 || i === k ? 1 : .55)); show(on, t < 3.2 ? 1 : 0); };
    },
    B(p) {                                                       // Video-MLLM as a stack of layers
      box(p, 124, 102, '#dfeafa', '#2c5288'); text(p, 0, -28, 'Video-MLLM', 'fl-h');
      const L = Array.from({ length: 16 }, (_, i) => add(p, 'rect', { x: -53 + i * 6.7, y: -14, width: 4.8, height: 32, rx: 1.6 }));
      const edits = [8, 10, 12, 15];
      const own = rich(p, 0, 39, 'frozen weights <tspan class="fl-it">W</tspan>', 'fl-s'), trial = rich(p, 0, 39, 'trial <tspan class="fl-it">W</tspan> + Δ<tspan class="fl-it">W</tspan>' + STEP, 'fl-s');
      return t => {
        const w = seg(t, 1.2, 3.2) * 19, pass = Math.floor((t - LOOP) / PASS), u = t - LOOP - pass * PASS, inLoop = t > LOOP && pass < PASSES;
        const flash = inLoop ? seg(u, .95, 1.05) * (1 - seg(u, 1.45, 1.7)) : 0, run = inLoop ? seg(u, 1, 1.4) * 19 : -9;
        const test = t > LOOP + .95 && t < T.ans; show(own, test ? 0 : 1); show(trial, test ? 1 : 0);
        L.forEach((n, i) => {
          const wave = Math.max(Math.exp(-(((i - w + 1.5) / 1.5) ** 2)) * (t < 3.4 ? 1 : 0), run > 0 ? Math.exp(-(((i - run + 1.5) / 1.5) ** 2)) : 0), e = edits.includes(i) && test ? 1 : 0;
          n.setAttribute('fill', e ? KEEP : wave > .35 ? '#2a5fb0' : '#9dbbe6'); n.setAttribute('transform', `translate(0 ${(-3.5 * wave - (e ? 2.5 * flash : 0)).toFixed(2)})`);
        });
      };
    },
    C(p) {                                                       // pre-generation hidden state
      HUES.forEach((_, i) => add(p, 'rect', { x: -28 + (i % 5) * 11.5, y: -12 + Math.floor(i / 5) * 12.5, width: 9.6, height: 10.4, rx: 2, fill: '#dfe3e9' }));
      const c = HUES.map((h, i) => add(p, 'rect', { x: -28 + (i % 5) * 11.5, y: -12 + Math.floor(i / 5) * 12.5, width: 9.6, height: 10.4, rx: 2, fill: h }));
      rich(p, 0, 33, `<tspan class="fl-it">h</tspan>${sub('ℓ')}<tspan class="fl-sub" dy="-10">pre</tspan>`, 'fl-m'); text(p, 0, 53, 'last prompt', 'fl-s'); text(p, 0, 67, 'token', 'fl-s');
      return t => c.forEach((n, i) => { const k = outBack(seg(t, 3.7 + i * .09, 4.1 + i * .09)), x = -23.2 + (i % 5) * 11.5, y = -6.8 + Math.floor(i / 5) * 12.5; n.setAttribute('transform', `translate(${x} ${y}) scale(${k.toFixed(3)}) translate(${-x} ${-y})`); });
    },
    D(p) {                                                       // layer selection
      const v = [.2, .22, .26, .25, .33, .42, .52, .66, .84, .92, .97, 1, .95, .8, .74, .7], n = v.length;
      v.forEach((h, i) => add(p, 'rect', { x: -66 + i * 8.4, y: 30 - 56 * h, width: 6.8, height: 56 * h, rx: 1.4, fill: '#e6e9ee' }));
      const b = v.map((_, i) => add(p, 'rect', { x: -66 + i * 8.4, width: 6.8, rx: 1.4 }));
      add(p, 'path', { d: 'M-67 30H67', stroke: '#8a94a3', 'stroke-width': 1.2 }); rich(p, 0, 47, 'layers 1 to <tspan class="fl-it">L</tspan>', 'fl-s'); text(p, -67, -38, 'AUROC per layer', 'fl-s', 'start');
      const top = [8, 9, 10, 11, 12];
      return t => v.forEach((h, i) => { const k = outCubic(seg(t, T.find + .1 + i * .06, T.find + .7 + i * .06)), H = Math.max(1, 56 * h * k), s = top.includes(i) ? seg(t, 6.7 + (i - 8) * .07, 7 + (i - 8) * .07) : 0; b[i].setAttribute('y', 30 - H); b[i].setAttribute('height', H); b[i].setAttribute('fill', s > .5 ? PURPLE : '#c3cad4'); });
    },
    E(p, dir) {                                                  // PCA squeezes the state
      add(p, 'path', { d: `M${-35 * dir} -46L${35 * dir} -25V25L${-35 * dir} 46Z`, fill: '#f6e6f0', stroke: '#a4608c', 'stroke-width': 1.5, 'stroke-linejoin': 'round' });
      const q = HUES.map(h => add(p, 'rect', { x: -3.6, y: -3.6, width: 7.2, height: 7.2, rx: 1.6, fill: h }));
      text(p, 0, -3, 'PCA', 'fl-h fl-halo'); rich(p, 0, 15, '<tspan class="fl-it">D</tspan> → <tspan class="fl-it">k</tspan>', 'fl-s fl-halo');
      return t => q.forEach((n, i) => { const u = seg(t, 7.7 + (i % 5) * .22, 9 + (i % 5) * .22), y0 = (i % 2 ? 1 : -1) * (30 - Math.floor(i / 2) * 5.5), y1 = (i % 2 ? 1 : -1) * 6; n.setAttribute('transform', `translate(${(lerp(-32, 32, u) * dir).toFixed(1)} ${lerp(y0, y1, smooth(u)).toFixed(1)}) scale(${lerp(1, .62, u).toFixed(2)})`); show(n, u > 0 && u < 1 ? (i > 5 ? 1 - u : 1) * Math.min(1, u * 8, (1 - u) * 8) : 0); });
    },
    F(p) {                                                       // linear probe turns its boundary
      box(p, 106, 92, '#e4f3ec', '#3d9270'); text(p, 0, -27, 'Linear probe', 'fl-h');
      const c = [[-36, -6], [-28, 8], [-22, -8], [-14, 3], [-30, 22], [-10, -9], [-19, 16], [-4, 6]], f = [[36, 20], [28, 4], [22, 24], [14, 11], [33, -7], [8, 25], [20, -4], [2, 19]];
      c.forEach(([x, y]) => add(p, 'circle', { cx: x, cy: y + 4, r: 2.9, fill: TRUE })); f.forEach(([x, y]) => add(p, 'path', { d: `M${x} ${y + .6}l3.4 6h-6.8z`, fill: FALSE }));
      const l = add(p, 'path', { d: 'M0 -27V27', stroke: INK, 'stroke-width': 1.7, 'stroke-dasharray': '4 3', 'stroke-linecap': 'round' });
      return t => { const k = outCubic(seg(t, 9.8, 11.4)); l.setAttribute('transform', `translate(0 12) rotate(${lerp(-74, 23, k).toFixed(1)})`); };
    },
    G(p) {                                                       // probe outputs
      add(p, 'rect', { x: -76, y: -56, width: 152, height: 112, rx: 9, fill: '#fff', stroke: '#8a94a3', 'stroke-width': 1.3, 'stroke-dasharray': '6 4' });
      text(p, 0, -38, 'probe outputs', 'fl-s');
      add(p, 'rect', { x: -70, y: -28, width: 140, height: 28, rx: 14, fill: '#e4f3ec', stroke: '#3d9270', 'stroke-width': 1.3 }); rich(p, -56, -9, 'score <tspan class="fl-it">p</tspan>(<tspan class="fl-it">x</tspan>)', 'fl-s fl-dark', 'start');
      add(p, 'rect', { x: 10, y: -17.5, width: 44, height: 7, rx: 3.5, fill: '#fff', stroke: '#b9d9ca', 'stroke-width': .8 }); const m = add(p, 'rect', { x: 10, y: -17.5, height: 7, rx: 3.5, fill: FALSE });
      const pill = add(p, 'rect', { x: -70, y: 9, width: 140, height: 36, rx: 18, fill: '#ece7fa', stroke: PURPLE, 'stroke-width': 1.3 });
      const e = rich(p, 0, 33, `<tspan class="fl-it" fill="${DIR}">d</tspan>${sub('ℓ')}<tspan dy="-4"> = </tspan><tspan class="fl-it">P</tspan>${sub('ℓ')}${`<tspan class="fl-sub" dy="-10">⊤</tspan>`}<tspan dy="6">(</tspan><tspan class="fl-it">w</tspan>${sub('ℓ')}<tspan dy="-4"> </tspan><tspan class="fl-op">⊘</tspan> <tspan class="fl-it">s</tspan>${sub('ℓ')}<tspan dy="-4">)</tspan>`, 'fl-m'); fit(e, 112);
      return t => { m.setAttribute('width', (44 * .82 * outCubic(seg(t, 11.9, 12.7))).toFixed(1)); show(e, .25 + .75 * seg(t, 12.5, 13)); pill.setAttribute('stroke-width', (1.3 + 1.6 * Math.sin(Math.PI * seg(t, 12.5, 13.3))).toFixed(2)); };
    },
    H(p) {                                                       // gap between the two groups along d
      box(p, 182, 104, '#fff', INK); text(p, 0, -31, 'Contribution analysis', 'fl-h');
      add(p, 'path', { d: 'M-70 8H66', stroke: '#8a94a3', 'stroke-width': 1.3 }); add(p, 'path', { d: 'M66 3.5l8 4.5-8 4.5z', fill: '#8a94a3' }); text(p, 82, 12, 'd', 'fl-m fl-it', 'middle', DIR);
      const gap = add(p, 'path', { stroke: INK, 'stroke-width': 4, 'stroke-linecap': 'round' }), a = add(p, 'path', { d: 'M0 -7.5l6 10.4h-12z', fill: FALSE, stroke: '#fff', 'stroke-width': 1 }), b = add(p, 'circle', { r: 5.2, fill: TRUE, stroke: '#fff', 'stroke-width': 1 });
      const n = rich(p, 0, 38, '', 'fl-s'); n.innerHTML = `compare <tspan class="fl-it">g</tspan>${sub('m')}<tspan dy="-4"> = </tspan><tspan class="fl-it">d</tspan>${sub('⊤', 1)}<tspan class="fl-it" dy="6">W</tspan>${sub('m')}<tspan class="fl-it" dy="-4">c</tspan>${sub('m')}`; fit(n, 158);
      const f = rich(p, 0, 71, `<tspan class="fl-it">S</tspan>${sub('m')}<tspan dy="-4"> = |E</tspan>${sub('FA')}<tspan dy="-4">[</tspan><tspan class="fl-it">g</tspan>${sub('m')}<tspan dy="-4">] − E</tspan>${sub('TA')}<tspan dy="-4">[</tspan><tspan class="fl-it">g</tspan>${sub('m')}<tspan dy="-4">]| / SD</tspan>${sub('m')}`, 'fl-f'); fit(f, 188);
      const S = [[-6, 8], [-20, 2], [-12, 34], [6, 16], [-34, 40], [-8, 10], [-30, 46]];
      return t => { const u = clamp((t - T.local - 1.5) / 3) * (S.length - 1), i = Math.min(S.length - 2, Math.floor(u)), k = smooth((u - i) * 1.6), x0 = lerp(S[i][0], S[i + 1][0], k), x1 = lerp(S[i][1], S[i + 1][1], k); gap.setAttribute('d', `M${x0.toFixed(1)} 8H${x1.toFixed(1)}`); b.setAttribute('transform', `translate(${x0.toFixed(1)} 8)`); a.setAttribute('transform', `translate(${x1.toFixed(1)} 9.5)`); };
    },
    I(p) {                                                       // search space shrinks to the localized matrices
      const n = 12, keep = [[4, 7, 9, 11], [6, 8, 9, 11]], X = -58, STEPX = 13, CW = 10.3, CH = 9.6, yc = r => -21 + r * 25, c = [];   // same cells as Figure 2 of the paper
      ['O', 'down'].forEach((s, r) => { rich(p, X - 7, yc(r) + 5, `<tspan class="fl-it">W</tspan>${sub(s)}`, 'fl-m2', 'end'); for (let i = 0; i < n; i++) c.push({ r, i, k: keep[r].includes(i), h: .25 + .5 * Math.abs(Math.sin(i * 2.3 + r * 1.7)), n: add(p, 'rect', { x: X + i * STEPX, y: yc(r) - CH / 2, width: CW, height: CH, rx: 1.8 }) }); });
      rich(p, X + (n - 1) * STEPX / 2 + CW / 2, 36, `localized set <tspan class="fl-it" font-weight="400">ℳ</tspan>${sub('K')}`, 'fl-h');
      return t => c.forEach(o => { const sc = seg(t, T.local + 1.6 + o.i * .24, T.local + 1.9 + o.i * .24), pk = seg(t, T.local + 4.7 + o.i * .04, T.local + 5 + o.i * .04); o.n.setAttribute('fill', pk > .5 ? (o.k ? KEEP : '#e6e9ee') : sc > .5 ? '#8a94a3' : '#cfe0f8'); o.n.setAttribute('fill-opacity', pk > .5 ? 1 : sc > .5 ? (o.k ? .95 : o.h).toFixed(2) : 1); const x = X + o.i * STEPX + CW / 2, y = yc(o.r), k = 1 + (o.k ? .22 * Math.sin(Math.PI * pk) : 0); o.n.setAttribute('transform', `translate(${x} ${y}) scale(${k.toFixed(3)}) translate(${-x} ${-y})`); });
    },
    J(p) {                                                       // LLM programmer
      box(p, 136, 94, '#fff3cf', '#c0952c'); text(p, 0, -23, 'LLM programmer', 'fl-h');
      const w = ['inspects', 'reasons', 'edits weights'].map((s, i) => text(p, 0, -1 + i * 17, s, 'fl-s fl-dark'));
      return t => { const pass = Math.floor((t - LOOP) / PASS), u = t - LOOP - pass * PASS, on = t > LOOP && pass < PASSES && u < .75 ? Math.min(2, Math.floor(u / .22)) : -1; w.forEach((n, i) => { n.setAttribute('font-weight', i === on ? 700 : 400); show(n, on < 0 || i === on ? 1 : .5); }); };
    },
    K(p) {                                                       // evaluation with its acceptance checks
      box(p, 126, 106, '#e6f0fc', '#4d80bb'); text(p, 0, -34, 'Evaluate on dev set', 'fl-h fl-tight');
      const r = ['FAR lower', 'BA higher', 'answers kept'].map((s, i) => { const y = -15 + i * 16; text(p, -34, y + 4, s, 'fl-s fl-dark', 'start'); return { o: add(p, 'circle', { cx: -46, cy: y, r: 4.6, fill: '#fff', stroke: '#9aa4b2', 'stroke-width': 1.3 }), ok: add(p, 'path', { d: `M-48.6 ${y + .2}l2 2.2 3.6-4.4`, stroke: '#fff', 'stroke-width': 1.7, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }), no: add(p, 'path', { d: `M-48 ${y - 2}l4 4m0-4l-4 4`, stroke: '#fff', 'stroke-width': 1.6, 'stroke-linecap': 'round' }) }; });
      const d = Array.from({ length: PASSES }, (_, i) => { add(p, 'circle', { cx: -22 + i * 11, cy: 41, r: 3.4, fill: '#fff', stroke: '#8fa3bd', 'stroke-width': 1.1 }); return add(p, 'circle', { cx: -22 + i * 11, cy: 41, r: 3.4, fill: INK }); });
      return t => { const pass = clamp(Math.floor((t - LOOP) / PASS), 0, PASSES - 1), u = t - LOOP - pass * PASS; r.forEach((q, i) => { const k = t > LOOP ? seg(u, 1.12 + i * .08, 1.2 + i * .08) : 0, good = CHECKS[pass][i], live = k > .5 || (pass > 0 && u < .5), ok = k > .5 ? good : pass > 0 ? CHECKS[pass - 1][i] : 0; q.o.setAttribute('fill', live ? (ok ? KEEP : '#c4552f') : '#fff'); q.o.setAttribute('stroke', live ? 'none' : '#9aa4b2'); show(q.ok, live && ok ? 1 : 0); show(q.no, live && !ok ? 1 : 0); }); d.forEach((n, i) => n.setAttribute('r', (3.4 * outBack(seg(t, LOOP + i * PASS + 1.2, LOOP + i * PASS + 1.4))).toFixed(2))); };
    },
    N(p) { box(p, 150, 38, '#fff', INK); rich(p, 0, 5, 'video <tspan class="fl-it">V</tspan> + question <tspan class="fl-it">Q</tspan>', 'fl-s fl-dark'); },
    L(p) {
      const w = 204; box(p, w, 58, '#d3eac4', '#35703a'); text(p, 0, -7, 'Weight-edited Video-MLLM', 'fl-h'); rich(p, 0, 15, '<tspan class="fl-it">W</tspan>′ = <tspan class="fl-it">W</tspan> + Δ<tspan class="fl-it">W</tspan><tspan class="fl-sub" dy="-5">⋆</tspan>', 'fl-m2');
    },
    M(p) { box(p, 70, 38, '#fff', INK); rich(p, 0, 5, 'answer <tspan class="fl-it">â</tspan>', 'fl-s fl-dark'); }
  };

  // Connector: when it is drawn, and when dots travel on it.
  const passes = (a, b) => Array.from({ length: PASSES }, (_, i) => [LOOP + i * PASS + a, LOOP + i * PASS + b]);
  const EDGE = {
    AB: { on: [.4, .9], runs: [0, .28, .56, .84, 1.12, 1.4].map(d => [.6 + d, 1.25 + d]), color: '#2c5288' }, BC: { on: [3, 3.5], runs: [[3, 3.6]], color: INK },
    CE: { on: [7, 7.5], runs: [0, .2, .4, .6].map((d, i) => [7.1 + d, 7.7 + d, HUES[i]]), color: INK }, DE: { on: [6.9, 7.5], runs: [], dash: 1, color: PURPLE },
    EF: { on: [9.1, 9.6], runs: [0, .2, .4].map((d, i) => [9.1 + d, 9.6 + d, HUES[i]]), color: INK }, FG: { on: [11.3, 11.8], runs: [[11.3, 11.9]], color: INK },
    GH: { on: [T.local, T.local + .6], runs: [[T.local + .1, T.local + .9, 'd']], color: DIR }, HI: { on: [T.local + 1.2, T.local + 1.7], runs: [0, .5, 1, 1.5, 2, 2.5].map(d => [T.local + 1.4 + d, T.local + 1.95 + d]), color: INK },
    IJ: { on: [T.prog, T.prog + .5], runs: [0, .18, .36].map(d => [T.prog + d, T.prog + .7 + d, KEEP]), color: KEEP },
    JB: { on: [LOOP + .3, LOOP + 1], runs: passes(.45, 1).map(r => [...r, 'w']), color: '#a87c17' }, JK: { on: [T.prog + .8, T.prog + 1.2], runs: passes(.72, 1.08).map(r => [...r, '#a87c17']), color: INK },
    KJ: { on: [LOOP + 1.2, LOOP + 1.6], runs: passes(1.36, 1.72).map(r => [...r, '#4d80bb']), color: INK },
    KL: { on: [T.ans, T.ans + 1.1], runs: [[T.ans + .1, T.ans + 1.4, 'w']], color: KEEP }, NL: { on: [T.ans + 1.5, T.ans + 2], runs: [0, .25, .5].map(d => [T.ans + 1.5 + d, T.ans + 2.1 + d, '#2c5288']), color: INK }, LM: { on: [T.ans + 2.6, T.ans + 3.1], runs: [[T.ans + 2.6, T.ans + 3.2, KEEP]], color: INK }
  };
  const TAGS = { JB: `write candidate edit Δ<tspan class="fl-it">W</tspan>${STEP}<tspan dy="5"> into the model</tspan>`, JBs: `write edit Δ<tspan class="fl-it">W</tspan>${STEP}<tspan dy="5"> into the model</tspan>`, DE: 'five best layers <tspan class="fl-it">ℒ</tspan>*', GH: '<tspan class="fl-it">d</tspan> of layer <tspan class="fl-it">ℓ</tspan><tspan class="fl-sub" dy="4">ref</tspan>', JK: 'test', KJ: 'metrics', KL: 'accepted edit Δ<tspan class="fl-it">W</tspan><tspan class="fl-sub" dy="-5">⋆</tspan>' };

  function rounded(q, r = 9) {
    let d = `M${q[0]}`;
    for (let i = 1; i < q.length - 1; i++) { const [a, b, c] = [q[i - 1], q[i], q[i + 1]], la = Math.hypot(b[0] - a[0], b[1] - a[1]), lc = Math.hypot(c[0] - b[0], c[1] - b[1]), k = Math.min(r, la / 2, lc / 2); d += `L${b[0] + (a[0] - b[0]) / la * k},${b[1] + (a[1] - b[1]) / la * k}Q${b} ${b[0] + (c[0] - b[0]) / lc * k},${b[1] + (c[1] - b[1]) / lc * k}`; }
    return d + `L${q[q.length - 1]}`;
  }
  function build(w) {
    const S = w >= 900 ? LAYOUTS.wide : w >= 560 ? LAYOUTS.mid : LAYOUTS.slim;
    host.textContent = '';
    const svg = add(host, 'svg', { viewBox: `0 0 ${S.W} ${S.H}`, class: 'fl', 'aria-hidden': 'true' });
    svg.style.maxWidth = S.W * 1.08 + 'px'; svg.style.margin = '0 auto';
    const under = add(svg, 'g', {}), nodes = add(svg, 'g', {}), over = add(svg, 'g', {}), edges = {};
    for (const [k, q] of Object.entries(S.edges)) {
      const E = EDGE[k], G = add(under, 'g', {}), d = rounded(q), n = q.length, [a, b] = [q[n - 2], q[n - 1]], an = Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI;
      add(G, 'path', { d, stroke: LINE, 'stroke-width': 1.6, fill: 'none' }); const h0 = { d: 'M1 0l-8-4.6v9.2z', transform: `translate(${b}) rotate(${an})` };
      add(G, 'path', { ...h0, fill: LINE });
      const line = add(G, 'path', { d, stroke: E.color, 'stroke-width': 2, fill: 'none', 'stroke-linecap': 'round' }), head = add(G, 'path', { ...h0, fill: E.color }), len = line.getTotalLength();
      const D = add(over, 'g', {}), dots = E.runs.map(r => { const m = add(D, 'g', {}); if (r[2] === 'd' || r[2] === 'w') { add(m, 'circle', { r: 11, fill: r[2] === 'd' ? DIR : E.color, stroke: '#fff', 'stroke-width': 1.6 }); rich(m, 0, 4.4, r[2] === 'd' ? 'd' : 'Δ<tspan class="fl-it">W</tspan>', r[2] === 'd' ? 'fl-chip fl-it' : 'fl-chip fl-chip2'); } else add(m, 'circle', { r: 4.6, fill: r[2] || E.color, stroke: '#fff', 'stroke-width': 1.2 }); return m; });
      let tag = null; const tg = S.tags[k]; if (tg) tag = rich(over, tg[0], tg[1], k === 'JB' && S.short ? TAGS.JBs : TAGS[k], 'fl-s fl-halo fl-dark', tg[2]);
      edges[k] = { E, G, D, line, head, len, dots, tag, late: 'KL NL LM'.includes(k) };
    }
    const stages = {}, pt = S.tags.probe, probe = add(over, 'g', {});
    text(probe, pt[0], pt[1], 'scaler and', 'fl-s', pt[2]); text(probe, pt[0], pt[1] + 15, 'logistic regression', 'fl-s', pt[2]);
    for (const [k, [x, y]] of Object.entries(S.pos)) {
      const G = add(nodes, 'g', { transform: `translate(${x} ${y})`, class: 'fl-stage' });
      const step = STAGE[k](G, S.dir); G.addEventListener('click', () => tl.go(at[k])); stages[k] = { G, step, late: 'LMN'.includes(k) };
    }
    let note = null; if (S.tags.note) { const [x, y, a] = S.tags.note; note = add(over, 'g', {}); text(note, x, y, 'no PCA, probe or programmer', 'fl-s', a); text(note, x, y + 17, 'at test time', 'fl-s', a); }
    g = { S, edges, stages, note, probe };
  }

  function draw(t) {
    if (!g) return;
    // the search part steps back at inference, and the complete framework returns at the end
    const done = smooth(seg(t, T.ans + 4, T.ans + 4.9)), rest = smooth(seg(t, T.ans + .9, T.ans + 1.7)) * (1 - done);
    for (const [k, s] of Object.entries(g.stages)) {
      const lit = smooth(seg(t, at[k] - .15, at[k] + .4));
      show(s.G, lerp(.3, 1, lit) * (s.late ? 1 : lerp(1, .34, rest))); if (s.step) s.step(t);
    }
    for (const e of Object.values(g.edges)) {
      const [a, b] = e.E.on, u = smooth(seg(t, a, b)), back = e.late ? 1 : lerp(1, .34, rest);
      show(e.G, back);
      if (e.E.dash) { const m = e.len * u; e.line.setAttribute('stroke-dasharray', m > 1 ? Array.from({ length: Math.ceil(m / 9) }, (_, i) => Math.min(5, m - i * 9) > 0 ? `${Math.min(5, m - i * 9).toFixed(1)} 4` : '').join(' ') + ` 0 ${e.len}` : `0 ${e.len}`); }
      else e.line.setAttribute('stroke-dasharray', `${(e.len * u).toFixed(1)} ${e.len + 20}`);
      show(e.line, u > 0 ? 1 : 0); show(e.head, seg(u, .92, 1));
      if (e.tag) show(e.tag, lerp(.3, 1, u) * back);
      e.dots.forEach((n, i) => { const [p, q] = e.E.runs[i]; if (t <= p || t >= q) { show(n, 0); return; } const f = seg(t, p, q), s = e.line.getPointAtLength(e.len * (f * f * (3 - 2 * f))); n.setAttribute('transform', `translate(${s.x.toFixed(1)} ${s.y.toFixed(1)})`); show(n, Math.min(1, f * 9, (1 - f) * 9)); });
    }
    show(g.probe, lerp(.3, 1, smooth(seg(t, at.F - .15, at.F + .4))) * lerp(1, .34, rest));
    if (g.note) show(g.note, lerp(.24, 1, Math.max(rest, done)));
  }

  var tl;
  let width = 0;
  onWidth(host, w => { width = w; build(w); if (tl) tl.redraw(); });
  tl = player({ root: host, bar: document.getElementById('flowBar'), caption: document.getElementById('flowCaption'), chapters, end: T.end, hold: 6, loop: true, draw });
  // the formulas are measured again once the fonts have arrived
  if (document.fonts) document.fonts.ready.then(() => { if (width) { build(width); tl.redraw(); } });
})();

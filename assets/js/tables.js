// LoWSP project page: animated result tables and the PCA-dimension chart.
// The tables are plain HTML, so every number is readable without JavaScript, and the
// real values stay in the page whenever a table is not playing (search engines read them).
// With JavaScript, rows slide in, numbers count up, the Avg. bars grow and the
// best / second-best marks appear once the counting has finished.
(() => {
  'use strict';
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (reduced) return;

  const COUNT_MS = 1100;
  const ease = p => 1 - Math.pow(1 - p, 3);

  function countUp(fig) {
    const nums = [...fig.querySelectorAll('.v[data-v]')];
    const t0 = performance.now();
    const rowDelay = el => {
      const tr = el.closest('tr');
      return tr ? (parseFloat(getComputedStyle(tr).getPropertyValue('--i')) || 0) * 70 : 0;
    };
    const delays = nums.map(rowDelay);
    const last = Math.max(0, ...delays) + COUNT_MS;
    const tick = now => {
      nums.forEach((el, i) => {
        const target = parseFloat(el.dataset.v);
        if (Number.isNaN(target)) return;
        const p = Math.min(1, Math.max(0, (now - t0 - delays[i]) / COUNT_MS));
        el.textContent = (target * ease(p)).toFixed((el.dataset.v.split('.')[1] || '').length);
      });
      if (now - t0 < last) fig._raf = requestAnimationFrame(tick);
      else { nums.forEach(el => { el.textContent = el.dataset.v; }); fig.classList.add('lit'); }
    };
    fig._raf = requestAnimationFrame(tick);
  }

  function play(fig) {
    cancelAnimationFrame(fig._raf);
    fig.classList.remove('play', 'lit');
    fig.querySelectorAll('.v[data-v]').forEach(el => { el.textContent = '0.00'; });
    void fig.offsetWidth;                       // restart the CSS transitions
    fig.classList.add('play');
    if (fig.classList.contains('anim-table')) countUp(fig);
  }

  const figs = [...document.querySelectorAll('.anim-table, .anim-chart')];
  figs.forEach(fig => {
    fig.classList.add('is-ready');
    const btn = fig.querySelector('.table-replay');
    if (btn) btn.addEventListener('click', () => play(fig));
  });

  // Play whenever a figure scrolls into view, and rewind it once it has left the screen.
  const rewind = fig => {
    cancelAnimationFrame(fig._raf);
    fig.classList.remove('play', 'lit');
    if (fig.classList.contains('anim-table')) fig.querySelectorAll('.v[data-v]').forEach(el => { el.textContent = el.dataset.v; });
  };
  const io = new IntersectionObserver(entries => entries.forEach(e => {
    const fig = e.target;
    if (e.intersectionRatio === 0) { if (fig._played) { fig._played = false; rewind(fig); } }
    else if (e.intersectionRatio >= 0.24 && !fig._played) { fig._played = true; play(fig); }
  }), { threshold: [0, 0.25] });
  figs.forEach(fig => io.observe(fig));

  // Replay the chart together with its table when the table replay is pressed.
  const t2 = document.getElementById('table2'), chart = document.getElementById('kchart');
  if (t2 && chart) t2.querySelector('.table-replay')?.addEventListener('click', () => play(chart));
})();

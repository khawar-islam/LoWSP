// LoWSP project page: reveal-on-scroll, late loading of figures and BibTeX copy.
(function () {
  "use strict";
  const $ = (s, c = document) => c.querySelector(s);
  const $$ = (s, c = document) => [...c.querySelectorAll(s)];

  /* ---------- Opened from the disk without a server: folder links need the file name ---------- */
  if (location.protocol === "file:") $$("a[href]").forEach(a => {
    const h = a.getAttribute("href");
    if (!/^[a-z]+:/i.test(h) && /\/(#.*)?$/.test(h)) a.setAttribute("href", h.replace(/\/(#.*)?$/, "/index.html$1"));
  });

  /* ---------- Reveal on scroll ---------- */
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { e.target.classList.add("visible"); io.unobserve(e.target); }
  }), { threshold: .12 });
  $$(".reveal").forEach(el => io.observe(el));

  /* ---------- Figures below the first screen load when they come near ---------- */
  const load = srcs => srcs.split(" ").reduce((p, src) => p.then(() => new Promise(done => {
    const s = document.createElement("script"); s.src = src; s.onload = s.onerror = done; document.body.append(s);
  })), Promise.resolve());
  const near = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { near.unobserve(e.target); load(e.target.dataset.scripts); }
  }), { rootMargin: "900px 0px" });
  $$("[data-scripts]").forEach(el => near.observe(el));

  /* ---------- BibTeX copy ---------- */
  const copy = $("#copyBib"), code = $("#bibtexCode");
  if (copy && code) copy.addEventListener("click", async e => {
    const text = code.textContent.trim();
    try { await navigator.clipboard.writeText(text); }
    catch (_) {
      const r = document.createRange(); r.selectNode(code);
      getSelection().removeAllRanges(); getSelection().addRange(r); document.execCommand("copy");
    }
    e.target.textContent = "Copied ✓"; e.target.classList.add("copied");
    setTimeout(() => { e.target.textContent = "Copy"; e.target.classList.remove("copied"); }, 1800);
  });
})();

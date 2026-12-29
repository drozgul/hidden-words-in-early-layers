{
  const $ = q => document.querySelector(q), all = q => [...document.querySelectorAll(q)];
  const LIVE = {"table-s1": "Table S1: all 677 facts", "before-and-after-the-cue": "Before and after the cue", "words-from-0-to-100": "Words from 0 to 100", "the-sky-of-one-prompt": "The sky of one prompt", "change-the-hidden-word": "Change the hidden word"};
  const frame = $("#live iframe");
  function view(name, link) {
    for (const v of ["paper", "supplement", "live", "code"]) $("#" + v).hidden = v !== name;
    for (const a of all("#bar a")) a.getAttribute("href") === link ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  }
  function route() {
    const id = decodeURIComponent(location.hash.slice(1));
    if (id === "code" || id.startsWith("code-")) { view("code", "#code"); $("#find").value = ""; scrollTo(0, 0); window.showCode(id); return; }
    if (LIVE[id]) {
      view("live", "#" + id); frame.title = LIVE[id];
      if (frame.dataset.id !== id) { frame.dataset.id = id; frame.src = id + ".html"; }
      scrollTo(0, 0); return;
    }
    const el = id && document.getElementById(id), sup = el && el.closest("#supplement");
    view(sup ? "supplement" : "paper", sup ? "#supplement" : "#paper");
    if (el && id !== "paper" && id !== "supplement") el.scrollIntoView(); else scrollTo(0, 0);
  }
  addEventListener("hashchange", route); route();
  if (innerWidth >= 1080) for (const d of all(".toc")) d.open = true;

  // contents: mark the section that is being read (the last heading above the first quarter of the window)
  let due = 0;
  function mark() {
    due = 0;
    const page = ["#paper", "#supplement"].map($).find(p => !p.hidden); if (!page) return;
    const nav = page.querySelector(".toc"), now = [...page.querySelectorAll("article h2[id], article h3[id]")].filter(h => h.getBoundingClientRect().top < innerHeight / 4).pop();
    const link = (now && [...nav.querySelectorAll("a")].find(a => a.hash === "#" + now.id)) || null, old = nav.querySelector("[aria-current]");
    if (link === old) return;
    if (old) old.removeAttribute("aria-current");
    if (link) { link.setAttribute("aria-current", "true"); if (nav.scrollHeight > nav.clientHeight) nav.scrollTop = link.offsetTop - nav.clientHeight / 3; }
  }
  const later = () => { due = due || requestAnimationFrame(mark); };
  addEventListener("scroll", later, {passive: true}); addEventListener("resize", later); addEventListener("hashchange", later); later();

  // the example at the top: real readouts of the 13B model, layer by layer, for one cue and two questions
  const EXAMPLES = JSON.parse($("#example").textContent), range = $("#layer"), play = $("#play"), sentence = $(".sentence");
  let D = EXAMPLES[0], spans = all(".sentence span");
  const kind = w => w.toLowerCase() === "portugal" ? "h" : w.toLowerCase() === D.a.toLowerCase() ? "a" : /[\p{L}\p{N}]/u.test(w) ? "" : "s";
  function list(el, words) { el.replaceChildren(...words.map(w => { const li = document.createElement("li"); li.textContent = w; li.className = kind(w); return li; })); }
  function draw() {
    const l = +range.value;
    spans.forEach((s, i) => { s.classList.toggle("h", D.hidden[i][l] === "1"); s.classList.toggle("a", D.answer[i][l] === "1"); });
    $(".now").textContent = `Layer ${l} (${l < 25 ? "sensory" : l < 33 ? "workspace" : "motor"} layers)`;
    list($("#at-cue"), D.cue[l]); list($("#at-last"), D.last[l]);
  }
  function choose(q) {
    D = EXAMPLES[q];
    sentence.replaceChildren(...D.words.flatMap(([t, gap, cue]) => { const s = document.createElement("span"); s.textContent = t; if (cue) s.className = "cue"; return gap ? [" ", s] : [s]; }));
    spans = all(".sentence span"); $("#note").innerHTML = D.note;
    for (const b of all(".ask button")) b.setAttribute("aria-pressed", b.dataset.q === String(q));
    draw();
  }
  for (const b of all(".ask button")) b.addEventListener("click", () => choose(+b.dataset.q));
  let timer = 0;
  function stop() { clearInterval(timer); timer = 0; play.textContent = "Play"; }
  play.addEventListener("click", () => { if (timer) return stop(); if (+range.value >= +range.max) range.value = 0; play.textContent = "Stop"; timer = setInterval(() => { if (+range.value >= +range.max) return stop(); range.value = +range.value + 1; draw(); }, 520); });
  range.addEventListener("input", () => { stop(); draw(); });
  draw();
}

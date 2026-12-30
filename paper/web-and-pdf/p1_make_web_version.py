"""
Paper 1 (28 Dec 2026): the web version of the paper (decision of the author).
One page with the paper, the supplement and the five interactive pages. The texts, tables and figures come directly from the two Word files; nothing is written twice. Every "Table 7", "Figure S6", "section 24", “Groups of layers” and every citation becomes a link. Notes about later links are replaced by the links; the other open places in square brackets stay visible.
At the top: the example of Figure 1 with the real lists of the J-lens (13B model), layer by layer.
Run it with:  <python> -I scripts/p1_make_web_version.py "<manuscript.docx>" "<supplement.docx>" "<new folder>"
"""
import collections, html, importlib.util, json, os, re, subprocess, sys
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = importlib.util.spec_from_file_location("we", os.path.join(P1, "scripts", "p1_word_edit.py")); we = importlib.util.module_from_spec(sp); sp.loader.exec_module(we)
MAN, SUP, OUT = sys.argv[1:4]; CODE = "https://github.com/drozgul/hidden-words-in-early-layers"; WEB = "https://claude.ai/artifact/TMRwjKih44voZniWMCcsQn"; DATE = "30 December 2026"; SOON = ""; PAPER_TITLE = "Identifying Hidden Words in the Early Layers of LLMs: A Planetary Analogy"; PREPRINT = "https://www.alphaxiv.org/abs/2612.hidden-words-in-early-layers"; DOI = "10.83249/mqmj-hf74"          # a note while the repository is private; it is public since 30 December 2026
if os.path.exists(OUT): raise SystemExit("This folder exists already: " + OUT)
os.makedirs(os.path.join(OUT, "img")); esc = html.escape; un = html.unescape
RUN = re.compile(r"<w:r(?: [^>]*)?>(.*?)</w:r>", re.S); PIECE = re.compile(r"<w:t(?: [^>]*)?>([^<]*)</w:t>|<w:(tab|br)\b[^>]*/>")
style = lambda x: (re.search(r'<w:pStyle w:val="([^"]*)"', x) or [None, ""])[1]; slug = lambda s: re.sub(r"[^a-z0-9]+", "-", s.lower().replace("’", "")).strip("-")
def runs(x):
    """[text, bold, italic] of a paragraph; neighbors with the same format are joined (Word cuts words into pieces)"""
    out = []
    for m in RUN.finditer(x):
        f = (re.search(r"<w:rPr>(.*?)</w:rPr>", m.group(1), re.S) or [None, ""])[1]; t = "".join(un(a) if not b else " " for a, b in PIECE.findall(m.group(1))); k = (bool(re.search(r'<w:b(?: w:val="(?:1|true)")?/>', f)), bool(re.search(r'<w:i(?: w:val="(?:1|true)")?/>', f)))
        if t and out and out[-1][1] == k: out[-1][0] += t
        elif t: out.append([t, k])
    return out
DOC = {"m": we.Doc(MAN), "s": we.Doc(SUP)}; plain = lambda b: un(we.text(b[1]))
# In Table 1 of the Word file, "(HTML)" stands for an interactive page. Here, the page gets its name and becomes a link.
NAMES = {"Tables 7, S1 and S5, Figure 2 (HTML)": "Tables 7 and S5, Figure 2, interactive Table S1", "Figure 3, Table S30 (HTML)": "Figure 3, Table S30, “Before and after the cue”",
         "Figure 5, Table S20 (HTML)": "Figure 5, Table S20, “Words from 0 to 100”", "Tables 10 and 11, Figure 6 (HTML)": "Tables 10 and 11, Figure 6, “Change the hidden word”",
         " HTML: also as an interactive page in the web version (https://claude.ai/artifact/TMRwjKih44voZniWMCcsQn).": " Names in quotation marks: interactive pages."}
for old, new in NAMES.items():
    n = sum(b[1].count(esc(old, quote=False)) for b in DOC["m"].B)
    if n != 1: print("not found in Table 1:", old, n)
    for b in DOC["m"].B: b[1] = b[1].replace(esc(old, quote=False), esc(new, quote=False))
# ---------- where things are: headings, references
HEAD, IDS = {"m": {}, "s": {}}, collections.Counter()
for d in "ms":
    part = ""
    for i, b in enumerate(DOC[d].B):
        if b[0] == "p" and style(b[1]) in ("Heading1", "Heading2"):
            t = plain(b); t = re.sub(r"^\d+(?:\.\d+)?[\s\u2002]+", "", t) if d == "m" else t; h1 = style(b[1]) == "Heading1"; part = t if h1 else part; n = re.match(r"(\d+)\. ", t); a = f"section-{n.group(1)}" if n and d == "s" else slug(t) if d == "m" else "s-" + slug(t); IDS[a] += 1; a = a if IDS[a] == 1 else f"{a}-{slug(part)}"; HEAD[d][i] = (a, t, h1, part)
# ---------- numbers of the sections (1, 1.1, ...): the supplement has them in its headings, the paper gets them here
NO, PLAIN, one, two = {"m": {}, "s": {}}, ("Abstract", "Data and code availability", "Use of artificial intelligence", "References"), 0, 0
for i, (_, t, h1, part) in HEAD["m"].items():
    if h1: one, two = one + (t not in PLAIN), 0; NO["m"][i] = "" if t in PLAIN else str(one)
    else: assert part not in PLAIN, t; two += 1; NO["m"][i] = f"{one}.{two}"
for i, (_, t, _, _) in HEAD["s"].items(): NO["s"][i] = (re.match(r"(\d+)\. ", t) or [None, ""])[1]
number = lambda n: f'<span class="no">{n}</span>'
REF = []
for b in DOC["m"].B + DOC["s"].B:                       # the paper first, then the references that stand only in the supplement
    if b[0] == "p" and style(b[1]) == "Reference":
        t = plain(b); y = re.search(r"\((\d{4})", t).group(1); who = t[:t.index(f"({y}")].strip(); names = re.findall(r"([^,&]+?), ((?:[A-Z][a-z]?\.[ -]?)+)", who.replace("... ", "")); s = [n.strip(" ,&") for n, _ in names]; first = names[0][1].strip() if names else ""
        lab = [who.rstrip(".")] if not s else [s[0]] if len(s) == 1 else [f"{s[0]} and {s[1]}"] if len(s) == 2 else [f"{s[0]} et al."]; lab = [f"{first} {lab[0]}"] if s and s[0] == "Yang" else lab; _ = None if any(r[2] == f"ref-{slug(lab[0])}-{y}" for r in REF) else REF.append((lab[0], y, f"ref-{slug(lab[0])}-{y}", t))
long = [t[:90] for d in "ms" for _, t, _, _ in HEAD[d].values() if len(t) > 90 or t.rstrip().endswith(".")]          # a paragraph with the format of a heading?
assert not long, long
assert len({r[2] for r in REF}) == len(REF); TITLE = {r[2]: r[3] for r in REF}
LIVE = {"interactive Table S1": "table-s1", "“Before and after the cue”": "before-and-after-the-cue", "“Words from 0 to 100”": "words-from-0-to-100", "“The sky of one prompt”": "the-sky-of-one-prompt", "“Change the hidden word”": "change-the-hidden-word"}
NOTE = {"of Table S1 (Claude artifact)": "Interactive version: ⟦table-s1|Table S1⟧.", "to the HTML pages (Claude artifacts)": "", "“The sky of one prompt” (Claude artifact)": "Interactive version: ⟦the-sky-of-one-prompt|The sky of one prompt⟧. It shows this prompt and five others in all layers of both models.", "HTML version (Claude artifact)": "Interactive version: ⟦before-and-after-the-cue|Before and after the cue⟧.", "“Words from 0 to 100” (Claude artifact)": "Interactive version: ⟦words-from-0-to-100|Words from 0 to 100⟧."}; used = collections.Counter()
def notes(t):
    def one(m):
        for k, v in NOTE.items():
            if k in m.group(0): used[k] += 1; return v
        return m.group(0)
    return re.sub(r"\[Note: The links? to the [^\]]*\]", one, t).replace("  ", " ")
CITE = re.compile("|".join(sorted((rf"(?<![A-Za-z]){re.escape(l)}(?:, {y}| \({y}\))" for l, y, _, _ in REF), key=len, reverse=True))); BYCITE = {}
for l, y, a, _ in REF: BYCITE[f"{l}, {y}"] = BYCITE[f"{l} ({y})"] = a
ITEM = re.compile(r"\b(Tables?|Figures?) ((?:S?\d+[AB]?)(?:(?:, | and | to )S?\d+[AB]?(?![\d.%]))*)"); SEC = re.compile(r"\b[Ss]ections? (\d+)(?!\.?\d)(?: and (\d+)(?!\.?\d))?"); URL = re.compile(r"https?://[^\s<>\]]+?(?=[.,;)]*(?:\s|$|\]))"); QUOTE = re.compile(r"“([^”]+)”"); MARK = re.compile(r"⟦([^|]+)\|([^⟧]+)⟧"); OPEN = re.compile(r"\[(?:Note:|The author |Broadcasting |Your ideas|Add the |Please )[^\]]*\]"); links = collections.Counter(); dead = []
def anchor(a, t, tip=""): links[a.split("-")[0]] += 1; return f'<a href="#{a}"' + (f' title="{esc(tip)}"' if tip else "") + f">{esc(t)}</a>"
def linked(t, d, part=""):
    """plain text to HTML with links. d: m = paper, s = supplement"""
    S = []
    for m in OPEN.finditer(t): S.append((m.start(), m.end(), "<mark>" + esc(m.group(0)[1:-1]) + "</mark>"))
    for m in MARK.finditer(t): S.append((m.start(), m.end(), anchor(m.group(1), m.group(2))))
    for m in URL.finditer(t):          # the address of this web version itself: a link inside the page
        u = m.group(0); own = u.startswith(WEB); at = u.partition("#")[2] or "paper"; S.append((m.start(), m.end(), anchor(at, {**{v: k.strip("“”") for k, v in LIVE.items()}, "paper": "this page"}.get(at, at)) if own else f'<a href="{esc(u)}">{esc(u)}</a>'))
    for k, a in LIVE.items():
        for m in re.finditer(re.escape(k), t): S.append((m.start(), m.end(), anchor(a, k)))
    for m in CITE.finditer(t): a = BYCITE[m.group(0)]; S.append((m.start(), m.end(), anchor(a, m.group(0), TITLE[a])))
    for m in ITEM.finditer(t):
        kind = m.group(1).rstrip("s").lower(); u = m.start(2)
        for q in re.finditer(r"S?\d+[AB]?", m.group(2)): a = f"{kind}-{q.group(0).lower()}"; a = a[:-1] if kind == "figure" and a[-1] in "ab" else a; S.append((m.start() if q.start() == 0 else u + q.start(), u + q.end(), anchor(a, t[m.start() if q.start() == 0 else u + q.start():u + q.end()])))
    for m in SEC.finditer(t):
        if d == "s" or "Supplement" in t[max(0, m.start() - 60):m.start()] or True: S.append((m.start(), m.end(1), anchor(f"section-{m.group(1)}", t[m.start():m.end(1)]))); m.group(2) and S.append((m.start(2), m.end(2), anchor(f"section-{m.group(2)}", m.group(2))))
    for m in QUOTE.finditer(t):
        c = [h for h in HEAD["m"].values() if h[1] == m.group(1)]
        if c and not any(m.start() < e and m.end() > s for s, e, _ in S): h = next((h for h in c if h[3] != part), c[-1]) if len(c) > 1 else c[0]; S.append((m.start() + 1, m.end() - 1, anchor(h[0], m.group(1))))
    out, at = "", 0
    for s, e, x in sorted(S, key=lambda v: (v[0], -v[1])):
        if s < at: continue
        out += esc(t[at:s]) + x; at = e
    return out + esc(t[at:])
def inline(x, d, part=""):
    r = runs(x); one = notes("".join(t for t, _ in r))
    if len({k for _, k in r}) <= 1: k = r[0][1] if r else (False, False); h = linked(one, d, part); return f"<strong>{h}</strong>" if k[0] else f"<em>{h}</em>" if k[1] else h
    return "".join(f"<strong>{h}</strong>" if k[0] else f"<em>{h}</em>" if k[1] else h for h, k in ((linked(notes(t), d, part), k) for t, k in r))
ROW, CELL, PARA = (re.compile(rf"<w:{n}(?: [^>]*)?>.*?</w:{n}>", re.S) for n in ("tr", "tc", "p"))
def table(x, d):
    rows = []
    for k, r in enumerate(ROW.findall(x)):
        C = CELL.findall(r); txt = [un(we.text(c)) for c in C]; group = len(C) > 1 and txt[0] and not any(txt[1:]) and k; line = "<w:tcBorders><w:top" in r and k and not group; out = ""
        if group: rows.append(f'<tr class="g"><td colspan="{len(C)}">{inline(PARA.findall(C[0])[0], d)}</td></tr>'); continue
        for c in C: tag = "th" if k == 0 else "td"; short = k and len(un(we.text(c))) <= 26 and re.match(r"[\d−+]", un(we.text(c))); mid = f' class="{"c" if chr(119) + ":jc w:val=" + chr(34) + "center" in c else ""}{" n" if short else ""}"'.replace('=" n"', '="n"'); mid = "" if mid == ' class=""' else mid; body = "<br>".join(re.sub(r"^<strong>(.*)</strong>$", r"\1", inline(p, d)) if k == 0 else inline(p, d) for p in PARA.findall(c)); out += f"<{tag}{mid}>{body}</{tag}>"
        rows.append(f'<tr{" class=" + chr(34) + "t" + chr(34) if line else ""}>{out}</tr>')
    return f'<div class="scroll"><table style="--w:{max(520, 118 * len(CELL.findall(ROW.findall(x)[0])))}px"><thead>' + rows[0] + "</thead><tbody>" + "\n".join(rows[1:]) + "</tbody></table></div>"
def legend(x, d):
    t = notes("".join(a for a, _ in runs(x))); m = re.match(r"((?:Table|Figure) S?\d+[AB]?)\. ", t); return slug(m.group(1)), f"<b>{esc(m.group(1))}.</b> " + linked(t[m.end():], d)
def article(d):
    D = DOC[d]; files = dict(D.files); rel = files["word/_rels/document.xml.rels"].decode("utf8"); out, toc, part, i, refs = [], [], "", 0, []
    while i < len(D.B):
        t, x = D.B[i]; s = style(x) if t == "p" else ""; txt = plain(D.B[i]) if t in ("p", "tbl") else ""
        if t != "tbl" and not txt and "<w:drawing" not in x: i += 1; continue
        if s in ("Title", "Centered", "DraftNote", "Note"): i += 1; continue
        if i in HEAD[d]:
            a, h, h1, part = HEAD[d][i]; no = NO[d][i]; h = h[len(no) + 2:] if d == "s" and no else h; n = "h2" if h1 else "h3"; out.append(f'<{n} id="{a}">{number(no) + " " if no else ""}{esc(h)}</{n}>'); toc.append((a, h, h1, no))
        elif s == "Figure" and "<w:drawing" in x:
            a, cap = legend(D.B[i + 1][1], d); f = re.search(rf'<Relationship [^>]*Id="{re.search(chr(114) + ":embed=" + chr(34) + "([^" + chr(34) + "]+)", x).group(1)}"[^>]*>', rel).group(0); png = files["word/" + re.search(r'Target="([^"]+)"', f).group(1)]; alt = un((re.search(r'descr="([^"]*)"', x) or [None, ""])[1]); open(os.path.join(OUT, "img", a + ".png"), "wb").write(png); w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big"); out.append(f'<figure class="fig" id="{a}"><div class="scroll"><img src="img/{a}.png" width="{w}" height="{h}" alt="{esc(alt)}"></div><figcaption>{cap}</figcaption></figure>'); i += 1
        elif s == "Legend" and D.B[i + 1][0] == "tbl": a, cap = legend(x, d); out.append(f'<figure class="tab" id="{a}"><figcaption>{cap}</figcaption>{table(D.B[i + 1][1], d)}</figure>'); i += 1
        elif s == "Reference":
            if d == "m": r = next(q for q in REF if q[3] == txt); refs.append(f'<li id="{r[2]}">{linked(txt, d) if False else re.sub(URL, lambda m: f"<a href={chr(34)}{m.group(0)}{chr(34)}>{m.group(0)}</a>", esc(txt))}</li>')
            else:
                own = next((q[2] for q in REF if q[3] == txt and txt not in {plain(b) for b in DOC["m"].B if b[0] == "p"}), "")
                refs.append((f'<li id="{own}">' if own else "<li>") + re.sub(URL, lambda m: f"<a href={chr(34)}{m.group(0)}{chr(34)}>{m.group(0)}</a>", esc(txt)) + "</li>")
            if i + 1 == len(D.B) or style(D.B[i + 1][1]) != "Reference": out.append('<ul class="refs">' + "\n".join(refs) + "</ul>")
        else: assert t == "p" and s != "Legend", (i, t, s, txt[:80]); out.append(f"<p>{inline(x, d, part)}</p>")
        i += 1
    nav, open_ = "<ul>", False
    for a, h, h1, no in toc:
        link = f'<li><a href="#{a}">{number(no)} <span>{esc(h)}</span></a>'
        if h1: nav += ("</ul></li>" if open_ == "sub" else "</li>" if open_ else "") + link; open_ = True
        else: nav += ("<ul>" if open_ is True else "") + link + "</li>"; open_ = "sub"
    return "\n".join(out), nav + ("</ul></li>" if open_ == "sub" else "</li>") + "</ul>"
paper, toc_m = article("m"); supplement, toc_s = article("s")
# ---------- the example at the top (saved readouts of run 5.10, 13B model): one cue, two questions
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
z = np.load(os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"))
FACT = next(x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]
            if x["name"] == "twostep4-portugal")
word = lambda j: tk.decode([int(j)])


def show(w):
    """A word of a list as text; signs that cannot be seen get a name."""
    if w.strip() == "" and "\n" in w:
        return "↵"
    return re.sub(r"\s*\n+", "↵", w).strip().replace("\u200b", "").replace("\u200e", "").replace("\xad", "") or "(space)"


def example(question, answer, note):
    """The real lists of the J-lens for one prompt: which tokens show the hidden word or the answer, layer by layer."""
    k = next(k for k, (n, c) in enumerate(zip(z["name"].astype(str), z["cond"])) if n == FACT["name"] and c == question)
    a, b = int(z["offsets"][k]), int(z["offsets"][k + 1])
    tokens, top, cue = [word(j) for j in z["token_ids"][a:b]], z["top_token"][a:b, :, :10], FACT["cue_tokens"][question]
    start = next(i for i, t in enumerate(tokens) if t.strip() == "The")
    marks = lambda w: ["".join("1" if any(word(j).strip().lower() == w.lower() for j in row) else "0" for row in top[t])
                       for t in range(start, len(tokens))]
    return dict(words=[[t.strip(), int(t.startswith(" ") and i > start), int(i in cue)]
                       for i, t in enumerate(tokens) if i >= start],
                hidden=marks("Portugal"), answer=marks(answer), a=answer, note=note,
                cue=[[show(word(j)) for j in row] for row in top[cue[-1]]], last=[[show(word(j)) for j in row] for row in top[-1]])


EX = [example(0, "Lisbon", 'To continue this text with <span class="a">Lisbon</span>, the model needs a word that it never writes: '
              '<span class="h">Portugal</span>. Move the slider through the layers of the 13B model. A piece of the text lights up '
              'where the Jacobian lens shows Portugal (yellow) or Lisbon (green) among its first ten words. The cue, Vasco da Gama, is '
              'underlined. Portugal appears first at the cue, and 14 layers later at the last token.'),
      example(1, "pepper", 'The same cue, but another question. For the answer <span class="a">pepper</span>, the model does not need '
              '<span class="h">Portugal</span>. The lens still shows Portugal at the cue, from layer 6 on, but never at the last token. '
              'A word that can be read is therefore no sign that the question needs it.')]
L = len(EX[0]["cue"])
assert EX[0]["hidden"][-1].index("1") == 20 and EX[0]["hidden"][-2].count("1") >= 0
assert "1" not in EX[1]["hidden"][-1] and any(q[6] == "1" for q in EX[1]["hidden"])
sentence = "".join((" " if gap else "") + f'<span{" class=" + chr(34) + "cue" + chr(34) if c else ""}>{esc(t)}</span>'
                   for t, gap, c in EX[0]["words"])
REPO = os.environ.get("P1_REPO") or os.path.join(os.path.dirname(P1), "GitHub - Paper 1", "upload", "hidden-words-in-early-layers"); print(subprocess.run([sys.executable, "-I", os.path.join(P1, "scripts", "p1_make_web_code.py"), REPO, OUT], capture_output=True, text=True, check=True).stdout.split("\n")[0]); INFO = json.load(open(os.path.join(OUT, "code-info.json"), encoding="utf8"))
# ---------- the paper in short, with Figure 4 (proposal of the second review)
FIGURE4 = re.search(r'<figure[^>]*id="figure-4".*?(<img[^>]*>)', paper, re.S).group(1)
DIRECTION = json.load(open(os.path.join(P1, "figures", "p1-direction-answer.json"), encoding="utf8"))
fall = [f"{-DIRECTION[k][0]:.1f}" for k in ("hidden_word_minus_untouched", "other_word_minus_untouched")]
EXCHANGE = json.load(open(os.path.join(P1, "figures", "p1-run514-analysis.json"), encoding="utf8"))      # third experiment
share = lambda d, kind="exchange": [f"{EXCHANGE[m]['part 3'][f'sensory layers | dose {d}'][kind]['partner'][0]:.1f}% ({m})" for m in ("7B", "13B") if m in EXCHANGE]
SHORT = f'''<section class="short" aria-labelledby="short"><h2 id="short">In short</h2>
<ol>
<li><b>The open question.</b> <a href="#ref-gurnee-et-al-2026">Gurnee et al. (2026)</a> found almost no meaningful words in the early layers of a model. Either there are none, or the lens fails there.</li>
<li><b>It matters where the lens is read.</b> In the first third of the layers, the last token showed the hidden word in 0 of 220 (7B) and 1 of 433 prompts (13B). The cue showed it in 140 and 249.</li>
<li><b>A word that can be read is not always needed.</b> At the cue, it hardly mattered whether the question needed the hidden word. At the last token, it mattered a lot.</li>
<li><b>A new word at the cue can change the answer.</b> We exchanged the hidden word inside the model for another one, for example Morocco for China at the cue Casablanca. The text stayed the same, but the model wrote Beijing and not Rabat. The answer followed the new word in {" and ".join(share("1.0"))} of the prompts, and with a move twice as large in {" and ".join(share("2.0"))}. After a control move, it was at most {max(share("1.0", "control") + share("2.0", "control"), key=lambda t: float(t.split("%")[0])).split(" ")[0]}. This does not prove that the untouched model uses its own hidden word. <a href="#change-the-hidden-word">Try it: Change the hidden word</a></li>
</ol>
<a class="shot" href="#figure-4">{FIGURE4}</a>
<p class="cap">The hidden word at the cue (left) and at the last token (right), layer by layer. Violet: the question needs it. Pink: it does not. <a href="#figure-4">Figure 4 in the paper</a></p></section>'''
def near(n):
    """A result file; if it is only in iCloud at the moment, the copy in the repository is used."""
    f = os.path.join(P1, "figures", n); return f if not os.stat(f).st_flags & 0x40000000 else os.path.join(REPO, "paper", "figures", n)
def SRC(n):
    """A style or script file; if it is only in iCloud at the moment, the copy in the repository is used."""
    f = os.path.join(P1, "web version files", n)
    if os.stat(f).st_flags & 0x40000000: f = os.path.join(REPO, "paper", "web-and-pdf", n); print("from the repository:", n)
    return open(f, encoding="utf8").read()
def result(n):
    """A saved result; if it is only in iCloud at the moment, the copy in the repository is used."""
    f = os.path.join(P1, "results", n); return f if os.path.exists(f) and not os.stat(f).st_flags & 0x40000000 else os.path.join(REPO, "paper", "results", n)
# ---------- the picture cards (p1_web_cards.py), with the values and words of the saved results
sp = importlib.util.spec_from_file_location("cards", os.path.join(P1, "scripts", "p1_web_cards.py")); web_cards = importlib.util.module_from_spec(sp); sp.loader.exec_module(web_cards)
z7 = np.load(result("run 5.10/7B/p1-run510-7B.npz")); FORM = {w: k for k, w in enumerate(z7["forms"].astype(str))}; NEAR = z7["near20"][:, :10]          # word map of the 7B model
close = lambda w, target: FORM[target] in NEAR[FORM[w]]                                                                                      # the target is among the ten nearest words of w
S7 = json.load(open(near("p1-sensory-numbers.json"), encoding="utf8"))["7B"]; PAGE = json.load(open(near("p1-exchange-page.json"), encoding="utf8")); VESPA = PAGE["facts"]["p510-001-italy"]
pair = next(q for q in PAGE["models"]["7B"]["pairs"] if q["f"] == "p510-001-italy" and q["p"] == "p510-036-pakistan"); assert [pair["x"].index("Islamabad"), 1] in pair["r"]          # the model wrote the new answer
CARDS = web_cards.cards(ids={h[0] for h in HEAD["m"].values()}, shown=EX[0]["cue"][14], count=(S7["first third | cue"]["itself"]["count"], S7["first third | last token"]["itself"]["count"], S7["n"]),
                        curves=json.load(open(result("run 5.10/7B/p1-run510-7B-tests.json"), encoding="utf8"))["main"]["by layer"], is_planet=lambda w: close(w, "portugal"), is_moon=lambda w, p: close(w, p) and not close(w, "portugal"),
                        change=("".join(VESPA["t"]), VESPA["h"], VESPA["a"], PAGE["facts"]["p510-036-pakistan"]["h"], PAGE["facts"]["p510-036-pakistan"]["a"]), headings=[h[1] for h in HEAD["m"].values() if h[3] == "Discussion"])
fonts = "https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&amp;family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;0,8..60,700;1,8..60,400&amp;display=swap"
page = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{PAPER_TITLE}</title>
<meta name="claude:search" content="Research paper about language models with its supplement and five interactive pages. It asks whether the Jacobian lens can show words that a model does not write in its early layers. Eight picture cards lead to the main sections. Readers move a slider through the layers of one example, read the paper with linked figures, tables and references, and open interactive pages with all 677 prompts. White page with a serif text, yellow marks the hidden word.">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="{fonts}">
<style>
{SRC("style.css")}{SRC("code.css")}</style>
</head>
<body>
<nav id="bar" aria-label="Pages"><a href="#paper">Paper</a><a href="#supplement">Supplement</a><a href="#table-s1">Table S1</a><a href="#before-and-after-the-cue">Before and after the cue</a><a href="#words-from-0-to-100">Words from 0 to 100</a><a href="#the-sky-of-one-prompt">The sky of one prompt</a><a href="#change-the-hidden-word">Change the hidden word</a><a href="#code">Code</a></nav>
<main id="paper">
<header class="hero">
<h1>{PAPER_TITLE}</h1>
{CARDS}
<dl class="who"><div><dt>Author</dt><dd>Mustafa Ozgul, M.D.</dd></div><div><dt>Affiliation</dt><dd>A1 Diagnosis, Irvine, California, USA</dd></div><div><dt>Version</dt><dd>{DATE}{'. Places in a dashed frame are still open.' if '<mark>' in paper + supplement else ''}</dd></div><div><dt>Preprint</dt><dd><a href="{PREPRINT}">alphaXiv</a>, DOI <a href="https://doi.org/{DOI}">{DOI}</a></dd></div></dl>
<h2 id="layer-by-layer">One example, layer by layer</h2>
<figure class="demo">
<div class="ask" role="group" aria-label="Question"><button type="button" data-q="0" aria-pressed="true">Question that needs the hidden word</button><button type="button" data-q="1" aria-pressed="false">Question that does not need it</button></div>
<p class="sentence">{sentence}</p>
<div class="run"><button id="play" type="button">Play</button><div><input id="layer" type="range" min="0" max="{L - 1}" value="14" aria-label="Layer"><div class="parts"><i style="flex:25">sensory</i><i style="flex:8">workspace</i><i style="flex:{L - 33}">motor</i></div></div></div>
<p class="now" aria-live="polite">Layer 14</p>
<div class="lists"><div><h2>First ten words at the end of the cue (“ama”)</h2><ol id="at-cue"></ol></div><div><h2>First ten words at the last token (“is”)</h2><ol id="at-last"></ol></div></div>
<figcaption id="note">{EX[0]["note"]}</figcaption>
</figure>
{SHORT}
</header>
<div class="page"><details class="toc"><summary>Contents</summary>{toc_m}</details><article>
{paper}
</article></div>
</main>
<main id="supplement">
<header class="hero"><h1>Supplementary information</h1><p class="by">{PAPER_TITLE}. <b>Mustafa Ozgul, M.D.</b>, A1 Diagnosis, Irvine, California, USA</p></header>
<div class="page"><details class="toc flat"><summary>Contents</summary>{toc_s}</details><article>
{supplement}
</article></div>
</main>
<main id="code" hidden><div class="repo">
<h1>hidden-words-in-early-layers</h1>
<p class="lead">All programs and notebooks of the paper: {INFO["programs"]} programs and {INFO["notebooks"]} notebooks. The saved readouts, the results and the study plans are in the <a href="{CODE}">GitHub repository</a>.</p>
<p class="start"><b>Start here</b> <a href="#code-paper-core-lens-py">The J-lens</a> <a href="#code-paper-core-interventions-py">Exchange of a word</a> <a href="#code-paper-core-make-tables-py">Main results</a> <a href="#code-paper-core-tests-test-core-py">Unit tests</a> <a href="#code-paper-scripts-p1-run510-analyze-py">Planned tests</a> <a href="#code-paper-scripts-p1-rank-at-cue-py">Search without knowing the hidden word</a> <a href="#code-paper-scripts-p1-run513-analyze-py">Wider search</a> <a href="#code-paper-scripts-p1-run512-analyze-py">Groups of layers</a> <a href="#code-first-experiment-make-the-lens-7b-py">J-lens of the 7B model</a> <a href="#code-paper-p1-run510-13b-colab-ipynb">Notebook of the 13B model</a></p>
<input class="find" id="find" type="search" placeholder="Go to a file, or search for a word in the code" aria-label="Go to a file, or search for a word in the code">
<p class="path" id="where"></p>
<section class="box" id="listing"><ul class="files" id="tree"><li><a href="#code"><span></span><b>The files are loading …</b></a></li></ul></section>
<section class="box" id="file" hidden><header><span><b id="size"></b><br><span id="about"></span><br id="gap"><span id="note" hidden></span></span><button id="copy" type="button">Copy</button><button id="wrap" type="button">Do not wrap lines</button></header><div class="src" id="src"></div></section>
<section class="box" id="readme"><header><b>README.md</b></header><div class="md">{INFO["readme"]}</div></section>
</div></main>
<main id="live" hidden><iframe title="Interactive page"></iframe></main>
<script type="application/json" id="example">{json.dumps(EX, ensure_ascii=False).replace("<", chr(92) + "u003c")}</script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.11.1/highlight.min.js"></script>
<script>
{SRC("code.js")}</script>
<script>
{SRC("script.js")}</script>
</body>
</html>
'''
page = page.replace('<figcaption>To continue this text with <span class="a">', '<figcaption>To continue this text with <span>').replace('never writes: <span class="h">', 'never writes: <span>')
FIVE = "shows this prompt and five others in all layers of both models"                # until version 6.42; the page has more prompts now
if FIVE in page: page = page.replace(FIVE, f"shows this prompt and {len(json.load(open(near('p1-sky-prompts.json'), encoding='utf8'))) - 1} others in all layers of both models")
open(os.path.join(OUT, "index.html"), "w", encoding="utf8").write(page)
here = lambda f: os.path.exists(f) and not os.stat(f).st_flags & 0x40000000          # False: the file is only in iCloud at the moment
def take(source, target):
    """Copies a page. If it is only in iCloud, the copy of an earlier web version is used; if there is none, the page is named."""
    older = [source] + sorted((os.path.join(r, os.path.basename(target)) for r, _, fs in os.walk(os.path.join(P1, "Web version")) if os.path.basename(target) in fs and not r.startswith(OUT)), key=os.path.getmtime, reverse=True)
    good = [f for f in older if here(f) and os.path.getsize(f) == os.path.getsize(source)]
    if good: subprocess.run(["cp", "-c", good[0], target], check=True)
    else: print("only in iCloud, not copied:", os.path.basename(target))
for n, f in (("Table S1 - interactive.html", "table-s1.html"), ("Before and after the cue.html", "before-and-after-the-cue.html"), ("Words from 0 to 100.html", "words-from-0-to-100.html"), ("Change the hidden word.html", "change-the-hidden-word.html")): take(os.path.join(P1, n), os.path.join(OUT, f))
SKY = os.path.join(P1, "The sky of one prompt - all prompts")                       # the page and its data files (322 prompts)
take(os.path.join(SKY, "the-sky-of-one-prompt.html"), os.path.join(OUT, "the-sky-of-one-prompt.html")); os.makedirs(os.path.join(OUT, "sky"))
for n in sorted(os.listdir(os.path.join(SKY, "sky"))): take(os.path.join(SKY, "sky", n), os.path.join(OUT, "sky", n))
# ---------- checks: every link has a goal; the whole text of both Word files is on the page
ids = set(re.findall(r' id="([^"]+)"', page)) | set(LIVE.values()) | {"paper"} | {"code-" + r["id"] for r in json.load(open(os.path.join(OUT, "code.json"), encoding="utf8"))}; goals = collections.Counter(re.findall(r'href="#([^"]+)"', page)); lost = {g: n for g, n in goals.items() if g not in ids}; norm = lambda s: re.sub(r"\W+", "", un(re.sub(r"<[^>]+>", "", s))); whole = norm(page); missing = []
for d in "ms":
    for q in DOC[d].B:
        if q[0] == "p" and style(q[1]) not in ("Title", "Centered", "DraftNote", "Note"): t = notes("".join(a for a, _ in runs(q[1]))); t = MARK.sub(r"\2", t); all(norm(v) in whole for v in re.split(re.escape(WEB) + r"(?:#[a-z0-9-]+)?", t)) or missing.append(t[:100])
        if q[0] == "tbl": missing += [c for c in (un(we.text(c)) for c in CELL.findall(q[1])) if norm(c) not in whole]
print(f"{len(page) / 1e3:.0f} KB page, {len(os.listdir(os.path.join(OUT, 'img')))} figures; links:", dict(links)); print("links without a goal:", lost); print("text that is missing on the page:", missing); print("notes replaced:", dict(used)); print("open places:", re.findall(r"<mark>(.*?)</mark>", page))
print("citations that are not linked:", sorted(set(re.findall(r"(?:[A-Z][A-Za-z’-]+(?: et al\.| and [A-Z][A-Za-z’-]+)?),? \(?(?:19|20)\d\d\b", re.sub(r"<a [^>]*>.*?</a>", "", re.sub(r'<ul class="refs">.*?</ul>', "", page, flags=re.S)))))[:20])

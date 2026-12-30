"""
Paper 1 (28 Dec 2026): joins the two PDF files that the investigator made with Word (paper, supplement) into one file for arXiv.
  1  pdfunite copies all pages without any change of the text, the fonts and the pictures
  2  every web address in the text becomes a real link (also if it goes over two lines); title and author are set. This is only added at the end of the file; nothing that is already in the file is changed.
  3  checks: same text, same pictures of all pages, number of links
Run it with:  <python> -I scripts/p1_join_pdf.py "<paper.pdf>" "<supplement.pdf>" "<new file.pdf>"          (needs poppler: pdfunite, pdftotext, pdftoppm)
"""
import html, os, re, subprocess, sys, tempfile
A, B, OUT = sys.argv[1:4]
if os.path.exists(OUT): raise SystemExit("This file exists already: " + OUT)
run = lambda *c: subprocess.run(c, capture_output=True, text=True, check=True).stdout; tmp = tempfile.mkdtemp(); J = os.path.join(tmp, "joined.pdf"); run("pdfunite", A, B, J); raw = open(J, "rb").read(); OBJ = {int(m.group(1)): m for m in re.finditer(rb"(?:^|[\r\n])(\d+) 0 obj\b(.*?)endobj", raw, re.S)}; ref = lambda s, k: [int(v) for v in re.findall(rb"(\d+) 0 R", re.search(rb"/" + k + rb"\s*(\[[^\]]*\]|\d+ 0 R)", s).group(1))]
trailer = raw[raw.rindex(b"trailer"):]; root = ref(trailer, b"Root")[0]; prev = int(re.search(rb"startxref\s+(\d+)", trailer).group(1)); size = int(re.search(rb"/Size (\d+)", trailer).group(1))
def pages(n):
    s = OBJ[n].group(2); return [n] if re.search(rb"/Type\s*/Page\b(?!s)", s) else [p for k in ref(s, b"Kids") for p in pages(k)]
P = pages(ref(OBJ[root].group(2), b"Pages")[0]); X = run("pdftotext", "-bbox", J, "-"); new, links, text = {}, [], {}
PAGE = re.findall(r'<page width="([\d.]+)" height="([\d.]+)">(.*?)</page>', X, re.S); assert len(PAGE) == len(P); KNOWN = set()
import importlib.util
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = importlib.util.spec_from_file_location("we", os.path.join(P1, "scripts", "p1_word_edit.py")); we = importlib.util.module_from_spec(sp); sp.loader.exec_module(we)
for f in (A, B):
    for _, q in we.Doc(f[:-4] + ".docx").B: KNOWN |= {u.rstrip(".,;)") for u in re.findall(r"https?://[^\s<>\]]+", html.unescape(we.text(q)))}
def words(p): return [(html.unescape(t), *map(float, c)) for *c, t in re.findall(r'<word xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)" yMax="([\d.-]+)">(.*?)</word>', p, re.S)]
def full(W, i):
    """the whole address that begins in word i. All addresses are known from the two Word files (same names as the PDF files)"""
    t = W[i][0]; a = t.index("http"); f = t[a:]; c = [u for u in KNOWN if f.startswith(u) and not re.match(r"[A-Za-z0-9/_#-]", f[len(u):])]
    if c: return a, [i], max(c, key=len)
    for u in sorted(KNOWN, key=len, reverse=True):
        if not u.startswith(f): continue
        k, rest = [i], u[len(f):]
        while rest and k[-1] + 1 < len(W):
            r = W[k[-1] + 1][0]; n = min(len(r), len(rest))
            if r[:n] != rest[:n]: break
            k.append(k[-1] + 1); rest = rest[n:]
        if not rest: return a, k, u
    raise SystemExit("address not found in the Word files: " + f)
nxt = size
for n, (w, h, p) in zip(P, PAGE):
    W, ann = words(p), []
    for i in range(len(W)):
        if "http" not in W[i][0]: continue
        a, k, u = full(W, i); left = len(u)
        for j in k:
            t, x0, y0, x1, y1 = W[j]; s = a if j == i else 0; e = min(len(t), s + left); left -= e - s; c = (x1 - x0) / len(t); box = (x0 + s * c, float(h) - y1, x0 + e * c, float(h) - y0); new[nxt] = b"<< /Type /Annot /Subtype /Link /Rect [%.2f %.2f %.2f %.2f] /Border [0 0 0] /A << /S /URI /URI (%s) >> >>" % (*box, u.encode()); ann.append(nxt); nxt += 1
        links.append((P.index(n) + 1, u))
    if ann: s = OBJ[n].group(2).strip(); assert b"/Annots" not in s and s.endswith(b">>"); new[n] = s[:-2] + b" /Annots [" + b" ".join(b"%d 0 R" % v for v in ann) + b"] >>"
info = nxt; new[info] = b"<< /Title (Identifying Hidden Words in the Early Layers of LLMs: A Planetary Analogy) /Author (Mustafa Ozgul) >>"; out = raw if raw.endswith(b"\n") else raw + b"\n"; at = {}
for n in sorted(new): at[n] = len(out); out += b"%d 0 obj\n%s\nendobj\n" % (n, new[n])
x = len(out); out += b"xref\n" + b"".join(b"%d 1\n%010d 00000 n \n" % (n, at[n]) for n in sorted(at)) + b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R /Prev %d >>\nstartxref\n%d\n%%%%EOF\n" % (info + 1, root, info, prev, x); open(OUT, "wb").write(out)
both = run("pdftotext", A, "-") + run("pdftotext", B, "-"); assert run("pdftotext", OUT, "-") == both; print("text: the same as in both files")
def pics(f, d): os.makedirs(d); run("pdftoppm", "-r", "40", f, os.path.join(d, "p")); return [open(os.path.join(d, q), "rb").read() for q in sorted(os.listdir(d))]
one = pics(A, tmp + "/a") + pics(B, tmp + "/b"); two = pics(OUT, tmp + "/c"); print("pictures of the pages: the same" if one == two else "pictures of the pages: DIFFERENT", len(one), len(two)); print(len(links), "links,", len({u for _, u in links}), "different addresses"); [print("  page", p, u) for p, u in links]

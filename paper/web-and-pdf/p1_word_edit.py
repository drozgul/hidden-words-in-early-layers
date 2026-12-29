"""
Small tools for changing a Word file that the author has edited in Word (27 Dec 2026). Everything that is not named stays exactly as it is: their text, their formatting, the pictures.
  D = Doc(path)            reads the file
  D.find(text)             number of the one paragraph or table whose text begins with this text
  D.set(i, text)           new text for paragraph i; paragraph format and the format of its first words stay
  D.after(i, text, like)   new paragraph after number i, with the format of paragraph `like`
  D.drop(i)                takes block i out (only in the new version)
  D.sub(regex, function)   replaces in the whole text, also if Word has cut a word into several pieces; returns the number of places
  D.together(i)            table title i and the table after it stay on one page (keep with next, no row is cut)
  D.save(path)             writes a NEW file; an existing file is never overwritten
"""
import os, re, zipfile
from xml.sax.saxutils import escape
import xml.etree.ElementTree as ET
TAG = re.compile(r"<w:(tbl|p|sectPr|sdt|bookmarkStart|bookmarkEnd|proofErr)\b"); WT = re.compile(r"<w:t(?: [^>]*)?>([^<]*)</w:t>"); PAR = re.compile(r"<w:p(?: [^>]*)?(?<!/)>.*?</w:p>", re.S)
text = lambda x: "".join(WT.findall(x))
class Doc:
    def __init__(s, path):
        with zipfile.ZipFile(path) as z: s.files = [(i.filename, z.read(i.filename)) for i in z.infolist() if not i.filename.endswith("/")]
        d = dict(s.files)["word/document.xml"].decode("utf8"); a, b = d.index("<w:body>") + 8, d.rindex("</w:body>"); s.head, body, s.tail = d[:a], d[a:b], d[b:]; s.B, i = [], 0; assert "<w:ins " not in body and "<w:del " not in body, "the file contains tracked changes"
        while i < len(body):
            m = TAG.search(body, i)
            if not m: s.B.append(["raw", body[i:]]); break
            if m.start() > i: s.B.append(["raw", body[i:m.start()]])
            t = m.group(1); c = re.compile(r"<w:p(?: [^>]*)?/>").match(body, m.start()) if t == "p" else None; j = c.end() if c else body.index(f"</w:{t}>", m.start()) + len(t) + 5 if t in ("tbl", "p", "sectPr", "sdt") else body.index(">", m.start()) + 1; s.B.append([t, body[m.start():j]]); i = j
        assert "".join(x for _, x in s.B) == body
    def find(s, start, kind=("p", "tbl")):
        k = [i for i, (t, x) in enumerate(s.B) if t in kind and text(x).startswith(escape(start))]; assert len(k) == 1, (len(k), start); return k[0]
    def text(s, i): return text(s.B[i][1])
    def set(s, i, new):
        x = s.B[i][1]; assert s.B[i][0] == "p"; m = re.match(r"<w:p(?: [^>]*)?>\s*(?:<w:pPr>.*?</w:pPr>)?", x, re.S); r = re.search(r"<w:r(?: [^>]*)?>\s*(<w:rPr>.*?</w:rPr>)?", x[m.end():], re.S); s.B[i][1] = f'{m.group(0)}<w:r>{r.group(1) or "" if r else ""}<w:t xml:space="preserve">{escape(new)}</w:t></w:r></w:p>'
    def after(s, i, new, like):
        x = re.sub(r"^<w:p [^>]*>", "<w:p>", s.B[like][1]); s.B.insert(i + 1, ["p", x]); s.set(i + 1, new); return i + 1
    def drop(s, i): s.B[i] = ["raw", ""]
    def sub(s, rx, fn):
        n = 0; rx = re.compile(rx)
        def one(m):
            nonlocal n
            p = m.group(0); seg = list(WT.finditer(p)); full = "".join(q.group(1) for q in seg); hits = list(rx.finditer(full))
            if not hits: return p
            ch = list(full)
            for h in hits:
                new = fn(h)
                if new != h.group(0): n += 1; ch[h.start():h.end()] = [new] + [""] * (h.end() - h.start() - 1)
            out, at, k = [], 0, 0
            for q in seg: L = len(q.group(1)); new = "".join(ch[k:k + L]); out += [p[at:q.start()], q.group(0) if new == q.group(1) else f'<w:t xml:space="preserve">{new}</w:t>']; at = q.end(); k += L
            return "".join(out) + p[at:]
        for b in s.B:
            if b[0] in ("p", "tbl", "sdt"): b[1] = PAR.sub(one, b[1])
        return n
    def together(s, i):
        def keep(p):
            if "<w:keepNext" in p: return p
            m = re.match(r"<w:p(?: [^>]*)?>\s*<w:pPr>\s*(?:<w:pStyle [^>]*/>)?", p)
            if m: return p[:m.end()] + "<w:keepNext/>" + p[m.end():]
            m = re.match(r"<w:p(?: [^>]*)?>", p); return p[:m.end()] + "<w:pPr><w:keepNext/></w:pPr>" + p[m.end():]
        j = i + 1; assert s.B[i][0] == "p" and s.B[j][0] == "tbl"; s.B[i][1] = keep(s.B[i][1]); ROW = re.compile(r"<w:tr(?: [^>]*)?>.*?</w:tr>", re.S); x = s.B[j][1]; rows = list(ROW.finditer(x)); out, at = [], 0
        for k, r in enumerate(rows):
            q = r.group(0)
            if "<w:cantSplit" not in q: q = q.replace("<w:trPr>", "<w:trPr><w:cantSplit/>", 1) if "<w:trPr>" in q else re.sub(r"^(<w:tr(?: [^>]*)?>)", r"\1<w:trPr><w:cantSplit/></w:trPr>", q, count=1)
            if k < len(rows) - 1: q = PAR.sub(lambda m: keep(m.group(0)), q)
            out += [x[at:r.start()], q]; at = r.end()
        s.B[j][1] = "".join(out) + x[at:]
    def save(s, path):
        if os.path.exists(path): raise SystemExit("This file exists already. It is not overwritten: " + path)
        d = s.head + "".join(x for _, x in s.B) + s.tail; ET.fromstring(d.encode("utf8"))
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z: [z.writestr(n, d.encode("utf8") if n == "word/document.xml" else b) for n, b in s.files]
        return path

"""
Paper 1 (28 Dec 2026): Word files in the format of arXiv (info.arxiv.org/help/policies/format_requirements.html: no line numbers, single-spaced text, 10 to 14 point type, margins of at least 1 inch). The text, the tables and the figures are not changed.
Run it with:  <python> -I scripts/p1_arxiv_format.py "<file.docx>" "<new file.docx>"
"""
import importlib.util, os, re, sys
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = importlib.util.spec_from_file_location("we", os.path.join(P1, "scripts", "p1_word_edit.py")); we = importlib.util.module_from_spec(sp); sp.loader.exec_module(we)
D = we.Doc(sys.argv[1]); before = "\n".join(we.text(x) for _, x in D.B); k = [i for i, (t, _) in enumerate(D.B) if t == "sectPr"]; assert len(k) == 1; x = D.B[k[0]][1]; assert x.count("<w:lnNumType") == 1; D.B[k[0]][1] = re.sub(r"<w:lnNumType[^>]*/>", "", x); m = re.search(r"<w:pgMar [^>]*>", x).group(0); assert all(int(re.search(rf'w:{s}="(\d+)"', m).group(1)) >= 1440 for s in ("top", "right", "bottom", "left"))
st = dict(D.files)["word/styles.xml"].decode("utf8"); n = st.count('w:line="360"'); st = st.replace('w:line="360"', 'w:line="240"'); D.files = [(a, st.encode("utf8") if a == "word/styles.xml" else b) for a, b in D.files]; direct = sum(q.count('w:line="360"') + q.count('w:line="480"') for _, q in D.B)
for i, (t, q) in enumerate(D.B):          # title and table on one page (not for tables that are longer than a page)
    if t == "p" and re.match(r"Table S?\d+[AB]?\. ", we.text(q)) and D.B[i + 1][0] == "tbl" and D.B[i + 1][1].count("<w:tr>") + D.B[i + 1][1].count("<w:tr ") < 35: D.together(i)
D.save(sys.argv[2]); E = we.Doc(sys.argv[2]); assert "\n".join(we.text(q) for _, q in E.B) == before; print(os.path.basename(sys.argv[2]), "| line numbers removed | styles set to single spacing:", n, "| other wide lines in the text:", direct, "| text unchanged")

"""
Paper 1 (28 Dec 2026): the page "Code" of the web version (decision of the author). Writes code.json (one record per line: path, description, lines, text) and the README as HTML from the folder of the GitHub repository.
Included: all programs, all notebooks (without the embedded data), the read-me, licence and requirements. Not included: study plans, data and results (they come with the GitHub repository).
Run it with:  <python> -I scripts/p1_make_web_code.py "<folder of the repository>" "<folder of the web version>"
"""
import ast, glob, html, json, os, re, subprocess, sys
R, OUT = sys.argv[1:3]; slug = lambda p: re.sub(r"[^a-z0-9]+", "-", p.lower()).strip("-"); read = lambda f: open(os.path.join(R, f), encoding="utf8").read()
F = [os.path.relpath(f, R) for f in glob.glob(os.path.join(R, "**", "*"), recursive=True) if os.path.isfile(f) and "__pycache__" not in f]; F = sorted((f for f in F if not f.startswith(("Exp #5", "docs/", "figures/")) and (f.endswith((".py", ".ipynb")) or re.match(r"(paper/(scripts|web-and-pdf|earlier-versions)|first-experiment/scripts|independent-checks)/", f) or "/" not in f and f in ("README.md", "LICENSE", "CITATION.cff", "requirements.txt"))), key=str.lower)
KNOWN = {"README.md": "What is in the repository, and which file belongs to which part of the paper", "LICENSE": "MIT License for the code", "CITATION.cff": "How to cite this work", "requirements.txt": "Python packages for the analysis", "paper/scripts/p1_table_s1_page.html": "Template of the interactive Table S1", "paper/scripts/p1_words_page.html": "Template of the page “Words from 0 to 100”"}
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); KNOWN.update(json.load(open(os.path.join(P1, "web version files", "code-descriptions.json"), encoding="utf8"))); QUOTE = {}; rows = []
def about(f, t):
    if f in KNOWN: return KNOWN[f]
    if f.endswith(".ipynb"): h = next(l for c in json.load(open(os.path.join(R, f), encoding="utf8"))["cells"] if c["cell_type"] == "markdown" for l in "".join(c["source"]).split("\n") if l.startswith("# ")); return re.sub(r"[*`#]", "", h).strip() + " (Google Colab)"
    if f.endswith(".py"):
        try: d = ast.get_docstring(ast.parse(t)) or ""
        except SyntaxError: d = ""
        d = re.sub(r"\s+", " ", d); d = re.sub(r"^Exp #5,? run 5\.9:? ?", "First experiment: ", d); d = re.sub(r"^(Paper 1|Run 5\.\d+|Experiment 5)[^:]{0,90}: ?", "", d); d = re.sub(r"\((?:request|decision|question|idea|proposed)[^)]*\)", "", d); m = re.match(r"(.{25,190}?[.:;])(?: |$)", d); d = (m.group(1) if m else d[:170]).rstrip(".:; "); d = d[:-1] if d.endswith(")") and d.count(")") > d.count("(") else d; return d[:1].upper() + d[1:]
    return "List of facts (hidden word, cue, prompts, answers)" if "facts" in f else "Text file"
for f in F:
    if f.endswith(".ipynb"):
        t = "\n\n".join(f"# ---------- cell {i} ({'text' if c['cell_type'] == 'markdown' else 'code'}) ----------\n" + ("\n".join("# " + l for l in "".join(c["source"]).split("\n")) if c["cell_type"] == "markdown" else "".join(c["source"])) for i, c in enumerate(json.load(open(os.path.join(R, f), encoding="utf8"))["cells"])); t = re.sub(r"[A-Za-z0-9+/=]{300,}", lambda m: f"<embedded data, {len(m.group(0)):,} characters>", t)
    else: t = read(f)
    note = ""
    for a, b in QUOTE.get(os.path.basename(f), []): assert t.count(a) == 1; t = t.replace(a, b); note = "One comment is shortened here. The file with the digital fingerprint is in the GitHub repository."
    rows.append(dict(id=slug(f), p=f, d=about(f, t), n=t.count("\n") + 1, note=note, t=t.rstrip("\n")))
assert len({r["id"] for r in rows}) == len(rows); print("descriptions without a file:", [k for k in KNOWN if k not in {r["p"] for r in rows}]); print("files without an own description:", [r["p"] for r in rows if r["p"] not in KNOWN]); bad = re.compile(r"private words", re.I); assert not [r["p"] for r in rows if bad.search(r["t"])], [r["p"] for r in rows if bad.search(r["t"])]
open(os.path.join(OUT, "code.json"), "w", encoding="utf8").write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n")
h = subprocess.run(["pandoc", "-f", "gfm", "-t", "html", "--wrap=none"], input=read("README.md"), capture_output=True, text=True, check=True).stdout; name = {}; [name.setdefault(os.path.basename(r["p"]), r["id"]) for r in rows]
h = re.sub(r"<code>([^<]+)</code>", lambda m: f'<a href="#code-{name[os.path.basename(html.unescape(m.group(1)))]}"><code>{m.group(1)}</code></a>' if os.path.basename(html.unescape(m.group(1))) in name and not html.unescape(m.group(1)).startswith("python ") else m.group(0), h); h = re.sub(r'<h([1-3]) id="[^"]*">', r"<h\1>", h).replace("<h3>", "<h4>").replace("</h3>", "</h4>").replace("<h2>", "<h3>").replace("</h2>", "</h3>").replace("<h1>", "<h2>").replace("</h1>", "</h2>").replace("<table>", '<div class="scroll"><table>').replace("</table>", "</table></div>"); h = re.sub(r'<(td|th) style="[^"]*">', r"<\1>", h)
json.dump(dict(readme=h, files=len(rows), programs=sum(r["p"].endswith(".py") for r in rows), notebooks=sum(r["p"].endswith(".ipynb") for r in rows), lines=sum(r["n"] for r in rows)), open(os.path.join(OUT, "code-info.json"), "w", encoding="utf8"), ensure_ascii=False)
print(len(rows), "files,", sum(r["p"].endswith(".py") for r in rows), "programs,", sum(r["p"].endswith(".ipynb") for r in rows), "notebooks,", sum(r["n"] for r in rows), "lines,", round(os.path.getsize(os.path.join(OUT, "code.json")) / 1e3), "KB")
for r in rows[:14] + rows[60:72]: print(f"  {r['p'][:62]:62s} {r['n']:5d}  {r['d'][:120]}")

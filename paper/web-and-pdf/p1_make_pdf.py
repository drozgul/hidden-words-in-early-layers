"""
Paper 1 (28 Dec 2026): one PDF for arXiv (paper and supplement together), made from the web version, which comes from the two Word files. Clickable links, page numbers, bookmarks, all fonts inside the file.
Links to the interactive pages go to the public web address (WEB).
Run it with:  <python> -I scripts/p1_make_pdf.py "<folder of the web version>" "<new file .pdf>"
"""
import os, re, subprocess, sys, time, urllib.parse
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SRC, OUT = (os.path.abspath(p) for p in sys.argv[1:3]); WEB = "https://claude.ai/artifact/TMRwjKih44voZniWMCcsQn"
if os.path.exists(OUT): raise SystemExit("This file exists already: " + OUT)
s = open(os.path.join(SRC, "index.html"), encoding="utf8").read(); css = open(os.path.join(P1, "web version files", "print.css"), encoding="utf8").read()
s = s.replace('<html lang="en">', '<html lang="en" data-theme="light">').replace("</style>", css + "</style>", 1); a = s.index('<script type="application/json"'); s = s[:a] + "</body>\n</html>\n"
for v in ("table-s1", "before-and-after-the-cue", "words-from-0-to-100", "the-sky-of-one-prompt"): s = s.replace(f'href="#{v}"', f'href="{WEB}#{v}"')
s = s.replace('<a href="#paper">this page</a>', f'<a href="{WEB}">{WEB}</a>')
def long(m): return m.group(0).replace('class="tab"', 'class="tab long"') if m.group(0).count("<tr") > 34 else m.group(0)
s = re.sub(r'<figure class="tab".*?</figure>', long, s, flags=re.S); page = os.path.join(SRC, "print.html"); open(page, "w", encoding="utf8").write(s)
prof = os.path.join(P1, "results", "cache", "pdf", "profile"); os.makedirs(prof, exist_ok=True)
p = subprocess.Popen(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", f"--user-data-dir={prof}", "--no-pdf-header-footer", "--generate-pdf-document-outline", "--virtual-time-budget=9000", f"--print-to-pdf={OUT}", "file://" + urllib.parse.quote(page)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(60):
    time.sleep(1)
    if p.poll() is not None or (os.path.exists(OUT) and os.path.getsize(OUT) and time.time() - os.path.getmtime(OUT) > 3): break
if p.poll() is None: p.terminate()
os.replace(page, os.path.join(os.path.dirname(prof), "print-last.html")); print(os.path.getsize(OUT), "bytes")

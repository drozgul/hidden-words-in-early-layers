"""Paper 1 (30 December 2026): the page "The sky of one prompt" as ONE HTML file that works alone (double click, no internet, no other files). The drawing program is not changed; only the loading of the data is replaced.
Run it with:  <python> -I scripts/p1_sky_one_file.py "<folder of the page>" "<new file.html>" all | examples | <name of one prompt>
  all        all prompts, with the complete vectors of the six examples
  examples   only the six examples
  a name     one example without the complete vectors (small file, for example for a language model); only the choice of single dimensions is switched off, as for all prompts that are not one of the six examples
"""
import base64, gzip, json, os, re, sys
SRC, OUT, WHAT = sys.argv[1:4]; assert not os.path.exists(OUT), "This file exists already: " + OUT
WEB = "https://claude.ai/artifact/TMRwjKih44voZniWMCcsQn#the-sky-of-one-prompt"; s = open(os.path.join(SRC, "the-sky-of-one-prompt.html"), encoding="utf8").read(); read = lambda n: json.load(open(os.path.join(SRC, "sky", n + ".json"), encoding="utf8"))
a = s.index("const DATA=") + len("const DATA="); DATA, e = json.JSONDecoder().raw_decode(s[a:]); keep = lambda q: WHAT == "all" or (q.get("example") if WHAT == "examples" else q["name"] == WHAT); sky = {}
for m, d in DATA["m"].items():
    d["prompts"] = [q for q in d["prompts"] if keep(q)]; assert d["prompts"], "no such prompt"
    for q in d["prompts"]:
        f = q["file"]; full = sky.get(f) if WHAT == "all" else None
        if f not in sky: sky[f] = read(f) if WHAT == "all" else {}
        if WHAT != "all": sky[f][q["name"]] = read(f)[q["name"]]
        if q.get("example"):
            if WHAT not in ("all", "examples"): q["example"] = False; continue
            for k in ("vectors", "layers"): sky[f"{k}-{m}-{q['name']}"] = read(f"{k}-{m}-{q['name']}")
s = s[:a] + json.dumps(DATA, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/") + s[a + e:]
old = 'fetch("sky/"+a+".json").then(r=>{if(!r.ok)throw new Error("file "+a+", "+r.status);return r.json()})'; assert s.count(old) == 1; s = s.replace(old, '(SKY[a]?Promise.resolve(SKY[a]):Promise.reject(new Error("these numbers are only on the web page")))')
i = s.index("const DATA="); i = s.rindex("<script", 0, i); s = s[:i] + '<script type="application/json" id="sky-data">' + json.dumps(sky, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/") + "</script>\n" + s[i:]; s = s.replace("const DATA=", 'const SKY=JSON.parse(document.getElementById("sky-data").textContent);\nconst DATA=', 1)
if WHAT not in ("all", "examples"):          # the vectors of the background words are needed only together with the complete vectors of an example
    empty = base64.b64encode(gzip.compress(b"", mtime=0)).decode(); s, n = re.subn(r'(<script type="text/plain" id="v-(?:7B|13B)-stars">)[^<]*', lambda m: m.group(1) + empty, s); assert n == 2
    f = 't==="examples"?q.example:'; assert s.count(f) == 1; s = s.replace(f, 't==="examples"?true:')
if WHAT != "all":
    t = re.search(r"This page shows (?:all|265 of the) 320 prompts.*?(?=</p>|</li>|</div>|</details>)", s, re.S); assert t; s = s.replace(t.group(0), f"This file shows only {'the six examples' if WHAT == 'examples' else 'one example'}. More prompts are on the web page: {WEB}")
open(OUT, "w", encoding="utf8").write(s); print(os.path.basename(OUT), f"{os.path.getsize(OUT) / 1e6:.2f} MB |", {m: len(d['prompts']) for m, d in DATA['m'].items()}, "prompts |", len(sky), "data files inside | fetch left:", s.count("fetch("))

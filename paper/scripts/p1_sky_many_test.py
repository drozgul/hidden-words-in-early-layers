"""Paper 1: tests of the page "The sky of one prompt" with all prompts.

data   compares the Sun, the planets and the moons of every prompt and every layer in the data files with a separate
       calculation from the saved lists of the J-lens (plain sets, other code than the page program)
page   opens the page in Chrome without a window, chooses many prompts and layers, and compares what stands on the screen
       with the data files; also the search, the topics and a prompt without planets

Run it with:  <python> -I scripts/p1_sky_many_test.py data "<folder of the page>" 7B|13B
              <python> -I scripts/p1_sky_many_test.py page "<folder of the page>"
"""
import functools
import glob
import html
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import threading

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODE, FOLDER = sys.argv[1], os.path.abspath(sys.argv[2])
FILES = [f for f in sorted(glob.glob(os.path.join(FOLDER, "sky", "*.json"))) if "vectors-" not in f and "layers-" not in f]
PROMPTS = {n: d for f in FILES for n, d in json.load(open(f, encoding="utf8")).items()}


def data(model: str) -> None:
    tokenizer = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
    items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}
    folders = {"7B": ("run 5.10/7B", "run 5.9 with the program of run 5.10"), "13B": ("run 5.10/13B",)}[model]
    states = bad = 0
    near = None
    for folder in folders:
        z = np.load(os.path.join(P1, "results", folder, f"p1-run510-{model}.npz"))
        z = {k: z[k] for k in ("name", "cond", "offsets", "top", "place", "token_ids", "forms", "near20")}
        forms = [str(w) for w in z["forms"]]
        number = {w: k for k, w in enumerate(forms)}
        near = z["near20"][:, :10] if near is None else near            # the first file is in the order of closeness
        ten = [set(map(int, row)) if row[0] >= 0 else None for row in near]
        for i in np.flatnonzero(z["cond"] == 0):
            name = str(z["name"][i])
            if name not in PROMPTS:
                continue
            page = PROMPTS[name][model]
            a, b = int(z["offsets"][i]), int(z["offsets"][i + 1])
            hidden = number[page["hidden"].strip().lower()]
            text = items[name]["sentences"][0].lower()
            banned = {v for u in re.findall("[a-z]+", text) for v in (u, u + "s", u.rstrip("s"))}
            pieces = [tokenizer.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]]
            stems = {p[:4] for p in pieces if p.isalpha() and p in number}

            def free(k):
                w = forms[k]
                return ten[k] is not None and w not in banned and w[:4] not in stems and w[:4] != forms[hidden][:4]

            for layer in range(z["top"].shape[1]):
                seen = {int(k) for k in z["top"][a:b, layer, :10].ravel() if k >= 0}
                seen = {k for k in seen if free(k)}
                planets = {k for k in seen if hidden in ten[k]}
                moons = {k for k in seen - planets if any(ten[v] is not None and hidden in ten[v] and free(v) for v in ten[k])}
                here, words = page["layers"][layer], page["words"]
                want = (sorted(forms[k] for k in planets), sorted(forms[k] for k in moons),
                        bool((z["place"][a:b, layer] <= 10).any()), int(z["place"][a:b, layer].min()))
                got = (sorted(words[p[0]] for p in here["p"]), sorted(words[m[0]] for m in here["m"]),
                       bool(here["sun"]), here["sp"][1])
                states += 1
                if want != got:
                    bad += 1
                    if bad < 4:
                        print("DIFFERENT", name, layer, want, got)
            for planet, graph in zip(page["planets"], page["geo"]):     # the number of the Sun among the nearest words
                order = [int(v) for v in near[number[page["words"][planet]]]]
                bad += graph["r"] != order.index(hidden) + 1
    print(f"{model}: {states} states of {len(PROMPTS)} prompts, {bad} different", "ALL TESTS PASSED" if not bad else "FAILED")


SCRIPT = """<script>window.ERR=[];addEventListener("error",e=>ERR.push(e.message));addEventListener("unhandledrejection",e=>
ERR.push(String(e.reason)));(async()=>{while(!document.body.dataset.ready)await new Promise(r=>setTimeout(r,30));const o=[];
for(const [m,n,k] of %s){const i=P.findIndex(q=>q.name===n);await go(i,k,m);o.push([m,n,k,cards.length,document.querySelectorAll(
"#all tr[data-l]").length,[...document.querySelectorAll("#now tbody tr td:first-child")].map(x=>x.textContent.toLowerCase()),
$("lab").textContent,cards.filter(c=>c.score.textContent).length])}const f=[];for(const t of ["brazil","vasco","jkqx"]){$("find").value=t;
$("find").oninput();f.push([t,$("pick").children.length,$("count").textContent])}$("find").value="";$("topic").value="all";$("topic").onchange();
f.push(["all",$("pick").children.length,$("count").textContent]);$("rnd").onclick();await new Promise(r=>setTimeout(r,900));
f.push(["random",document.querySelectorAll("#pick .on").length,location.hash]);const e=document.createElement("pre");e.id="OUT";
e.textContent=JSON.stringify({o,f,err:ERR});document.body.append(e)})()</script></body>"""


def page() -> None:
    rng = np.random.default_rng(3)
    names = [list(PROMPTS)[k] for k in rng.permutation(len(PROMPTS))[:45]]
    names += [n for n, d in PROMPTS.items() if not d["7B"]["planets"]][:3]
    todo = [[m, n, int(rng.integers(len(PROMPTS[n][m]["layers"])))] for n in names for m in PROMPTS[n]]
    text = open(os.path.join(FOLDER, "the-sky-of-one-prompt.html"), encoding="utf8").read()
    open(os.path.join(FOLDER, "test.html"), "w", encoding="utf8").write(text.replace("</body>", SCRIPT % json.dumps(todo)))
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(quiet, directory=FOLDER))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = tempfile.mkdtemp()
    out = subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new",
                          f"--user-data-dir={profile}", "--window-size=1300,1000", "--virtual-time-budget=50000", "--dump-dom",
                          f"http://127.0.0.1:{server.server_port}/test.html#still=1"], capture_output=True, text=True,
                         timeout=55).stdout
    r, bad = json.loads(html.unescape(re.search(r'<pre id="OUT">(.*?)</pre>', out, re.S).group(1))), 0
    for m, n, k, graphs, rows, words, label, scores in r["o"]:
        d = PROMPTS[n][m]
        here = d["layers"][k]
        want = ([d["hidden"].lower()] if here["sun"] else []) + [d["words"][x[0]] for x in here["p"] + here["m"]]
        good = graphs == len(d["planets"]) == scores and rows == len(d["layers"]) and sorted(words) == sorted(want)
        bad += not (good and label.startswith(f"Layer {k - 1} " if k else "Token embedding (E)"))      # layers counted as in the code of Gurnee et al.
    print(len(r["o"]), "states on the screen,", bad, "different | search:", r["f"], "| errors:", r["err"])


if __name__ == "__main__":
    data(sys.argv[3]) if MODE == "data" else page()

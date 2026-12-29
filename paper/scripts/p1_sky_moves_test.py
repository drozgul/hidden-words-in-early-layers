"""Paper 1: tests of the moving words of the page "The sky of one prompt" (p1_sky_moves.py, p1_sky_many_page.py).

data   takes random prompts and layers and calculates the closeness of the words again, word by word, from the output vectors and
       the J-lens; compares the distances and the single numbers in the data files of the page with these values
page   opens the page in Chrome without a window and compares the places of the words on the screen with the data files: words
       move or not, own mix, best three, single numbers, whole sky, tails

Run it with:  <python> -I scripts/p1_sky_moves_test.py data "<folder of the page>" 7B|13B "<cache>" "<J-lens .npy>" [number of prompts]
              <python> -I scripts/p1_sky_moves_test.py page "<folder of the page>" [number of states]
"""
import base64
import functools
import glob
import gzip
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

MODE, FOLDER = sys.argv[1], os.path.abspath(sys.argv[2])
FILES = [f for f in sorted(glob.glob(os.path.join(FOLDER, "sky", "*.json"))) if not re.search("/(vectors|layers)-", f)]
PROMPTS = {n: d for f in FILES for n, d in json.load(open(f, encoding="utf8")).items()}
SIX = [n for n in PROMPTS if os.path.exists(os.path.join(FOLDER, "sky", f"layers-7B-{n}.json"))]


def layers(packed: str, n: int) -> np.ndarray:
    """The whole numbers of all layers from the differences in the file."""
    d = np.frombuffer(gzip.decompress(base64.b64decode(packed)), np.int8).reshape(n, -1)
    return ((np.cumsum(d.astype(np.int64), 0) + 128) % 256 - 128).astype(int)


def parts(q: dict):
    """Places, distances of the random words and best three numbers of every graph; places of the whole sky."""
    n = len(q["layers"])
    a, o, graphs = layers(q["mv"], n), 0, []
    for g in q["geo"]:
        f, s = len(g["f"]), len(g["s"])
        graphs.append((a[:, o:o + 3 * f].reshape(n, f, 3) / 100, a[:, o + 3 * f:o + 3 * f + s] / 100,
                       a[:, o + 3 * f + s:o + 3 * f + s + 3 * (f + s)].reshape(n, f + s, 3) / 400))
        o += 3 * f + s + 3 * (f + s)
    return graphs, a[:, o:].reshape(n, -1, 3) / 100


def data(model: str, cache: str, lens: str, count: int) -> None:
    rng = np.random.default_rng(17)
    words = json.load(open(os.path.join(cache, "words.json"), encoding="utf8"))
    with np.load(os.path.join(cache, "words.npz")) as z:
        number = {words["forms"][str(int(k))]: i for i, k in enumerate(z["ks"])}
        star = [int(np.flatnonzero(z["ks"] == k)[0]) for k in words["stars"][:24]]
        U = z["U"]
    J = np.load(lens, mmap_mode="r")
    names = SIX[:2] + [n for n in rng.permutation(list(PROMPTS)) if PROMPTS[n][model]["geo"] and n not in SIX][:count - 2]
    chosen = sorted(int(x) for x in rng.choice(J.shape[0], 4, replace=False))
    planet, sun, random_word, single, six, graphs = [], [], [], [], [], 0
    cos = lambda a, b: float(a @ b / np.sqrt((a @ a) * (b @ b)))
    for l in chosen:
        back = np.asarray(J[l], np.float32).T                               # from the last layer back to layer l
        for n in names:
            q = PROMPTS[n][model]
            row = [number[w] for w in q["words"][:q["w"]]]
            vec = {i: back @ U[i] for i in {*row, *star}}
            for g, (Y, far, best) in zip(q["geo"], parts(q)[0]):
                graphs += 1
                p, h = vec[row[g["f"][0]]], vec[row[g["f"][1]]]
                for t, w in enumerate(g["f"]):
                    v = vec[row[w]]
                    planet.append(np.linalg.norm(Y[l, t]) - (1 - cos(v, p)))
                    sun.append(np.linalg.norm(Y[l, t] - Y[l, 1]) - (1 - cos(v, h)))
                    single += (best[l, t] - v[g["b"]] / np.linalg.norm(v)).tolist()
                for t, s in enumerate(g["s"]):
                    random_word.append(far[l, t] - min(1.27, 1 - cos(vec[star[s]], p)))      # farther words are drawn at 1.27
            if n in SIX:
                file = json.load(open(os.path.join(FOLDER, "sky", f"layers-{model}-{n}.json")))[0]
                N = layers(file, J.shape[0]).reshape(J.shape[0], -1, 512)[l] / 400
                for t, i in enumerate([*row, *star]):
                    six.append(np.abs(N[t] - vec[i][:512] / np.linalg.norm(vec[i])).max())
    show = lambda x: f"{len(x)} values, largest error {np.abs(x).max():.4f}"
    print(model, "layers", chosen, "|", len(names), "prompts,", graphs, "graphs | distance to the planet:", show(planet), "| to the Sun:", show(sun),
          f"(more than 0.02: {np.mean(np.abs(sun) > .02):.2%}) | random words:", show(random_word), "| best three:", show(single), "| x0 to x511:", show(six))
    good = max(np.abs(planet).max(), np.abs(random_word).max()) < .011 and np.mean(np.abs(sun) > .02) < .01 and max(np.abs(single).max(), max(six)) < .0014
    print("ALL TESTS PASSED" if good else "FAILED")


SCRIPT = """<script>window.ERR=[];addEventListener("error",e=>ERR.push(e.message));addEventListener("unhandledrejection",e=>ERR.push(
String(e.reason)));(async()=>{const nap=t=>new Promise(r=>setTimeout(r,t));while(!document.body.dataset.ready)await nap(30);const o=[];
const spots=s=>[...s.pts.values()].filter(p=>p.k<4).map(p=>[p.id,p.x,p.y,p.z]);for(const [m,n,k,move,mode,dims] of %s){const i=P.findIndex(q=>
q.name===n);$("mv").checked=move;$("mv").onchange();await go(i,k,m);for(const c of cards){c.mode=mode;c.dims=[...dims];paint(c,true)}
if(mode==="mine")for(let t=0;t<200&&cards.some(c=>/loading/.test(c.score.textContent));t++)await nap(30);o.push([cards.map(c=>[spots(c.sky),
c.sky.tails?[...c.sky.tails.values()].map(x=>x.length):null,c.num.hidden]),spots(sky),sky.tails?sky.tails.size:0,[...sky.pts.values()].filter(p=>p.ans).map(p=>p.id),
(()=>{const h=[...document.querySelectorAll("#all th")],d=[...document.querySelector("#all tr[data-l]").children];return h.length===d.length&&
h.every((x,j)=>Math.abs(x.getBoundingClientRect().left-d[j].getBoundingClientRect().left)<2)&&d.every(x=>getComputedStyle(x).display===
"table-cell")})()])}const e=document.createElement(
"pre");e.id="OUT";e.textContent=JSON.stringify({o,err:ERR});document.body.append(e)})()</script></body>"""


def page(count: int) -> None:
    rng = np.random.default_rng(23)
    models = list(next(iter(PROMPTS.values())))
    todo = []
    for i in range(count):
        mode = ["mix", "mix", "best", "mine"][i % 4]
        n = str(rng.choice(SIX if mode == "mine" else list(PROMPTS)))
        m = models[i % len(models)]
        todo.append([m, n, int(rng.integers(len(PROMPTS[n][m]["layers"]))), bool(i % 5), mode, [int(x) for x in rng.integers(0, 512, 3)]])
    text = open(os.path.join(FOLDER, "the-sky-of-one-prompt.html"), encoding="utf8").read()
    open(os.path.join(FOLDER, "test.html"), "w", encoding="utf8").write(text.replace("</body>", SCRIPT % json.dumps(todo)))
    quiet = type("Quiet", (http.server.SimpleHTTPRequestHandler,), {"log_message": lambda *a: None})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(quiet, directory=FOLDER))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    out = subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu",
                          f"--user-data-dir={tempfile.mkdtemp()}", "--window-size=1300,1000", "--virtual-time-budget=60000", "--dump-dom",
                          f"http://127.0.0.1:{server.server_port}/test.html#still=1"], capture_output=True, text=True, timeout=57).stdout
    os.replace(os.path.join(FOLDER, "test.html"), os.path.join(tempfile.mkdtemp(), "test.html"))
    r = json.loads(html.unescape(re.search(r'<pre id="OUT">(.*?)</pre>', out, re.S).group(1)))
    places = wrong = tables = rings = 0
    clip = lambda x: np.clip(x, -1.35, 1.35)
    for (m, n, l, move, mode, dims), (cards, whole, tails, green, table) in zip(todo, r["o"]):
        q = PROMPTS[n][m]
        tables += not table                                              # the columns of the table stand below their titles
        shown = {x[0] for x in whole} - {0}
        rings += set(green) != {w for w in shown if q["words"][w] in {a.lower() for a in q["an"]}}
        graphs, sky = parts(q)
        for g, (Y, far, best), (spots, way, hidden) in zip(q["geo"], graphs, cards):
            f, s = g["f"], g["s"]
            if mode == "mix":
                if move:
                    X = Y[l] * min(1, .57 / np.linalg.norm(Y, axis=2).max())
                else:
                    X = np.array(g["y"])[:len(f)] * min(1, .57 / np.linalg.norm(np.array(g["y"])[:len(f)], axis=1).max())
            else:
                if move and mode == "best":
                    V = best * 400
                elif move:
                    file = json.load(open(os.path.join(FOLDER, "sky", f"layers-{m}-{n}.json")))[0]
                    N = layers(file, len(Y)).reshape(len(Y), -1, 512)
                    V = N[:, [*f, *(q["w"] + x for x in s)]][:, :, dims]
                elif mode == "best":
                    V = np.array(g["bv"])[None]
                else:
                    continue                                             # single numbers without movement: the test of the old page
                D = V - V[:, :1]
                if move:
                    v = np.sort(np.abs(D[:, 1:]).reshape(-1, 3), 0)
                    X = D[l] / np.maximum(v[int(.9 * len(v))], .5) * .62
                else:
                    k = [t for t, w in enumerate(f) if w in {x[0] for x in spots}] + list(range(len(f), len(f) + len(s)))
                    v = np.sort(np.abs(D[0, k[1:]]), 0)
                    X = D[0] / np.maximum(v[int(.9 * (len(k) - 2))], .5) * .62
            want = {w: clip(X[t]) for t, w in enumerate(f)}
            for w, *x in spots:
                places += 1
                wrong += np.abs(np.array(x) - want[w]).max() > 1e-6
            wrong += (way is None) == move or (move and any(x != min(l, 5 if mode == "mix" else 2) for x in way)) or hidden == (move and mode != "mix")
        fixed, named = {x[0]: x[1:4] for x in q["n"]}, [x[0] for x in q["n"] if x[4] < 4]
        for w, *x in whole:
            places += 1
            wrong += np.abs(np.array(x) - (sky[l][named.index(w)] if move else fixed[w])).max() > 1e-6
    print(len(todo), "states,", places, "places on the screen,", int(wrong), "different | tables with a wrong layout:", tables, "| wrong green rings:", rings, "| errors of the page:", r["err"],
          "ALL TESTS PASSED" if not (wrong or tables or rings or r["err"]) else "FAILED")


if __name__ == "__main__":
    data(*sys.argv[3:6], int(sys.argv[6]) if len(sys.argv) > 6 else 12) if MODE == "data" else page(int(sys.argv[3]) if len(sys.argv) > 3 else 60)

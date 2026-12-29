"""
Paper 1: second calculation of the three rings (Sun, planets, moons), first third of the layers, with plain sets and loops and without any function of the first program. 27 Dec 2026.
Run it with:  <python> -I scripts/p1_three_rings_second.py 7B|13B        Compares with figures/p1-three-rings-<model>.json
"""
import json, os, re, sys
import numpy as np
from tokenizers import Tokenizer
m = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); X = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; z = dict(np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz"))); form = [str(f) for f in z["forms"]]; known = set(form); third = {32: 11, 40: 13}[int(z["n_layers"])]
near = {form[i]: {form[k] for k in z["near20"][i, :10] if k >= 0} for i in range(len(form)) if z["near20"][i, 0] >= 0}; let = lambda s: "".join(c for c in s.lower() if "a" <= c <= "z"); rows = []
for i in range(len(z["name"])):
    if z["cond"][i] != 0 or z["ok"][i] != 1: continue
    x = X[str(z["name"][i])]; sun = let(x["hidden"]); a, b = z["offsets"][i], z["offsets"][i + 1]; out = set()
    for w in re.findall("[a-z]+", x["sentences"][0].lower()): out |= {w, w + "s", w.rstrip("s")}
    begin = {p[:4] for p in (tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]) if p.isalpha() and p in known}; allowed = lambda w: w == sun or (w not in out and w[:4] not in begin)
    shown = {form[w] for w in np.unique(z["top"][a:b, :third, :10]) if w >= 0}; shown = {w for w in shown if allowed(w)}; ring1 = set().union(*(near.get(w, set()) for w in shown if w[:4] != sun[:4])); ring1 = {w for w in ring1 if allowed(w)}; ring2 = set().union(*(near.get(w, set()) for w in ring1 if w[:4] != sun[:4])); ring2 = {w for w in ring2 if allowed(w)}
    rows.append((x["family"], sun, shown, shown | ring1, shown | ring1 | ring2))
S = json.load(open(os.path.join(P1, "figures", f"p1-three-rings-{m}.json")))["first third"]; good = True
for k, n in ((2, "Sun itself"), (3, "Sun or planets"), (4, "Sun, planets or moons")):
    h = 100 * sum(r[1] in r[k] for r in rows) / len(rows); c = []
    for r in rows:
        o = [q[1] for q in rows if q[0] == r[0] and q[1] != r[1]]
        if o: c.append(sum(w in r[k] for w in o) / len(o))
    c = 100 * sum(c) / len(c); e = max(abs(h - S[n]["hidden"][0]), abs(c - S[n]["control"][0])); good &= e < .06; print(f"{m} {n:24s} Sun {h:5.1f}  control words {c:5.1f}  | first program {S[n]['hidden'][0]} {S[n]['control'][0]}  {'equal' if e < .06 else 'DIFFERENT'}")
print("ALL EQUAL" if good else "NOT EQUAL")

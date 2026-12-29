"""
Paper 1 (27 Dec 2026, description, after the run): where in the sentence does the hidden word appear in the early layers? Share of the prompts completed correctly in which the word itself is in the J-lens top 10 at this token in the first half of the layers, by the position relative to the name.
Positions: -8 ... -1 before the name (the start mark, "Fact" and ":" are left out), name (any piece of it), +1, +2 ... after it. Control words: the mean over the hidden words of the other correct prompts of the same topic, as in the paper. A position is given only with at least 50 prompts.
Run it with:  <python> -I scripts/p1_position_curve.py       Writes figures/p1-position-curve.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; dec = lambda k: memo.setdefault(k, tk.decode([k])); items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); O = {}
for m in ("7B", "13B"):
    z = {k: v for k, v in np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")).items()}; half = int(z["n_layers"]) // 2; forms = [str(f) for f in z["forms"]]; num = {f: i for i, f in enumerate(forms)}; stem = np.array([f[:4] for f in forms]); row = {(str(a), int(c)): i for i, (a, c) in enumerate(zip(z["name"], z["cond"]))}; R = [x for x in items if (x["name"], 0) in row and z["ok"][row[(x["name"], 0)]] == 1]; H = np.array([num[an.plain(x["hidden"])] for x in R]); T = np.array([x["family"] for x in R]); acc = {}; first = None
    for i, x in enumerate(R):
        r = row[(x["name"], 0)]; a, b = z["offsets"][r], z["offsets"][r + 1]; L = z["top"][a:b, :half, :10]; cue = x["cue_tokens"][0]; s, e = min(cue), max(cue); toks = [dec(int(t)) for t in z["token_ids"][a:b]]; skip = next((k for k, t in enumerate(toks) if t.strip() == ":"), -1) + 1; ban = {num[v] for q in re.findall(r"[a-z]+", x["sentences"][0].lower()) for v in (q, q + "s", q.rstrip("s")) if v in num}; first = first or (toks, s, e, skip)
        ctl = [int(k) for k in H[(T == T[i]) & (H != H[i])] if int(k) not in ban]; pos = {}
        for t in range(skip, b - a): pos.setdefault(t - s if t < s else "name" if t <= e else t - e, []).append(t)
        for p, ts in pos.items():
            w = set(np.unique(L[ts]).tolist()); acc.setdefault(p, []).append((int(H[i]) in w, np.mean([k in w for k in ctl]) if ctl else np.nan, T[i]))
    rows = []
    for p in [*range(-8, 0), "name", *range(1, 7)]:
        v = acc.get(p, [])
        if len(v) >= 50: q = np.array([q[:2] for q in v], float); t = np.array([q[2] for q in v]); c = ~np.isnan(q[:, 1]); rows.append(dict(position=p if p == "name" else int(p), n=len(v), hidden=an.interval(q[:, 0], t, 95), control=an.interval(q[c, 1], t[c], 95)))
    O[m] = dict(n=len(R), rows=rows); print(m, len(R), "example of tokens:", first); [print("  ", str(r["position"]).rjust(5), "n", r["n"], "hidden", r["hidden"], "control", r["control"]) for r in rows]
json.dump(O, open(os.path.join(P1, "figures", "p1-position-curve.json"), "w"), indent=1)

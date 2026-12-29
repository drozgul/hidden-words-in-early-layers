"""
Paper 1, for version 6.35 (28 Dec 2026): in which layers do the tokens after the cue show the hidden word? Share of the correctly completed prompts in which it is among the first ten words at any token after the cue, layer by layer; the same for the last token.
Run it with:  <python> -I scripts/p1_after_the_cue.py       Writes figures/p1-after-the-cue.json
"""
import json, os
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IT = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; O = {}
for m in ("7B", "13B"):
    z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); off, place, name = z["offsets"], z["place"], z["name"].astype(str); I = np.flatnonzero((z["cond"] == 0) & (z["ok"] == 1)); A = [(place[off[i] + max(IT[name[i]]["cue_tokens"][0]) + 1:off[i + 1]] <= 10).any(0) for i in I]; B = [place[off[i + 1] - 1] <= 10 for i in I]; a, b = (100 * np.mean(v, 0) for v in (A, B)); f = lambda v, k: next(int(l) for l in range(len(v)) if v[l] >= k)
    O[m] = dict(n=len(I), after=[round(float(v), 1) for v in a], last=[round(float(v), 1) for v in b], first_layer_with_1_percent=[f(a, 1), f(b, 1)], first_layer_with_10_percent=[f(a, 10), f(b, 10)], before_that=round(float(a[:f(a, 1)].max()), 2)); print(m, {k: v for k, v in O[m].items() if k not in ("after", "last")}, "after the cue, layers 14 to 24:", O[m]["after"][14:25])
json.dump(O, open(os.path.join(P1, "figures", "p1-after-the-cue.json"), "w"), indent=1)

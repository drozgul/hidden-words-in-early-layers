"""
Paper 1 (27 Dec 2026, exploratory; idea of the author: search around the words without meaning): lists at the name (last piece, layers 6 to 10 of the 7B model and 7 to 12 of the 13B model, 60 prompts) in which ALL ten words have no meaning in the eyes of both judges. How often does the region behind them (places 11 to 40) contain a related word (score 45 or more), and the hidden word? Expected value from the control words as in p1_related_0_100_analyze.py. CIs: bootstrap over topics.
Run it with:  <python> -I scripts/p1_related_empty.py        Writes figures/p1-related-empty.json
"""
import json, os
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = json.load(open(os.path.join(P1, "results", "words at the name 0 to 100", "scores.json"), encoding="utf8")); C = json.load(open(os.path.join(P1, "figures", "p1-related-0-100.json"))); T = np.array([r["topic"] for r in R]); U = sorted(set(T)); Wt = np.random.default_rng(20261227).multinomial(len(U), np.ones(len(U)) / len(U), 10000); pc = C["control words related"][0]; rel = lambda w: w[4] != "prompt" and w[3] is not None and w[3] >= 45; O = {}
def ci(a, b): A, B = (np.array([np.sum(np.array(v)[T == u]) for u in U], float) for v in (a, b)); s = (Wt @ A) / np.maximum(Wt @ B, 1e-9); return [round(100 * float(v), 1) for v in (A.sum() / B.sum(), *np.percentile(s, [2.5, 97.5]))]
for m, E in (("7B", range(6, 11)), ("13B", range(7, 13))):
    n, y, h, x, ex, p_ = [], [], [], [], [], []
    for r in R:
        q = r["models"][m]; e = [l for l in E if all(w[3] is None for w in q["name"][l])]; per = [q["periphery"][str(l)] for l in e]; n.append(len(e)); y.append(sum(any(rel(w) for w in p) for p in per)); h.append(sum(any(w[4] == "Sun" for w in p) for p in per)); x.append(sum(1 - (1 - pc) ** sum(w[4] != "prompt" and w[0] in r["by word"] for w in p) for p in per)); p_.append(bool(e)); b = {}
        for p in per:
            for w in p:
                if rel(w): b.setdefault(w[1].lower(), (w[1], w[3]))
        if b: ex.append((r["cue"], r["hidden"], sorted(b.values(), key=lambda v: -v[1])[:6]))
    O[m] = dict(layers=[E[0], E[-1]], lists=len(R) * len(E), empty=int(sum(n)), prompts=int(sum(p_)), related=ci(y, n), hidden=ci(h, n), expected=round(100 * sum(x) / sum(n), 1), examples=ex); print(m, {k: v for k, v in O[m].items() if k != "examples"}); [print("   ", c, ">", g, b) for c, g, b in ex]
json.dump(O, open(os.path.join(P1, "figures", "p1-related-empty.json"), "w"), indent=1, ensure_ascii=False)

"""
Paper 1 (27 Dec 2026): second calculation of the location analysis, written separately (plain Python sets, own loops, no code of p1_location.py), and one more question: what is gained in the early layers when the rim (first 20 or first 40 words) is searched, too, at every token of the prompt?
Run it with:  <python> -I scripts/p1_location_second.py 7B|13B
"""
import json, os, re, statistics as st, sys, types
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); q = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); off, ok, cond, name, top, place, ids = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "place", "token_ids")); W = [str(w) for w in q["forms"]]; nb = [None if r[0] < 0 else [W[k] for k in r[:10]] for r in q["near20"]]; near = {w: set(n) for w, n in zip(W, nb) if n}; known = set(W); N = int(q["n_layers"]); D = json.load(open(os.path.join(P1, "figures", f"p1-location-{M}.json")))
facts = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; P = []
for i in range(len(name)):
    if cond[i] == 0 and ok[i] == 1:
        x = facts[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); s = x["sentences"][0].lower(); hid = an.plain(x["hidden"]); pr = set()
        for w in re.findall("[a-z]+", s): pr |= {v for v in (w, w + "s", w.rstrip("s")) if v in known}
        roots = {tk.decode([int(t)]).strip().lower()[:4] for t in ids[a:b] if tk.decode([int(t)]).strip().lower().isalpha() and tk.decode([int(t)]).strip().lower() in known}; P.append((x["family"], hid, pr, roots, a, b, a + max(x["cue_tokens"][0])))
worst = 0
for where, col in (("name", 6), ("last", None)):
    for l in (3, 6, 8, 10, 18, 22, 25, N - 2):
        pos = [p[6] if col else p[5] - 1 for p in P]; pl = [int(place[t, l]) for t in pos]; e = D["where"][where][l]; med = int(st.median(pl)); cen = round(100 * sum(v <= 10 for v in pl) / len(pl), 1); rim = round(100 * sum(10 < v <= 40 for v in pl) / len(pl), 1); assert abs(med - e["median_place"]) <= 1 and cen == e["center"][0] and rim == e["rim"][0], (where, l, med, cen, rim, e)
        cnt = np.zeros((2, 5))
        for (fam, hid, pr, roots, a, b, t_), t in zip(P, pos):
            bad = lambda w: w != hid and (w in pr or w[:4] in roots); step = lambda w: w in near and not bad(w) and w[:4] != hid[:4]; planet = lambda w: step(w) and hid in near[w]
            for r_, k in enumerate(top[t, l]):
                w = W[k] if k >= 0 else None; c = 4 if w is None else 0 if w == hid else 4 if not step(w) else 1 if planet(w) else 2 if any(planet(y) for y in near[w]) else 3; cnt[int(r_ >= 10), c] += 1
        cnt /= len(P); d = np.abs(cnt - np.array([e["kinds"]["center"], e["kinds"]["rim"]])).max(); worst = max(worst, d); assert d < 0.0011, (where, l, cnt.round(3), e["kinds"])
print(f"{M}: second calculation agrees, {len(P)} prompts, 16 places checked, largest difference {worst:.4f}")
T = np.array([p[0] for p in P]); num = {w: i for i, w in enumerate(W)}
for lab, k in (("first third", round(N / 3)), ("first half", N // 2)):
    for cut in (10, 20, 40):
        h, c = [], []
        for i, (fam, hid, pr, roots, a, b, t_) in enumerate(P):
            S = {W[v] for v in np.unique(top[a:b, :k, :cut]) if v >= 0}; h.append(hid in S); C = [p[1] for p in P if p[0] == fam and p[1] != hid]                                                                                     # as in the frozen analysis: one control word for every other correct fact of the topic, a word of two facts counts twice
            c.append(np.mean([v in S and v not in pr and v[:4] not in roots for v in C]) if C else np.nan)
        h, c = np.array(h, float), np.array(c); g = ~np.isnan(c)
        if cut == 10: F = json.load(open(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}-tests.json")))["main"][f"{lab.split()[1]}, itself"]; assert an.interval(h, T, 95)[0] == F["hidden"][0] and an.interval(c[g], T[g], 95)[0] == F["control"][0], (an.interval(c[g], T[g], 95), F)
        print(f"   {lab}, every token, first {cut:2d} words: Sun {an.interval(h, T, 95)}, control words {an.interval(c[g], T[g], 95)}, difference {an.interval(h[g] - c[g], T[g], 99)}")

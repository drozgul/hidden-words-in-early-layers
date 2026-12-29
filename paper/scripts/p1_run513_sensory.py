"""
Paper 1, run 5.13 (28 Dec 2026, after the run, exploratory; decision of the author): the region search in the sensory layers (0 to 21 in the 7B, 0 to 24 in the 13B; measured in run 5.12) instead of the first third. The planned tests stay in p1_run513_analyze.py. Same rules, same prompts, same intervals.
Run it with:  <python> -I scripts/p1_run513_sensory.py       Writes figures/p1-run513-sensory.json
"""
import json, os, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); q = types.ModuleType("q"); q.__file__ = os.path.join(P1, "scripts", "p1_run513_analyze.py"); exec(compile(open(q.__file__, encoding="utf8").read(), "q", "exec"), q.__dict__); items = q.an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); LG = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); O = {}
for m in ("7B", "13B"):
    a_, b_ = (int(v) for v in LG[m]["sensory"]); S = slice(a_, b_ + 1); run = q.Run(os.path.join(P1, "results", "run 5.13", f"p1-run513-{m}.npz")); z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); good = {str(n) for n, c, k in zip(z["name"], z["cond"], z["ok"]) if c == 0 and k == 1}; D = q.facts(run, [x for x in items if m == "13B" or x["set"] != "old59"], good); t = np.array([d["topic"] for d in D]); others = [[e for e in D if e["topic"] == d["topic"] and e["h"] != d["h"]] for d in D]; G, R = {}, dict(layers=[a_, b_], n=len(D), regions={})
    for area in ("cue", "every"):
        best = [d[area][S].min(0) for d in D]
        for K in q.KS: v = np.array([(b[d["at"][d["h"]]] <= K, np.mean([b[d["at"][e["h"]]] <= K for e in o]) if o else np.nan) for d, o, b in zip(D, others, best)], float); G[area, K] = v[:, 0] - v[:, 1]; R["regions"][f"{area} {K}"] = dict(hidden=q.interval(v[:, 0], t), control=q.interval(v[:, 1], t), difference=q.interval(v[:, 0] - v[:, 1], t))
        for K, L in ((40, 10), (100, 10), (100, 40)): R[f"gain {area}, {K} instead of {L} words"] = q.interval(G[area, K] - G[area, L], t)
    e = dict(hidden_first=0, answer_first=0, same=0, only_hidden=0, only_answer=0, neither=0); w, tw = [], []
    for d in D:
        if not d["a"]: continue
        fh, fa = (int(np.flatnonzero(v <= 100)[0]) if (v <= 100).any() else 99 for v in (d["cue"][S][:, d["at"][d["h"]]], d["cue"][S][:, [d["at"][k] for k in d["a"]]].min(1))); e["neither" if fh == fa == 99 else "only_hidden" if fa == 99 else "only_answer" if fh == 99 else "same" if fh == fa else "hidden_first" if fh < fa else "answer_first"] += 1
        if fh != fa: w.append(fh < fa); tw.append(d["topic"])
    R["order (first 100 words, cue)"] = dict(entry=e, n=len(w), hidden_first=q.interval(w, tw)); O[m] = R; print(f"\n{m}: sensory layers {a_} to {b_}, {len(D)} prompts")
    for area in ("cue", "every"): print("  ", area, "| hidden / control = difference:", "; ".join(f"{K}: {R['regions'][f'{area} {K}']['hidden'][0]}/{R['regions'][f'{area} {K}']['control'][0]}={R['regions'][f'{area} {K}']['difference'][0]}" for K in q.KS[:10]))
    [print("  ", k, v) for k, v in R.items() if k.startswith(("gain", "order"))]
json.dump(O, open(os.path.join(P1, "figures", "p1-run513-sensory.json"), "w"), indent=1)

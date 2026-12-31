"""
Paper 1 (30 December 2026), asked by a reviewer (Claude Fable 5.2): at the last token, the hidden word can also be a likely, but wrong, output. Does this explain why it is shown there more often when the question needs it (test 4)?
Likely output = among the first ten words in the last layer of the lens at the last token (the same rule as for the cue in section 28 of the supplement). Second half of the layers, as in test 4. Exploratory.
Run it with:  <python> -I scripts/p1_last_token_output.py          Writes: figures/p1-last-token-output.json
"""
import importlib.util, json, os
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = next(p for p in (os.path.join(os.path.dirname(P1), n) for n in ("Exp #5 - J-lens tool", "first-experiment")) if os.path.isdir(p))
sp = importlib.util.spec_from_file_location("an", os.path.join(E, "scripts", "exp5_run59_analyze.py")); an = importlib.util.module_from_spec(sp); sp.loader.exec_module(an); I = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; O = {}
ci = lambda d, t, seed=1: [round(float(x), 1) for x in an.interval(np.asarray(d, float), list(t), seed, level=95)]
for m in ("7B", "13B"):
    z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); name, cond, ok, off, place, n = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["place"], int(z["n_layers"]); row = {(a, int(c)): i for i, (a, c) in enumerate(zip(name, cond))}; R = []
    for i in range(len(name)):
        if cond[i] != 0 or ok[i] != 1 or (m == "7B" and I[name[i]]["set"] != "new"): continue
        j = row[(name[i], 1)]; a, b = place[off[i + 1] - 1], place[off[j + 1] - 1]; R.append((I[name[i]]["family"], (a[n // 2:] <= 10).any(), (b[n // 2:] <= 10).any(), a[-1] <= 10, b[-1] <= 10))
    t = np.array([r[0] for r in R]); s1, s2, o1, o2 = (np.array([r[k] for r in R], float) for k in (1, 2, 3, 4)); q = (o1 == 0) & (o2 == 0); p = lambda v: round(100 * float(v.mean()), 1)
    O[m] = {"n": len(R), "shown at the last token (needed, not needed)": [p(s1), p(s2)], "likely output there (needed, not needed)": [p(o1), p(o2)], "likely output in neither prompt": {"n": int(q.sum()), "shown (needed, not needed)": [p(s1[q]), p(s2[q])], "difference, 95% CI": ci(s1[q] - s2[q], t[q])}, "not a likely output of the first prompt": {"n": int((o1 == 0).sum()), "shown": p(s1[o1 == 0])}}; print(m, json.dumps(O[m]))
json.dump(O, open(os.path.join(P1, "figures", "p1-last-token-output.json"), "w"), indent=1)

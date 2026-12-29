"""
Paper 1, for version 6.35 (28 Dec 2026): paired differences in the sensory layers (and in the first third, as a check with Table S5): every token minus last token, cue minus last token, cue minus all tokens before the cue.
Run it with:  <python> -I scripts/p1_sensory_last.py       Writes figures/p1-sensory-last.json
"""
import json, os, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); IT = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; LG = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); O = {}
for m in ("7B", "13B"):
    z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); off, place, name = z["offsets"], z["place"], z["name"].astype(str); I = np.flatnonzero((z["cond"] == 0) & (z["ok"] == 1)); T = np.array([IT[name[i]]["family"] for i in I]); N = int(z["n_layers"]); O[m] = dict(n=len(I))
    for lab, k in (("first third", round(N / 3)), ("sensory", int(LG[m]["sensory"][1]) + 1)):
        V = []
        for i in I: p = place[off[i]:off[i + 1], :k] <= 10; c = IT[name[i]]["cue_tokens"][0]; V.append((p.any(), p[c].any(), p[-1].any(), p[:min(c)].any()))
        V = np.array(V, float); iv = lambda v, l=99: an.interval(v, T, l); O[m][lab] = dict(counts=dict(every=int(V[:, 0].sum()), cue=int(V[:, 1].sum()), last=int(V[:, 2].sum()), before=int(V[:, 3].sum())), **{"every minus last, 99%": iv(V[:, 0] - V[:, 2]), "cue minus last, 99%": iv(V[:, 1] - V[:, 2]), "cue minus before, 99%": iv(V[:, 1] - V[:, 3])}); print(m, lab, O[m][lab])
json.dump(O, open(os.path.join(P1, "figures", "p1-sensory-last.json"), "w"), indent=1)

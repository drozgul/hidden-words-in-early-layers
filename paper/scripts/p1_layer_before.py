"""
Paper 1 (28 Dec 2026, exploratory; idea of the author: in layer 5 of the 13B model, Lisbon and Portugal are not among the first ten words, but in layer 6 they are; are they already near in layer 5?). Where does the hidden word stand in the layers just BEFORE it is shown for the first time (first ten words) at the cue? All correctly completed prompts that need the hidden word (7B: 220 new prompts; 13B: 433 prompts of both experiments); place = best place over the tokens of the cue in the full list of about 100,000 words.
Comparison: the places of the hidden words of the other prompts are not saved in the full list, only the first 40 words. For the share "among the first 40 words" the control words of the same topic are counted in the same layer.
Run it with:  <python> -I scripts/p1_layer_before.py       Writes figures/p1-layer-before.json
"""
import json, os, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IT = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); O = {}
for m in ("7B", "13B"):
    z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); F = z["forms"].astype(str); num = {w: k for k, w in enumerate(F)}; off, half = z["offsets"], {"7B": 16, "13B": 20}[m]; place, top = z["place"], z["top"]; J = [i for i in np.flatnonzero((z["cond"] == 0) & (z["ok"] == 1))]; fam = {}; 
    for i in J: x = IT[str(z["name"][i])]; fam.setdefault(x["family"], set()).add(num[an.plain(x["hidden"])])
    D, never, C = {d: [] for d in (1, 2, 3, 4)}, 0, {d: [] for d in (1, 2, 3)}; first = []; ROWS = []
    for i in J:
        x = IT[str(z["name"][i])]; q = [off[i] + t for t in x["cue_tokens"][0]]; B = place[q].min(0); s = np.flatnonzero(B[:half] <= 10)
        if not len(s): never += 1; continue
        f = int(s[0]); first.append(f); h = num[an.plain(x["hidden"])]; text = x["sentences"][0].lower(); ctl = [k for k in fam[x["family"]] if k != h and F[k] not in text]
        for d in D:
            if f - d >= 0:
                D[d].append(int(B[f - d]))
                if d in C and ctl: S = {int(k) for k in top[q, f - d].ravel()}; C[d].append(np.mean([k in S for k in ctl]))
                if d == 1: ROWS.append((x['family'], B[f - 1] <= 40, float(np.mean([k in {int(q_) for q_ in top[q, f - 1].ravel()} for k in ctl])) if ctl else np.nan))
    O[m] = dict(n=len(J), shown=len(first), first_median=float(np.median(first)), before={d: dict(n=len(v), median=float(np.median(v)), quarter=[float(np.percentile(v, 25)), float(np.percentile(v, 75))], **{f"within {w}": round(100 * float(np.mean(np.array(v) <= w)), 1) for w in (40, 100, 1000)}) for d, v in D.items()}, control_40={d: round(100 * float(np.mean(v)), 2) for d, v in C.items()})
    fa = np.array([r[0] for r in ROWS]); U = sorted(set(fa)); Wt = np.random.default_rng(20261228).multinomial(len(U), np.ones(len(U)) / len(U), 10000)          # 95% CI: resamples of the topics, as in the other analyses
    def ci(j): v = np.array([r[j] for r in ROWS], float); g = ~np.isnan(v); num_, den = (np.array([w[(fa == u) & g].sum() for u in U], float) for w in (np.nan_to_num(v), np.ones(len(v)))); bs = (Wt @ num_) / np.maximum(Wt @ den, 1e-9); return [round(100 * float(q_), 1) for q_ in (num_.sum() / den.sum(), *np.percentile(bs, [2.5, 97.5]))]
    O[m]["one layer before, first 40"] = dict(hidden=ci(1), control=ci(2), n=len(ROWS), topics=len(U)); print(m, json.dumps(O[m], indent=0).replace("\n", " "))
json.dump(O, open(os.path.join(P1, "figures", "p1-layer-before.json"), "w"), indent=1)

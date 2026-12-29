"""
Paper 1 (27 Dec 2026, exploratory; question of the author): layers 0, 1 and 2 one by one, and the first third: how often is the target word shown, a planet, and both together (first ten words, every token)? With control words (rule of the paper). Correctly completed first prompts.
Run it with:  <python> -I scripts/p1_first_three_layers.py       Writes figures/p1-first-three-layers.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; O = {}
for M in ("7B", "13B"):
    q = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); off, ok, cond, name, top, ids = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "token_ids")); W = [str(w) for w in q["forms"]]; num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); NN = q["near20"][:, :10]; on = NN[:, 0] >= 0; third = round(int(q["n_layers"]) / 3); P = []
    for i in range(len(name)):
        if cond[i] == 0 and ok[i] == 1 and str(name[i]) in items:
            x = items[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; words = {v for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num}; roots = {w[:4] for w in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if w.isalpha() and w in num}; ban = np.isin(stem, list(roots)); ban[[num[v] for v in words]] = True; ban[h] = False; P.append((x["family"], h, a, b, ban, x["cue"].strip(), x["hidden"].strip()))
    T = np.array([p[0] for p in P]); H = np.array([p[1] for p in P]); O[M] = dict(n=len(P)); ex = []
    for lab, ls in (("layer 0", [0]), ("layer 1", [1]), ("layer 2", [2]), ("layers 0 to 2", [0, 1, 2]), (f"first third (0 to {third - 1})", list(range(third)))):
        Q = np.full((len(P), 2, 3), np.nan)
        for i, (t, h, a, b, ban, c, hw) in enumerate(P):
            m = np.unique(top[a:b][:, ls, :10]); m = m[m >= 0]; m = m[~ban[m]]; S = np.zeros(len(W), bool); S[m] = True; m1 = m[on[m] & (stem[m] != stem[h])]; y = np.zeros(len(W), bool); z = NN[m1].ravel(); y[z[z >= 0]] = True; y &= ~ban; Q[i, 0] = [S[h], y[h], S[h] and y[h]]; k = H[(T == t) & (H != h)]
            if len(k): Q[i, 1] = [S[k].mean(), y[k].mean(), (S[k] & y[k]).mean()]
            if lab == "layers 0 to 2" and S[h] and y[h]: ex.append(f"{c} > {hw} with " + ", ".join(W[w] for w in m1 if h in NN[w]))
        g = ~np.isnan(Q[:, 1, 0]); O[M][lab] = {n: dict(target=an.interval(Q[:, 0, j], T, 95), control=an.interval(Q[g, 1, j], T[g], 95)) for j, n in enumerate(("target word", "planet", "both"))}; print(f"{M} {lab:24s} " + " | ".join(f"{n}: {v['target'][0]:.1f}% (control {v['control'][0]:.1f}%)" for n, v in O[M][lab].items()))
    O[M]["examples, layers 0 to 2, both"] = ex; print("   both in layers 0 to 2:", len(ex), "prompts:", "; ".join(ex[:14]))
json.dump(O, open(os.path.join(P1, "figures", "p1-first-three-layers.json"), "w"), indent=1, ensure_ascii=False)

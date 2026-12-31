"""
Paper 1 (30 December 2026; wish of the author: check every layer): the landmark analysis of p1_landmark.py at EVERY landmark layer of the first half, and the rows "follows" of Table S10 with one rule for all values (no prompt is left out).
At landmark layer m only the prompts count in which the hidden word has not been shown yet. Two groups: a planet has been shown by layer m, or not. Outcome: the hidden word is shown by the end of the first half of the layers. 95% CIs: bootstrap over topics (10,000 draws).
Run it with:  <python> -I scripts/p1_landmark_every_layer.py          Writes: figures/p1-landmark-every-layer.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; dec = lambda k: memo.setdefault(k, tk.decode([k])); ITEMS = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); O = {}
for label, f in (("7B", "run 5.10/7B"), ("13B", "run 5.10/13B"), ("7B, first experiment", "run 5.9 with the program of run 5.10")):
    m_ = label.split(",")[0]; z = np.load(os.path.join(P1, "results", f, f"p1-run510-{m_}.npz")); z = {k: z[k] for k in ("n_layers", "forms", "near20", "name", "cond", "ok", "offsets", "top", "token_ids")}; n = int(z["n_layers"]); half = n // 2; sens = {"7B": 21, "13B": 24}[m_]; forms = [str(f) for f in z["forms"]]; num = {f: i for i, f in enumerate(forms)}; stem = np.array([f[:4] for f in forms]); NN = z["near20"][:, :10]; row = {(str(a), int(c)): i for i, (a, c) in enumerate(zip(z["name"], z["cond"]))}; F = []
    for x in ITEMS:
        i = row.get((x["name"], 0))
        if i is None or z["ok"][i] != 1: continue
        a, b = z["offsets"][i], z["offsets"][i + 1]; L = z["top"][a:b, :, :10]; h = num[an.plain(x["hidden"])]; no = np.zeros(len(forms), bool); no[[num[v] for q in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()) for v in (q, q + "s", q.rstrip("s")) if v in num]] = True; pc = {dec(int(t)).strip().lower() for t in z["token_ids"][a:b]}; no |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]) | (stem == stem[h]); planet = (NN == h).any(1) & ~no; sun = pl = 99
        for l in range(n - 1):
            w = np.unique(L[:, l]); w = w[w >= 0]
            if sun == 99 and h in w: sun = l
            if pl == 99 and planet[w].any(): pl = l
        F.append((x["family"], sun, pl))
    T, S, P = np.array([f[0] for f in F]), np.array([f[1] for f in F]), np.array([f[2] for f in F]); u = np.unique(T); draws = np.random.default_rng(510).multinomial(len(u), np.ones(len(u)) / len(u), 10000); R = {"n": len(F)}
    if "," not in label:
        for m in range(half - 1):
            late, g, s = S > m, P <= m, S <= half - 1; c = lambda v: np.array([v[T == t].sum() for t in u]); a1, n1, a0, n0 = (draws @ c(v) for v in (late & g & s, late & g, late & ~g & s, late & ~g))
            with np.errstate(all="ignore"): D = 100 * (a1 / n1 - a0 / n0)
            k1, k0 = int((late & g).sum()), int((late & ~g).sum()); p1, p0 = (100 * s[v].mean() if v.any() else np.nan for v in (late & g, late & ~g)); R[f"landmark {m}"] = dict(planet=[round(p1, 1), k1], none=[round(p0, 1), k0], difference=[round(float(q), 1) for q in (p1 - p0, *np.nanpercentile(D, [2.5, 97.5]))])
    for lab, last in (("sensory", sens), ("first half", half - 1)):
        s, p = np.where(S <= last, S, 99), np.where(P <= last, P, 99); a, b = p < s, s < p; R[f"{lab}: planet first or only, the hidden word follows"] = f"{int((a & (s < 99)).sum())} of {int(a.sum())} = {100 * (s[a] < 99).mean():.1f}%"; R[f"{lab}: hidden word first or only, a planet follows"] = f"{int((b & (p < 99)).sum())} of {int(b.sum())} = {100 * (p[b] < 99).mean():.1f}%"
    O[label] = R; print("\n" + label); [print("  ", k, v) for k, v in R.items()]
json.dump(O, open(os.path.join(P1, "figures", "p1-landmark-every-layer.json"), "w"), indent=1)

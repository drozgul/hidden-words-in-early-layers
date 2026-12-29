"""
Paper 1 (27 Dec 2026, exploratory; idea of the author): lists of the J-lens in which NONE of the first ten words has a meaning ("empty lists"). Does the region behind them (places 11 to 40) contain the Sun, a planet or a moon?
Empty list: none of the ten words is a word of the map of 29,479 words (only pieces of words, signs, grammatical words outside the map) or a word that does not stand in the prompt. First third of the layers, every token, correctly completed first prompts. Control: the same count with the control words as the target (rule of the paper).
Run it with:  <python> -I scripts/p1_empty_lists.py        Writes figures/p1-empty-lists.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; O = {}; GR = ("before the name", "name, first pieces", "name, last piece", "after the name", "last token")
for M in ("7B", "13B"):
    q = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); off, ok, cond, name, top, ids = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "token_ids")); W = [str(w) for w in q["forms"]]; num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); NN = q["near20"][:, :10]; on = NN[:, 0] >= 0; K = round(int(q["n_layers"]) / 3); P = []
    for i in range(len(name)):
        if cond[i] == 0 and ok[i] == 1 and str(name[i]) in items:
            x = items[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; words = {v for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num}; roots = {w[:4] for w in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if w.isalpha() and w in num}; ban = np.isin(stem, list(roots)); ban[[num[v] for v in words]] = True; ban[h] = False; P.append((x["family"], h, a, b, ban, min(x["cue_tokens"][0]), max(x["cue_tokens"][0]), x["cue"].strip(), x["hidden"].strip()))
    T = np.array([p[0] for p in P]); H = np.array([p[1] for p in P]); PL = {h: (NN == h).any(1) & on & (stem != stem[h]) for h in set(H.tolist())}; R = {g: [] for g in GR}; tot = {g: 0 for g in GR}; ex = []
    for i, (t, h, a, b, ban, s, e, cue, hw) in enumerate(P):
        ctl = sorted({int(c) for c in H[(T == t) & (H != h)]}); C_ = np.array([h, *ctl]); A = np.stack([PL[int(c)] & ~ban for c in C_])                 # targets x words: is this word a planet of the target?
        for u in range(1, b - a):                                          # without the first token "Fact"
            g = GR[4] if u == b - a - 1 else GR[0] if u < s else GR[2] if u == e else GR[1] if u < e else GR[3]
            for l in range(K):
                tot[g] += 1; w = top[a + u, l]; good = (w >= 0) & on[w] & ~ban[w]
                if good[:10].any(): continue
                r = np.unique(w[10:40][good[10:40]]); F = np.stack([np.isin(C_, r), A[:, r].any(1), A[:, NN[r]].reshape(len(C_), -1).any(1)], 1) if len(r) else np.zeros((len(C_), 3), bool); z = F[0]; any_ = F.any(1); R[g].append((i, *z, any_[0], *(F[1:].mean(0) if ctl else [np.nan] * 3), any_[1:].mean() if ctl else np.nan, len(r)))
                if z[0] and g == GR[2]: ex.append((cue, hw, l, [tk.decode([int(v)]) for v in q["top_token"][a + u, l, :10]]))
    O[M] = {}; print(f"\n{M}: {len(P)} prompts, layers 0 to {K - 1}")
    for g in GR:
        v = np.array(R[g], float)
        if not len(v): continue
        t_ = T[v[:, 0].astype(int)]; U = sorted(set(T)); Wt = np.random.default_rng(1).multinomial(len(U), np.ones(len(U)) / len(U), 4000); n = np.array([(t_ == u).sum() for u in U])
        def ci(x): y = np.array([np.nansum(x[t_ == u]) for u in U]); d = np.array([np.sum(~np.isnan(x[t_ == u])) for u in U]); b_ = 100 * (Wt @ y) / np.maximum(Wt @ d, 1); return [round(float(k), 1) for k in (100 * y.sum() / max(d.sum(), 1), *np.percentile(b_, [2.5, 97.5]))]
        O[M][g] = dict(lists=tot[g], empty=len(v), prompts=len(set(v[:, 0])), **{k: dict(target=ci(v[:, j]), control=ci(v[:, j + 4])) for k, j in (("Sun", 1), ("planet", 2), ("moon", 3), ("Sun, planet or moon", 4))}, words_with_meaning=round(float(v[:, 9].mean()), 1)); d = O[M][g]; print(f"  {g:20s} lists {tot[g]:5d}, empty {len(v):5d} ({100 * len(v) / tot[g]:.0f}%) | in the region: " + ", ".join(f"{k} {d[k]['target'][0]}% (control {d[k]['control'][0]}%)" for k in ("Sun", "planet", "moon", "Sun, planet or moon")) + f" | words with meaning in the region: {d['words_with_meaning']} of 30")
    O[M]["examples"] = [dict(cue=c, hidden=h, layer=l, ten=[w for w in t]) for c, h, l, t in ex]; print("   examples (Sun behind an empty list, last piece of the name):", len(ex), "; ".join(f"{c} > {h}, layer {l}: {' '.join(repr(w.strip()) for w in t[:6])}" for c, h, l, t in ex[:8]))
json.dump(O, open(os.path.join(P1, "figures", "p1-empty-lists.json"), "w"), indent=1, ensure_ascii=False)

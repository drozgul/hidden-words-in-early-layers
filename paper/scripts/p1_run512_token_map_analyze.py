"""
Paper 1, run 5.12, amendment 2 (27 Dec 2026, exploratory; idea of the investigator: "check around of this no-meaning-word to look for meaningful word"). Written before the result was seen.
Lists at the last piece of the name in the early layers (6 to 10 in the 7B, 7 to 12 in the 13B) in which none of the ten words has a meaning. For each of the ten tokens: its 10 nearest words on the word map of the model (token map of run 5.12). Do these neighbors contain the hidden word (Sun), a planet or a moon of the hidden word? Control: the same count for the control words (hidden words of the other correct facts of the topic, once per fact, rule of the paper).
  A  all correct first prompts: no word of the map (29,479 words) that does not stand in the prompt among the ten
  B  the 60 prompts with scores: all ten words without meaning in the eyes of both judges
For comparison, the region behind the list (places 11 to 40) is searched in the same lists. CIs: bootstrap over topics (10,000).
Run it with:  <python> -I scripts/p1_run512_token_map_analyze.py ["<folder with p1-run512-tokenmap-7B.npz and -13B.npz>"]      Writes p1-run512-tokenmap-analysis.json there
"""
import collections, json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); DIR = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P1, "results", "run 5.12"); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; judged = json.load(open(os.path.join(P1, "results", "words at the name 0 to 100", "scores.json"), encoding="utf8")); O = {}; NEAR = 10; WHAT = ("hidden word", "planet", "moon", "any of the three")
def boot(t, y, d, seed=20261227):
    """share of y among d in percent with 95% CI, whole topics drawn"""
    U = sorted(set(t)); t = np.array(t); Y = np.array([np.sum(np.array(y)[t == u]) for u in U], float); D = np.array([np.sum(np.array(d)[t == u]) for u in U], float); W = np.random.default_rng(seed).multinomial(len(U), np.ones(len(U)) / len(U), 10000); return [round(float(v), 1) for v in (100 * Y.sum() / max(D.sum(), 1e-9), *np.percentile(100 * (W @ Y) / np.maximum(W @ D, 1e-9), [2.5, 97.5]))]
for M, E in (("7B", range(6, 11)), ("13B", range(7, 13))):
    q = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); z = np.load(os.path.join(DIR, f"p1-run512-tokenmap-{M}.npz")); near = z["near"][:, :NEAR]; off, ok, cond, name, top, tt, ids = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "top_token", "token_ids")); W = [str(w) for w in q["forms"]]; num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); NN = q["near20"][:, :10]; on = NN[:, 0] >= 0; assert set(np.flatnonzero(on)) == set(z["map_words"].tolist()); own = {int(t): int(k) for t, k in zip(tt[:200].ravel(), top[:200].ravel()) if k >= 0 and on[k]}; same = np.mean([len(set(near[t]) & set(NN[k])) for t, k in own.items()]); P = []
    for i in range(len(name)):
        if cond[i] == 0 and ok[i] == 1 and str(name[i]) in items:
            x = items[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; words = {v for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num}; roots = {w[:4] for w in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if w.isalpha() and w in num}; ban = np.isin(stem, list(roots)); ban[[num[v] for v in words]] = True; ban[h] = False; P.append((x["family"], h, a, ban, max(x["cue_tokens"][0]), x["cue"].strip(), x["hidden"].strip()))
    T = np.array([p[0] for p in P]); H = np.array([p[1] for p in P]); PL = {h: (NN == h).any(1) & on & (stem != stem[h]) for h in set(H.tolist())}; none60 = {(r["cue"].strip(), l) for r in judged for l in E if all(w[3] is None for w in r["models"][M]["name"][l])}; rows = {"A": [], "B": []}; ex = []; common = collections.Counter()
    def find(C_, A, r):
        """which of the targets C_ are found in the set of words r: itself, one of its planets, one of its moons, any"""
        if not len(r): return np.zeros((len(C_), 4), bool)
        F = np.stack([np.isin(C_, r), A[:, r].any(1), A[:, NN[r]].reshape(len(C_), -1).any(1)], 1); return np.concatenate([F, F.any(1)[:, None]], 1)
    for i, (t, h, a, ban, e, cue, hw) in enumerate(P):
        ctl = H[(T == t) & (H != h)]; C_ = np.array([h, *ctl]); A = np.stack([PL[int(c)] & ~ban for c in C_])
        for l in E:
            w = top[a + e, l]; good = (w >= 0) & on[w] & ~ban[w]; k_ = ["A"] * (not good[:10].any()) + ["B"] * ((cue, l) in none60)
            if not k_: continue
            t10 = tt[a + e, l, :10]; r = np.unique(near[t10]); r = r[(r >= 0) & ~ban[np.maximum(r, 0)]]; reg = np.unique(w[10:40][good[10:40]]); F, G = find(C_, A, r), find(C_, A, reg); row = (t, i, F[0], F[1:].mean(0) if len(ctl) else None, G[0], len(r), F[0] & ~G[0]); [rows[g].append(row) for g in k_]; common.update(int(x) for x in t10) if "A" in k_ else None
            if F[0][0]: ex.append((k_, cue, hw, l, [(tk.decode([int(v)]), [W[y] for y in near[v]]) for v in t10 if h in near[v]]))
    O[M] = {"overlap of the neighbors of a token with a word form and of its word, of 10": round(float(same), 2)}
    for g in rows:
        R = rows[g]; c = [r for r in R if r[3] is not None]; f = lambda R_, j, k: boot([r[0] for r in R_], [r[j][k] for r in R_], np.ones(len(R_))); O[M][g] = dict(lists=len(R), prompts=len({r[1] for r in R}), words_searched=round(float(np.mean([r[5] for r in R])), 1), **{n: {"neighbors": f(R, 2, k), "neighbors, control words": f(c, 3, k), "difference": boot([r[0] for r in c], [r[2][k] - r[3][k] for r in c], np.ones(len(c))), "region, places 11 to 40": f(R, 4, k), "only with the neighbors": f(R, 6, k)} for k, n in enumerate(WHAT)}); print(f"\n{M} {g}: {len(R)} lists, {O[M][g]['prompts']} prompts, {O[M][g]['words_searched']} neighbor words per list"); [print(f"   {n:18s}", O[M][g][n]) for n in WHAT]
    O[M]["examples"] = ex; O[M]["most common tokens"] = [(tk.decode([t]), c, [W[y] for y in near[t]]) for t, c in common.most_common(12)]; print("   overlap check:", O[M]["overlap of the neighbors of a token with a word form and of its word, of 10"], "\n   examples:", len(ex)); [print("     ", *x) for x in ex[:10]]; print("   most common tokens:"); [print("     ", repr(a), c, b) for a, c, b in O[M]["most common tokens"]]
json.dump(O, open(os.path.join(DIR, "p1-run512-tokenmap-analysis.json"), "w"), indent=1, ensure_ascii=False)

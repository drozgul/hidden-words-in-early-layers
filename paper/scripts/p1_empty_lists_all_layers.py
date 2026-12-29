"""
Paper 1 (27 Dec 2026, exploratory; question of the author: only the last token, or every token?): the search behind lists without a meaningful word (p1_empty_lists.py), now for EVERY token and EVERY layer, in three parts of the layers. Same rules; faster program (only the empty lists are examined one by one).
Run it with:  <python> -I scripts/p1_empty_lists_all_layers.py 7B|13B        Writes figures/p1-empty-lists-all-layers-<model>.json
"""
import json, os, re, sys, time, types
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; t0 = time.time(); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; GR = ("before the name", "name, first pieces", "name, last piece", "after the name", "last token")
q = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); off, ok, cond, name, top, ids = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "token_ids")); W = [str(w) for w in q["forms"]]; num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); NN = q["near20"][:, :10]; on = NN[:, 0] >= 0; L = top.shape[1]; third = round(int(q["n_layers"]) / 3); PART = {"first third": range(third), "middle third": range(third, 2 * third), "last third": range(2 * third, L)}; P = []
for i in range(len(name)):
    if cond[i] == 0 and ok[i] == 1 and str(name[i]) in items:
        x = items[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; words = {v for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num}; roots = {w[:4] for w in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if w.isalpha() and w in num}; ban = np.isin(stem, list(roots)); ban[[num[v] for v in words]] = True; ban[h] = False; P.append((x["family"], h, a, b, ban, min(x["cue_tokens"][0]), max(x["cue_tokens"][0])))
T = np.array([p[0] for p in P]); H = np.array([p[1] for p in P]); PL = {h: (NN == h).any(1) & on & (stem != stem[h]) for h in set(H.tolist())}; R = {(k, g): [] for k in PART for g in GR}; tot = {(k, g): 0 for k in PART for g in GR}
for i, (t, h, a, b, ban, s, e) in enumerate(P):
    ctl = sorted({int(c) for c in H[(T == t) & (H != h)]}); C = np.array([h, *ctl]); A = np.stack([PL[int(c)] & ~ban for c in C]); w = top[a:b]; good = (w >= 0) & on[w] & ~ban[w]; empty = ~good[:, :, :10].any(2)
    for u in range(1, b - a):
        g = GR[4] if u == b - a - 1 else GR[0] if u < s else GR[2] if u == e else GR[1] if u < e else GR[3]
        for k, ls in PART.items():
            tot[k, g] += len(ls)
            for l in ls:
                if not empty[u, l]: continue
                r = np.unique(w[u, l, 10:40][good[u, l, 10:40]]); F = np.stack([np.isin(C, r), A[:, r].any(1), A[:, NN[r]].reshape(len(C), -1).any(1)], 1) if len(r) else np.zeros((len(C), 3), bool); y = F.any(1); R[k, g].append((i, *F[0], y[0], *(F[1:].mean(0) if ctl else [np.nan] * 3), y[1:].mean() if ctl else np.nan))
O = dict(model=M, prompts=len(P), parts={k: [v[0], v[-1]] for k, v in PART.items()}, result={}); old = json.load(open(os.path.join(P1, "figures", "p1-empty-lists.json")))[M]; print(f"{M}: {len(P)} prompts, {time.time() - t0:.0f} s")
for k in PART:
    print(f"  {k}, layers {O['parts'][k][0]} to {O['parts'][k][1]}")
    for g in GR:
        v = np.array(R[k, g], float); n = len(v); e = dict(lists=tot[k, g], empty=n)
        if n: e.update({z: [round(100 * float(np.mean(v[:, j])), 1), round(100 * float(np.nanmean(v[:, j + 4])), 1)] for z, j in (("Sun", 1), ("planet", 2), ("moon", 3), ("any", 4))})
        if k == "first third": assert n == old[g]["empty"] and e["Sun"][0] == old[g]["Sun"]["target"][0], (g, e, old[g])
        O["result"][f"{k} | {g}"] = e; print(f"     {g:20s} lists {tot[k, g]:6d}, without meaning {n:5d} ({100 * n / tot[k, g]:4.1f}%)" + (f" | behind them: Sun {e['Sun'][0]:5.1f}% (control {e['Sun'][1]}%), planet {e['planet'][0]:5.1f}% ({e['planet'][1]}%), moon {e['moon'][0]:5.1f}% ({e['moon'][1]}%), any of the three {e['any'][0]:5.1f}% ({e['any'][1]}%)" if n else ""))
json.dump(O, open(os.path.join(P1, "figures", f"p1-empty-lists-all-layers-{M}.json"), "w"), indent=1)

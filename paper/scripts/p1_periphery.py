"""
Paper 1 (27 Dec 2026, exploratory; idea of the author): search the periphery, too. How often is the target word (Sun) found in the first third of the layers, at every token, when the first 1, 2, 3 ... 40 words of the J-lens are searched instead of the first 10? Compared with the same search for control words, and with the search for planets (paper rule).
Three groups: first experiment, 7B (used to choose the width: the largest difference between target and control words); second experiment, 7B, new prompts; second experiment, 13B, new prompts only (13B-all: the prompts of both experiments, as in the main analysis of the paper). Control words as in the frozen analysis.
Run it with:  <python> -I scripts/p1_periphery.py first|7B|13B|13B-all        Writes figures/p1-periphery-<group>.json
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
G = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
f = os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz") if G == "first" else os.path.join(P1, "results", "run 5.10", G[:3].rstrip("-"), f"p1-run510-{G[:3].rstrip(chr(45))}.npz"); q = np.load(f); off, ok, cond, name, top, ids, near = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "token_ids", "near20")); W = [str(w) for w in q["forms"]]; num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); N = int(q["n_layers"]); D = top.shape[2]; NN = near[:, :10]; on = NN[:, 0] >= 0; items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")) if G == "13B-all" or (x["set"] == "old59") == (G == "first")}; cuts = [c for c in (1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 35, 40) if c <= D]; P = []
for i in range(len(name)):
    if cond[i] == 0 and ok[i] == 1 and str(name[i]) in items:
        x = items[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; ban = np.zeros(len(W), bool)
        for w in re.findall("[a-z]+", x["sentences"][0].lower()):
            for v in (w, w + "s", w.rstrip("s")):
                if v in num: ban[num[v]] = True
        pc = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; P.append(dict(t=x["family"], h=h, a=a, b=b, ban=ban, s=min(x["cue_tokens"][0]), e=max(x["cue_tokens"][0])))
T = np.array([p["t"] for p in P]); H = np.array([p["h"] for p in P]); O = dict(group=G, n=len(P), topics=len(set(T)), saved_words=D, regions={}); ci = lambda v, p=95: an.interval(v, T[~np.isnan(v)], p) if not np.isnan(v).any() else an.interval(v[~np.isnan(v)], T[~np.isnan(v)], p)
for lab, k in (("first third", round(N / 3)), ("first half", N // 2)):
    rows = []
    for c in cuts:
        h, g, hp, gp, size = [], [], [], [], []
        for i, p in enumerate(P):
            m = np.unique(top[p["a"]:p["b"], :k, :c]); m = m[m >= 0]; m = m[~p["ban"][m]]; S = np.zeros(len(W), bool); S[m] = True; size.append(len(m)); ctl = H[(T == T[i]) & (H != H[i])]; h.append(S[p["h"]]); g.append(S[ctl].mean() if len(ctl) else np.nan)
            m1 = m[(stem[m] != stem[p["h"]]) & on[m]]; y = np.unique(NN[m1]); y = y[(y >= 0)]; y = y[~p["ban"][y]]; S[y] = True; hp.append(S[p["h"]]); gp.append(S[ctl].mean() if len(ctl) else np.nan)
        h, g, hp, gp = (np.array(v, float) for v in (h, g, hp, gp)); rows.append(dict(words=c, target=ci(h), control=ci(g), difference=ci(h - g, 99), planets_target=ci(hp), planets_control=ci(gp), planets_difference=ci(hp - gp, 99), different_words=int(np.median(size))))
    O["regions"][lab] = rows
k = round(N / 3); c1, c2 = min(10, D), D; new, kind = 0, dict(before=0, name=0, after=0)
for p in P:                                                                    # prompts that are found only in the periphery: where?
    A = top[p["a"]:p["b"], :k]; ten = (A[:, :, :c1] == p["h"]).any(2); wide = (A == p["h"]).any(2)
    if wide.any() and not ten.any(): new += 1; t = np.flatnonzero(wide.any(1)); kind["name" if ((t >= p["s"]) & (t <= p["e"])).any() else "after" if (t > p["e"]).any() else "before"] += 1
O["only_in_periphery"] = dict(prompts=new, where=kind); json.dump(O, open(os.path.join(P1, "figures", f"p1-periphery-{G}.json"), "w"), indent=1); print(f"\n{G}: {len(P)} prompts, {O['topics']} topics, {D} words saved for every token and layer; found only in the periphery (first {D} but not first {c1} words): {new} prompts, at {kind}")
for lab, rows in O["regions"].items():
    b = max(rows, key=lambda r: r["difference"][0]); print(f"  {lab}: largest difference with {b['words']} words"); [print(f"    first {r['words']:2d} words: target {r['target'][0]:5.1f}  control {r['control'][0]:5.1f}  difference {r['difference'][0]:5.1f} [{r['difference'][1]}, {r['difference'][2]}] | with planets: target {r['planets_target'][0]:5.1f}  control {r['planets_control'][0]:5.1f}  difference {r['planets_difference'][0]:5.1f} | different words shown {r['different_words']}") for r in rows]

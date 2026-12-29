"""
Paper 1 (27 Dec 2026, exploratory): the search of the periphery at the tokens of the name only, compared with every token of the prompt. First third of the layers, first 10 and first 40 words, target word and control words (rules as in p1_periphery.py).
Run it with:  <python> -I scripts/p1_periphery_at_name.py        Writes figures/p1-periphery-at-name.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); ALL = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); O = {}
for G in ("first", "7B", "13B", "13B-all"):
    q = np.load(os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz") if G == "first" else os.path.join(P1, "results", "run 5.10", G[:3].rstrip("-"), f"p1-run510-{G[:3].rstrip(chr(45))}.npz")); off, ok, cond, name, top, ids = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "token_ids")); W = [str(w) for w in q["forms"]]; num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); k = round(int(q["n_layers"]) / 3); items = {x["name"]: x for x in ALL if G == "13B-all" or (x["set"] == "old59") == (G == "first")}; P = []
    for i in range(len(name)):
        if cond[i] == 0 and ok[i] == 1 and str(name[i]) in items:
            x = items[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; words = {v for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num}; roots = {w[:4] for w in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if w.isalpha() and w in num}; ban = np.isin(stem, list(roots)); ban[[num[v] for v in words]] = True; ban[h] = False; P.append((x["family"], h, a, b, ban, min(x["cue_tokens"][0]), max(x["cue_tokens"][0])))
    T = np.array([p[0] for p in P]); H = np.array([p[1] for p in P]); O[G] = {}; print(f"\n{G}: {len(P)} prompts, layers 0 to {k - 1}")
    for lab, span in (("every token", lambda p: (p[2], p[3])), ("tokens of the name", lambda p: (p[2] + p[5], p[2] + p[6] + 1)), ("last token of the name", lambda p: (p[2] + p[6], p[2] + p[6] + 1))):
        for c in (10, 40):
            h, g, n = [], [], []
            for i, p in enumerate(P):
                s, e = span(p); m = np.unique(top[s:e, :k, :c]); m = m[m >= 0]; S = np.zeros(len(W), bool); S[m[~p[4][m]]] = True; ctl = H[(T == T[i]) & (H != H[i])]; h.append(S[p[1]]); g.append(S[ctl].mean() if len(ctl) else np.nan); n.append(int(S.sum()))
            h, g = np.array(h, float), np.array(g, float); u = ~np.isnan(g); r = dict(target=an.interval(h, T, 95), control=an.interval(g[u], T[u], 95), difference=an.interval(h[u] - g[u], T[u], 99), different_words=int(np.median(n))); O[G][f"{lab}, {c}"] = r; print(f"  {lab:24s} first {c:2d} words: target {r['target']}  control {r['control']}  difference {r['difference']}  different words shown {r['different_words']}")
json.dump(O, open(os.path.join(P1, "figures", "p1-periphery-at-name.json"), "w"), indent=1)

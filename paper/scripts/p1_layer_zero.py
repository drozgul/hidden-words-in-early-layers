"""
Paper 1 (27 Dec 2026, exploratory; observation of the author): in some prompts the hidden word is already shown in layer 0, the state after the token embedding, before any attention. How often, at which token, in which prompts? With control words (counting rule of the paper).
Run it with:  <python> -I scripts/p1_layer_zero.py        Writes figures/p1-layer-zero.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); ALL = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); O = {}
for G, f in (("7B, first experiment", os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz")), ("7B, new prompts", os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz")), ("13B, both experiments", os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"))):
    q = np.load(f); off, ok, cond, name, top, ids, place = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "token_ids", "place")); W = [str(w) for w in q["forms"]]; num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); items = {x["name"]: x for x in ALL if G.startswith("13B") or (x["set"] == "old59") == ("first" in G)}; P = []
    for i in range(len(name)):
        if cond[i] == 0 and ok[i] == 1 and str(name[i]) in items:
            x = items[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; words = {v for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num}; roots = {w[:4] for w in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if w.isalpha() and w in num}; ban = np.isin(stem, list(roots)); ban[[num[v] for v in words]] = True; ban[h] = False; P.append((x, h, a, b, ban))
    T = np.array([p[0]["family"] for p in P]); H = np.array([p[1] for p in P]); O[G] = dict(n=len(P))
    for c in (10, 40):
        hit, ctl, L = [], [], []
        for i, (x, h, a, b, ban) in enumerate(P):
            m = top[a:b, 0, :c]; w = np.flatnonzero((m == h).any(1)); hit.append(len(w) > 0); k = H[(T == T[i]) & (H != H[i])]; S = np.zeros(len(W), bool); u = np.unique(m); u = u[u >= 0]; S[u[~ban[u]]] = True; ctl.append(S[k].mean() if len(k) else np.nan); s, e = min(x["cue_tokens"][0]), max(x["cue_tokens"][0])
            if len(w): j = int(min(w, key=lambda t: place[a + t, 0])); L.append((x["cue"].strip(), x["hidden"].strip(), tk.decode([int(ids[a + j])]).strip(), int(place[a + j, 0]), "name" if s <= j <= e else "before the name" if j < s else "after the name", x["family"]))
        ctl = np.array(ctl); g = ~np.isnan(ctl); hit = np.array(hit, float); O[G][f"first {c} words"] = dict(prompts=int(hit.sum()), hidden=an.interval(hit, T, 95), control=an.interval(ctl[g], T[g], 95), difference=an.interval(hit[g] - ctl[g], T[g], 95), examples=sorted(L, key=lambda v: v[3])); print(f"\n{G}, n {len(P)}, layer 0, first {c} words, every token: hidden word in {int(hit.sum())} prompts = {100 * hit.mean():.1f}%, control words {100 * np.nanmean(ctl):.2f}%, difference {O[G][f'first {c} words']['difference']}; at the name {sum(v[4] == 'name' for v in L)}"); print("   ", "; ".join(f"{v[0]} -> {v[1]} (token {v[2]!r}, place {v[3]}{'' if v[4] == 'name' else ', ' + v[4]})" for v in sorted(L, key=lambda v: v[3])[:26 if c == 10 else 0]))
json.dump(O, open(os.path.join(P1, "figures", "p1-layer-zero.json"), "w"), indent=1, ensure_ascii=False)

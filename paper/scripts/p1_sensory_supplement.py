"""
Paper 1, for the supplement 3.24 (28 Dec 2026): two small additions for the sensory layers.
  a  other cut-offs: hidden word itself among the first 3, 5, 10 or 20 words at the cue, with control words (rule of the paper)       b  without the 36 facts that at least one of three models doubted: hidden word itself at the cue
Data: run 5.10 (7B: new prompts; 13B: both experiments) and the first experiment (7B).     Run it with:  <python> -I scripts/p1_sensory_supplement.py       Writes figures/p1-sensory-supplement.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); ALL = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); FC = json.load(open(os.path.join(P1, "figures", "p1-fact-check-three.json"), encoding="utf8")); DOUBT = set(FC["S1"]) | set(FC["S2"]) if isinstance(FC["S2"], list) else set(FC["S1"]); REF = json.load(open(os.path.join(P1, "figures", "p1-sensory-numbers.json"))); O = dict(doubted=len(DOUBT)); print("doubted facts:", len(DOUBT))
for lab, f, E, old in (("7B, first experiment", os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz"), 22, True), ("7B", os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz"), 22, False), ("13B", os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"), 25, False)):
    f = f if os.path.exists(f) else os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz"); z = np.load(f); off, top, place, ids = z["offsets"], z["top"], z["place"], z["token_ids"]; W = z["forms"].astype(str); num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); IT = {x["name"]: x for x in ALL if not old or x["set"] == "old59"}; P = []
    for i, (n, c, ok) in enumerate(zip(z["name"].astype(str), z["cond"], z["ok"])):
        if c or ok != 1 or n not in IT: continue
        x = IT[n]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; ban = np.zeros(len(W), bool); ban[[num[v] for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num]] = True; pc = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; q = a + np.array(x["cue_tokens"][0]); P.append((x["family"], h, ban, top[q][:, :E, :20], n))
    T, H, N = np.array([p[0] for p in P]), np.array([p[1] for p in P]), np.array([p[4] for p in P]); O[lab] = dict(n=len(P))
    for k in (3, 5, 10, 20):
        V = np.full((len(P), 2), np.nan)
        for i, (t, h, ban, L, _) in enumerate(P): w = np.unique(L[:, :, :k]); w = w[w >= 0]; S = np.zeros(len(W), bool); S[w[~ban[w]]] = True; c = H[(T == t) & (H != h)]; V[i] = S[h], S[c].mean() if len(c) else np.nan
        g = ~np.isnan(V[:, 1]); O[lab][f"first {k}"] = dict(hidden=an.interval(V[:, 0], T, 95), control=an.interval(V[g, 1], T[g], 95), difference=an.interval((V[:, 0] - V[:, 1])[g], T[g], 99))
        if k == 10: keep = ~np.isin(N, list(DOUBT)); O[lab]["without the doubted facts"] = dict(n=int(keep.sum()), hidden=an.interval(V[keep, 0], T[keep], 95)); assert old or O[lab]["first 10"]["hidden"][0] == REF[lab]["sensory | cue"]["itself"]["hidden"][0]
    print(lab, O[lab])
json.dump(O, open(os.path.join(P1, "figures", "p1-sensory-supplement.json"), "w"), indent=1)

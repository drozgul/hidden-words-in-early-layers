"""
Paper 1 (26 Dec 2026): does a planet (a shown word with the hidden word among its 10 nearest words) appear in an earlier layer than the hidden word itself? Layers 0-15, 214 prompts, the final word map; words of the prompt, pieces of them and
other forms of the hidden word are left out.  Exploratory.       Run it with:  <python> -I scripts/p1_first_layers.py "<cache folder>"       Writes figures/p1-first-layers.json
"""
import json, os, sys
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CACHE = sys.argv[1]; src = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}
a, b = src.index("U = np.zeros((len(W)"), src.index("def banned(f, k):"); exec(compile(src[:a] + src[b:src.index("used = np.unique(np.concatenate")], "early", "exec"), g); F, S, at, H, right, stem, z, off, row, tk, num = (g[k] for k in ("F", "S", "at", "H", "right", "stem", "z", "off", "row", "tk", "num")); NN = np.load(os.path.join(CACHE, "near10-all.npz"))["NN"]; J = np.flatnonzero(right); X = np.full((len(J), 2), 99)
for n, j in enumerate(J):
    h = H[j]; T, ban, no = S[(j, 0)]; i = row[(F[j]["name"], 0)]; pc = [tk.decode([int(q)]).strip().lower() for q in z["token_ids"][off[i]:off[i + 1]]]; pc = np.isin(stem, [stem[num[t]] for t in pc if t.isalpha() and t in num]); pc[h] = False; no = no | pc
    for l in range(15, -1, -1):
        x = np.unique(T[:, l]); x = x[x >= 0]; X[n, 0] = l if (x == h).any() else X[n, 0]; k = x[~no[x]]; k = k[at[k] >= 0]; X[n, 1] = l if (NN[k] == h).any() else X[n, 1]
s, p = X.T; both = (s < 99) & (p < 99); O = dict(n=len(J), sun_shown=int((s < 99).sum()), planet_shown=int((p < 99).sum()), planet_first=int((p < s).sum()), same_layer=int(((p == s) & (p < 99)).sum()), sun_first=int((s < p).sum()), neither=int(((s == 99) & (p == 99)).sum()), planet_only=int(((p < 99) & (s == 99)).sum()), sun_only=int(((s < 99) & (p == 99)).sum()),
    both=int(both.sum()), both_planet_first=int((p < s)[both].sum()), both_same=int((p == s)[both].sum()), both_sun_first=int((s < p)[both].sum()), middle_first_layer_sun=float(np.median(s[s < 99])), middle_first_layer_planet=float(np.median(p[p < 99])), layers_earlier_when_first=float(np.median((s - p)[both & (p < s)])))
json.dump(O, open(os.path.join(P1, "figures", "p1-first-layers.json"), "w"), indent=1); print(O)

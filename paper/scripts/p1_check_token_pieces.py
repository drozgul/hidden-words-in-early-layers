"""
Paper 1, check (26 Dec 2026): the words of the prompt are left out ("snowmen"), but the model reads pieces of words ("snow" + "men"). Is a planet sometimes only such a piece?
Counts the prompts again with every token piece of the prompt (and its other forms) left out, too. The final word map, one step, the same control words as before. Exploratory.
Run it with:  <python> -I scripts/p1_check_token_pieces.py "<cache folder>"      Writes figures/p1-check-token-pieces.json
"""
import json, os, sys
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CACHE = sys.argv[1]; src = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}
a, b = src.index("U = np.zeros((len(W)"), src.index("def banned(f, k):"); exec(compile(src[:a] + src[b:src.index("used = np.unique(np.concatenate")], "early", "exec"), g); F, S, W, at, forms, H, fam, right, stem, z, off, row, tk, num = (g[k] for k in ("F", "S", "W", "at", "forms", "H", "fam", "right", "stem", "z", "off", "row", "tk", "num"))
NN = np.load(os.path.join(CACHE, "near10-all.npz"))["NN"]; J = np.flatnonzero(right); R = np.zeros((2, len(J), 16, 2, 3)); own = [json.load(open(os.path.join(CACHE, f"own{l}.json"))) for l in range(16)]; own0 = [np.load(os.path.join(CACHE, f"own{l}.npz"))["M0"].diagonal() for l in range(16)]; O, lost = {"n": len(J)}, []; keep = np.zeros((2, len(J)), bool)
for n, j in enumerate(J):
    same, other = J[(fam[J] == fam[j]) & (H[J] != H[j])], J[fam[J] != fam[j]]; T, ban, no = S[(j, 0)]; i = row[(F[j]["name"], 0)]; pc = {tk.decode([int(q)]).strip().lower() for q in z["token_ids"][off[i]:off[i + 1]]}; pc = [num[w] for w in pc if w in num and w.isalpha()]; piece = np.zeros(len(forms), bool)
    for w in pc: piece |= stem == stem[w]
    piece[H[j]] = False
    for v, extra in enumerate((np.zeros(len(forms), bool), piece)):
        A = [np.zeros(len(forms), bool), np.zeros(len(forms), bool)]
        for l in range(16):
            x = np.unique(T[:, l]); x = x[x >= 0]; A[0][x[~ban[x]]] = True; m = x[~no[x] & ~extra[x]]; m = m[at[m] >= 0]; y = np.unique(NN[m]); y = y[y >= 0]; A[1][y[~ban[y]]] = True; s = A[0] | A[1]
            for c, q in enumerate((A[0], s)): R[v, n, l, c] = [q[H[j]], q[H[same]].mean() if len(same) else np.nan, q[H[other]].mean()]
        keep[v, n] = any(own0[l][n] or any(not extra[num[w]] for w in own[l][n]) for l in range(16))
    if R[0, n, 15, 1, 0] and not R[1, n, 15, 1, 0]: lost.append(F[j]["name"])
for v, k in enumerate(("as in the paper", "without the token pieces")):
    for l in (10, 15): O[f"{k}, layers 0-{l}"] = {c: dict(prompts=int(R[v, :, l, i, 0].sum()), percent=round(100 * float(R[v, :, l, i, 0].mean()), 1), same_topic=round(100 * float(np.nanmean(R[v, :, l, i, 1])), 1), other_topics=round(100 * float(R[v, :, l, i, 2].mean()), 1)) for i, c in enumerate(("itself", "or one step"))}
    O[f"{k}, own map of every layer, layers 0-15"] = int(keep[v].sum())
O["prompts that are lost"] = lost; json.dump(O, open(os.path.join(P1, "figures", "p1-check-token-pieces.json"), "w"), indent=1)
for k, v in O.items(): print(k, "|", v)

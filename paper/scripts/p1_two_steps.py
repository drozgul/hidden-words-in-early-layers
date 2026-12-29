"""
Paper 1, the author's idea (26 Dec 2026): the hidden word is the SUN; words that have the Sun among their 10 nearest words are its PLANETS; words that have a planet among their 10 nearest words are MOONS.
The J-lens shows some words at the tokens of a prompt. From how many prompts can we reach the Sun: it is shown itself (0 steps), from a shown planet (1 step), from a shown moon (2 steps)?
Control words: hidden words of other facts of the same topic / of other topics, reached from the same shown words in the same way. Every step makes the area larger, so the control matters. Exploratory.
Run it with:  <python> -I scripts/p1_two_steps.py "<cache folder>"      Writes: figures/p1-two-steps.json, <cache>/near10-all.npz
"""
import json, os, sys
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CACHE = sys.argv[1]; src = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}
exec(compile(src[:src.index("used = np.unique(np.concatenate")], "early", "exec"), g); F, S, U, W, at, forms, H, fam, right, stem = (g[k] for k in ("F", "S", "U", "W", "at", "forms", "H", "fam", "right", "stem")); f_ = os.path.join(CACHE, "near10-all.npz")
if os.path.exists(f_): NN = np.load(f_)["NN"]
else:
    NN = np.full((len(forms), 10), -1, np.int32)
    for a in range(0, len(W), 1500):
        q = np.arange(a, min(a + 1500, len(W))); C = U[q] @ U.T; C[np.arange(len(q)), q] = -9; NN[W[q]] = W[np.argpartition(-C, 10, 1)[:, :10]]
    np.savez_compressed(f_, NN=NN)
J = np.flatnonzero(right); R = np.zeros((len(J), 31, 3, 3)); size = np.zeros((len(J), 31, 3))
for n, j in enumerate(J):
    same, other = J[(fam[J] == fam[j]) & (H[J] != H[j])], J[fam[J] != fam[j]]; T, ban, no = S[(j, 0)]; A = [np.zeros(len(forms), bool) for _ in range(3)]
    for l in range(31):
        x = np.unique(T[:, l]); x = x[x >= 0]; A[0][x] = True; A[0][ban] = False; m = x[~no[x]]; m = m[at[m] >= 0]; y = np.unique(NN[m]); y = y[(y >= 0) & (~ban[y])]; A[1][y] = True; u = np.unique(NN[y[~(stem[y] == stem[H[j]])]]); u = u[(u >= 0) & (~ban[u])]; A[2][u] = True; s = np.zeros(len(forms), bool)
        for c in range(3): s |= A[c]; size[n, l, c] = s.sum(); R[n, l, c] = [s[H[j]], s[H[same]].mean() if len(same) else np.nan, s[H[other]].mean()]
lab = ("the Sun itself is shown", "or one step: from a planet", "or two steps: from a moon"); O = {"n": len(J), "words on the map": int(len(W)), "planets per Sun (words with the Sun among their 10 nearest), middle value": float(np.median([(NN[W] == H[j]).any(1).sum() for j in J]))}
tp = np.unique(fam[J]); pick = np.random.default_rng(1).integers(0, len(tp), (10000, len(tp))); nt = np.array([(fam[J] == q).sum() for q in tp], float)
interval = lambda v: [round(100 * float(x), 1) for x in np.percentile((np.array([v[fam[J] == q].sum() for q in tp])[pick].sum(1) / nt[pick].sum(1)), [2.5, 97.5])]                    # bootstrap over topics
for l in (6, 10, 15):
    for c, k in enumerate(lab): O[f"layers 0-{l}, {k}"] = dict(prompts=int(R[:, l, c, 0].sum()), percent=round(100 * float(R[:, l, c, 0].mean()), 1), same_topic=round(100 * float(np.nanmean(R[:, l, c, 1])), 1), other_topics=round(100 * float(R[:, l, c, 2].mean()), 1), words_in_the_area=int(np.median(size[:, l, c])), interval=interval(R[:, l, c, 0]))
json.dump(O, open(os.path.join(P1, "figures", "p1-two-steps.json"), "w"), indent=1)
for k, v in O.items(): print(f"{k:76s}", v)

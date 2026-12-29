"""
Paper 1 (27 Dec 2026, description, not planned; idea of the author: the region of words around every token, moons, planets, Sun): how often is the hidden word found when the region around the shown words becomes larger?
  Sun = the hidden word itself is shown (first 10)      planets = or a shown word has it among its 10 nearest words      moons = or a shown word has, among its 10 nearest words, a word that has the hidden word among ITS 10 nearest words
Left out as in the paper: words and pieces of the prompt; the hidden word and words with the same first four letters are never a step to another word. Control words: hidden words of the other correct facts of the topic; mean share per prompt. For Sun and planets the values must be those of the frozen analysis (checked).
Correctly completed prompts, first question; first third and first half of the layers. CIs: bootstrap over topics (99% for the differences).
Run it with:  <python> -I scripts/p1_three_rings.py 7B|13B|first        Writes figures/p1-three-rings-<model>.json
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
F = os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz") if M == "first" else os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); z = dict(np.load(F)); items = [x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")) if M != "first" or x["set"] == "old59"]; forms = [str(w) for w in z["forms"]]; num = {w: i for i, w in enumerate(forms)}; stem = np.array([w[:4] for w in forms]); NN = z["near20"][:, :10]; on = NN[:, 0] >= 0; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; N = int(z["n_layers"]); R = []
for x in items:
    i = row.get((x["name"], 0))
    if i is None or z["ok"][i] != 1: continue
    a, b = z["offsets"][i], z["offsets"][i + 1]; h = num[an.plain(x["hidden"])]; ban = np.zeros(len(forms), bool)
    for w in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()):
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; d = dict(t=x["family"], h=h, ban=ban)
    for lab, k in (("first third", round(N / 3)), ("first half", N // 2)): s = np.unique(z["top"][a:b][:, :k, :10]); s = s[s >= 0]; d[lab] = s[~ban[s]]
    R.append(d)
T = np.array([r["t"] for r in R]); H = np.array([r["h"] for r in R]); O = {"n": len(R)}; FZ = None if M == "first" else json.load(open(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}-tests.json")))["main"]
for lab in ("first third", "first half"):
    q = np.full((len(R), 2, 3), np.nan); size = np.zeros((len(R), 3))
    for i, r in enumerate(R):                                              # the rule of the frozen analysis and of p1_two_steps.py: forms of the hidden word (and the hidden word itself) are never a step to another word
        f = stem == stem[r["h"]]; m = r[lab]; near = lambda w: (lambda y: y[(y >= 0) & ~r["ban"][y]])(np.unique(NN[w])); m1 = m[~f[m] & on[m]]; y = near(m1); y1 = y[~f[y] & on[y]]; u = near(y1); S = np.zeros(len(forms), bool); S[m] = True; A = [S.copy()]; S[y] = True; A.append(S.copy()); S[u] = True; A.append(S); size[i] = [v.sum() for v in A]; q[i, 0] = [v[r["h"]] for v in A]; c = np.flatnonzero((T == T[i]) & (H != H[i]))
        if len(c): q[i, 1] = [v[H[c]].mean() for v in A]
    k = ~np.isnan(q[:, 1, 0]); O[lab] = {n: {"hidden": an.interval(q[:, 0, j], T, 95), "control": an.interval(q[k, 1, j], T[k], 95), "difference, 99%": an.interval(q[k, 0, j] - q[k, 1, j], T[k], 99), "words in the region (middle)": int(np.median(size[:, j]))} for j, n in enumerate(("Sun itself", "Sun or planets", "Sun, planets or moons"))}
    if FZ:
        z_ = {"first third": "third", "first half": "half"}[lab]
        for n, key in (("Sun itself", "itself"), ("Sun or planets", "either")): assert O[lab][n]["hidden"][0] == FZ[f"{z_}, {key}"]["hidden"][0] and O[lab][n]["control"][0] == FZ[f"{z_}, {key}"]["control"][0], (lab, n, O[lab][n], FZ[f"{z_}, {key}"])
json.dump(O, open(os.path.join(P1, "figures", f"p1-three-rings-{M}.json"), "w"), indent=1); print(f"\n{M}: n = {len(R)}; words on the map: {int(on.sum())}")
for lab in ("first third", "first half"): [print(f"   {lab:12s} {n:24s} hidden {v['hidden'][0]:5.1f}   control {v['control'][0]:5.1f}   difference {v['difference, 99%']}   words in the region {v['words in the region (middle)']}") for n, v in O[lab].items()]

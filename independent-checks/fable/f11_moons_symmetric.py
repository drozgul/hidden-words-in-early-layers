"""Reviewer program (Fable, code review). "Hidden word, planet or moon" (Table 6) with the rule of the paper and with a rule that treats control words like the hidden word.
  rule of the paper   the hidden word of the prompt and its forms (same first four letters) are never a step to another word, also not for control words
  symmetric rule      for every searched word (hidden word or control word) its OWN forms are no step; the hidden word of the prompt and its forms may be steps to a control word
Also: size of the region, counted with and without the shown word forms that are not on the word map.      Run:  python -I f11_moons_symmetric.py 7B|13B"""
import json, os, re, sys
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))
items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
name, cond, ok, off, ids = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["token_ids"]; forms = z["forms"].astype(str); num = {w: i for i, w in enumerate(forms)}; stem = np.array([w[:4] for w in forms]); N = int(z["n_layers"]); top = z["top"][:, :, :10]; NN = z["near20"][:, :10]; on = NN[:, 0] >= 0
letters = lambda s: re.sub(r"[^a-z]", "", s.lower()); SENS = {"7B": 22, "13B": 25}[M]
def boot(v, t, level, seed=31, draws=10000):
    v, t = np.asarray(v, float), np.asarray(t); g = ~np.isnan(v); v, t = v[g], t[g]; U = np.unique(t); s = np.array([v[t == u].sum() for u in U]); c = np.array([(t == u).sum() for u in U]); r = np.random.default_rng(seed).integers(0, len(U), (draws, len(U))); d = s[r].sum(1) / c[r].sum(1); lo = (100 - level) / 2; return f"{100 * v.mean():.1f} ({100 * np.percentile(d, lo):.1f} to {100 * np.percentile(d, 100 - lo):.1f})"
P = []
for i in np.flatnonzero((cond == 0) & (ok == 1)):
    x = items[name[i]]; a, b = int(off[i]), int(off[i + 1]); h = num[letters(x["hidden"])]; ban = np.zeros(len(forms), bool)
    for w in re.findall(r"[a-z]+", x["sentences"][0].lower()):
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pieces = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; ban |= np.isin(stem, [p[:4] for p in pieces if p.isalpha() and p in num]); ban[h] = False; P.append((x["family"], h, a, b, ban))
T = np.array([p[0] for p in P]); H = np.array([p[1] for p in P])
def rings(shown, ban, forms_of):
    """region after 0, 1 and 2 steps; words with the first four letters of `forms_of` are no step"""
    f = stem == stem[forms_of]; step = lambda w: (lambda y: y[(y >= 0) & ~ban[y]])(np.unique(NN[w])) if len(w) else np.array([], int); m1 = shown[~f[shown] & on[shown]]; y = step(m1); u = step(y[~f[y] & on[y]]); A = np.zeros(len(forms), bool); A[shown] = True; B = A.copy(); B[y] = True; C = B.copy(); C[u] = True; return A, B, C
for lab, hi in (("first third", round(N / 3)), ("sensory", SENS)):
    hid, paper, sym, size, size_map = [], [], [], [], []
    for i, (t, h, a, b, ban) in enumerate(P):
        s = np.unique(top[a:b, :hi]); s = s[s >= 0]; s = s[~ban[s]]; R0 = rings(s, ban, h); hid.append([r[h] for r in R0]); size.append([int(r.sum()) for r in R0]); size_map.append([int((r & on).sum()) for r in R0]); c = H[(T == t) & (H != h)]
        if not len(c): paper.append([np.nan] * 3); sym.append([np.nan] * 3); continue
        paper.append([r[c].mean() for r in R0]); memo = {int(k): [bool(r[k]) for r in rings(s, ban, int(k))] for k in set(c.tolist())}; sym.append(np.mean([memo[int(k)] for k in c], 0))
    hid, paper, sym = np.array(hid, float), np.array(paper, float), np.array(sym, float); print(f"\n{M} | {lab} (layers 0 to {hi - 1}) | middle size of the region: all word forms {np.median(np.array(size), 0).astype(int).tolist()}, only words of the map {np.median(np.array(size_map), 0).astype(int).tolist()}")
    for j, w in enumerate(("itself", "itself or planet", "itself, planet or moon")):
        print(f"   {w:24s} hidden {boot(hid[:, j], T, 95):20s} | control, rule of the paper {boot(paper[:, j], T, 95):20s} difference 99% {boot(hid[:, j] - paper[:, j], T, 99):22s} | control, symmetric rule {boot(sym[:, j], T, 95):20s} difference 99% {boot(hid[:, j] - sym[:, j], T, 99)}")

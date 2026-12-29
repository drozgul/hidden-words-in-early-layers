"""
Paper 1, before version 6 (27 Dec 2026, description, after the run; proposed by the reviewer Fable): the 2 x 2 table of a word and its planets, first half of the layers, correctly completed prompts, first question.
  For the hidden word and for every control word of the topic (words that stand in the prompt left out): is the word shown? is one of its planets shown (a shown word that has it among its ten nearest words; not a word or piece of the prompt, not the same first four letters)?
  Also: two layers in a row at the same token of the name, with control words.     CIs: bootstrap over topics, 10,000 draws.
Run it with:  <python> -I scripts/p1_review_checks_3.py 7B|13B|first        Writes figures/p1-review-checks-3-<model>.json
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
F = os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz") if M == "first" else os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); z = dict(np.load(F)); items = [x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")) if M != "first" or x["set"] == "old59"]; forms = [str(w) for w in z["forms"]]; num = {w: i for i, w in enumerate(forms)}; stem = np.array([w[:4] for w in forms]); NN = z["near20"][:, :10]; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; n = int(z["n_layers"]); HALF, THIRD = n // 2, round(n / 3); R = []
for x in items:
    i = row.get((x["name"], 0))
    if i is None or z["ok"][i] != 1: continue
    a, b = z["offsets"][i], z["offsets"][i + 1]; h = num[an.plain(x["hidden"])]; ban = np.zeros(len(forms), bool)
    for w in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()):
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; L = z["top"][a:b][:, :, :10]; S = np.unique(L[:, :HALF]); S = S[(S >= 0)]; S = S[~ban[S]]; cue = x["cue_tokens"][0]; N = L[cue][:, :HALF]; R.append(dict(h=h, t=x["family"], ban=ban, S=set(S.tolist()), P=S[NN[S, 0] >= 0], N=N))
T = np.array([r["t"] for r in R]); H = np.array([r["h"] for r in R]); topics = np.unique(T); rng = np.random.default_rng([510, 3]); Q = rng.integers(0, len(topics), (10000, len(topics)))
def two(r, w): p = r["P"]; return int(w in r["S"]), int(((NN[p] == w).any(1) & (stem[p] != stem[w])).any())
def runs(r, w): q = (r["N"] == w).any(2); return bool((q[:, 1:] & q[:, :-1]).any()), bool((q[:, 1:THIRD] & q[:, :THIRD - 1]).any())
C = {"hidden word": np.zeros((len(topics), 2, 2)), "control words": np.zeros((len(topics), 2, 2))}; two_row = {"hidden word": np.zeros((len(topics), 3)), "control words": np.zeros((len(topics), 3))}
for i, r in enumerate(R):
    k = int(np.flatnonzero(topics == T[i])[0]); C["hidden word"][k][two(r, int(r["h"]))] += 1; a, b = runs(r, int(r["h"])); two_row["hidden word"][k] += (a, b, 1); cs = [int(c) for c in np.unique(H[(T == T[i]) & (H != H[i])]) if not r["ban"][c]]
    for c in cs: C["control words"][k][two(r, c)] += 1 / len(cs); a, b = runs(r, c); two_row["control words"][k] += (a / len(cs), b / len(cs), 1 / len(cs))                     # every prompt has the weight 1
O = {"n": len(R)}; iv = lambda v, b: [round(100 * float(v), 1), *(round(100 * float(q), 1) for q in np.nanpercentile(b, [2.5, 97.5]))]
def share(X, f): return iv(f(X.sum(0)), np.array([f(X[q].sum(0)) for q in Q]))
F_ = {"planet shown when the word itself is shown": lambda c: c[1, 1] / max(c[1].sum(), 1e-9), "planet shown when the word itself is not shown": lambda c: c[0, 1] / max(c[0].sum(), 1e-9), "difference": lambda c: c[1, 1] / max(c[1].sum(), 1e-9) - c[0, 1] / max(c[0].sum(), 1e-9), "word itself shown when a planet is shown": lambda c: c[1, 1] / max(c[:, 1].sum(), 1e-9), "word itself shown when no planet is shown": lambda c: c[1, 0] / max(c[:, 0].sum(), 1e-9)}
for w in C: O[w] = {"table [not shown, shown] x [no planet, planet]": np.round(C[w].sum(0), 1).tolist(), **{k: share(C[w], f) for k, f in F_.items()}, "two layers in a row at the name, first half": share(two_row[w], lambda v: v[0] / v[2]), "first third": share(two_row[w], lambda v: v[1] / v[2])}
d = np.array([[f(C["hidden word"][q].sum(0)) - f(C["control words"][q].sum(0)) for f in F_.values()] for q in Q]); O["hidden word minus control words"] = {k: iv(f(C["hidden word"].sum(0)) - f(C["control words"].sum(0)), d[:, j]) for j, (k, f) in enumerate(F_.items())}
json.dump(O, open(os.path.join(P1, "figures", f"p1-review-checks-3-{M}.json"), "w"), indent=1); print(f"\n=== {M}, n = {len(R)}"); [print(f"{a}: {b}") if not isinstance(b, dict) else [print(f"{a:34s} {k:55s} {v}") for k, v in b.items()] for a, b in O.items()]

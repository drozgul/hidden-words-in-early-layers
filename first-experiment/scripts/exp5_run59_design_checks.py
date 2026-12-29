"""
Exp #5, checks for draft 2 of the run 5.9 plan (22 Dec 2026), saved data only: the CV chat's review points, recalculated. The finder of exp5_run59_pilot.py by run; with the rarity weight
from the other run only; layers 0-10; topics resampled; and the layer in which hidden words arrive at the last word.   Run it with:   <python> -I scripts/exp5_run59_design_checks.py
"""
import contextlib
import io
import os

import numpy as np

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(E, "scripts", "exp5_run59_pilot.py")).read().split("# ---- two checks")[0]
g = {"__file__": os.path.join(E, "scripts", "exp5_run59_pilot.py"), "__name__": "pilot"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "pilot", "exec"), g)
S, at, plain, finder = g["S"], g["at"], g["plain"], g["finder"]
run = np.array([2 if s["n"].startswith("twostep3") else 1 for s in S])
fam = np.unique([s["fam"] for s in S], return_inverse=True)[1]
rng = np.random.default_rng(3)


def place(W, ref):
    """place of the hidden word; rarity from the reference sentences (boolean mask; a word shown in none of them counts as shown in one)"""
    out = np.zeros(len(S), int)
    for r in np.unique(ref, axis=0):
        X = W * np.log(max(r.sum(), 2) / np.maximum((W[r] > 0).sum(0), 1))
        for i in np.flatnonzero((ref == r).all(1)):
            t = at.get(plain(S[i]["h"]))
            out[i] = (X[i] > X[i, t]).sum() + 1 if t is not None and X[i, t] > 0 else 10 ** 6
    return out


def say(name, r):
    v = 100. * (r <= 10)
    b = [np.average(v, weights=w) for w in rng.multinomial(fam.max() + 1, np.ones(fam.max() + 1) / (fam.max() + 1), 4000)[:, fam].astype(float) if w.sum()]
    print(f"   {name:52s} first 10: {v.mean():3.0f}% ({np.percentile(b, 2.5):.0f} to {np.percentile(b, 97.5):.0f}); run 5.7 {v[run == 1].mean():.0f}% (n {np.sum(run == 1)}), run 5.8 {v[run == 2].mean():.0f}% (n {np.sum(run == 2)}); first place {100 * np.mean(r == 1):.0f}%")


every = np.ones((len(S), len(S)), bool)
other = run[:, None] != run[None, :]
W = finder(0, 15, "all")
say("layers 0-15, rarity from all 389", place(W, every))
say("layers 0-15, rarity from the other run only", place(W, other))
say("layers 0-10, rarity from the other run only", place(finder(0, 10, "all"), other))
say("layers 0-5, rarity from the other run only", place(finder(0, 5, "all"), other))
f = []
for r, sn in (("5.7", "twostep-new2"), ("5.8", "twostep-new3")):
    d = np.load(os.path.join(E, "results", f"run {r}", f"exp5-run{r}-ranks.npz"))
    ci = d["cand_item"]
    h = np.where((np.array([str(x) for x in d["item_set"]])[ci] == sn) & (d["item_answer_ok"][ci] == 1) & (d["cand_kind"] == 0))[0]
    A = d["ranks"][:, :, 1][h] <= 10
    f += list(np.where(A.any(1), A.argmax(1), 99))
f = np.array(f)
print("arrival at the last word (first top 10), 389 hidden words: before layer 14 {:.0f}%, 14-21 {:.0f}%, 22-24 {:.0f}%, 25-30 {:.0f}%, never {:.0f}%".format(*[100 * np.mean((f >= a) & (f <= b)) for a, b in ((0, 13), (14, 21), (22, 24), (25, 30), (99, 99))]))

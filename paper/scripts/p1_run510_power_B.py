"""
Paper 1, run 5.10: how often would test B pass if the new facts behave exactly like those of run 5.9? (before the freeze)
Draws studies of n facts from the 214 real pairs (called up in own / twin), topics drawn again as well. Two rules:
  two-sided  the 95% interval lies inside -10 to +10
  one-sided  only the upper side counts: the upper end of the 90% interval is below +10 (the claim is "it is called up also without the need"; more often without it would not hurt the claim)
Also with the difference made larger (+8, +12 points): a good rule must then fail.      Run it with:  <python> -I scripts/p1_run510_power_B.py
"""
import json, os
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment")
z = np.load(os.path.join(E, "results", "run 5.9", "exp5-run5.9-reading.npz")); F = {f["name"]: f for f in json.load(open(os.path.join(E, "data", "exp5-run59-facts.json")))["items"]}
row = {(str(n), int(k)): i for i, (n, k) in enumerate(zip(z["name"], z["kind"]))}; off, pl = z["offsets"], z["hid_place"]
own = [n for n in F if z["answer_ok"][row[(n, 0)]] == 1]
up = np.array([[(pl[off[row[(n, k)]]:off[row[(n, k)] + 1]][F[n]["cue_tokens" if k == 0 else "twin_cue_tokens"], :16] <= 10).any() for k in (0, 1)] for n in own], float)
t = np.unique([F[n]["family"] for n in own], return_inverse=True)[1]; G = [np.flatnonzero(t == k) for k in range(t.max() + 1)]; rng = np.random.default_rng(3)


def one(n, extra):
    ids, tp = [], []
    while len(ids) < n:                                                       # whole topics, drawn again
        g = G[rng.integers(len(G))]; ids += list(g); tp += [len(tp) and tp[-1] + 1 or 0] * len(g)
    ids, tp = np.array(ids[:n]), np.array(tp[:n]); d = up[ids, 0] - up[ids, 1]
    if extra: d = d - (rng.random(n) < extra) * (up[ids, 1] == 1)                # some words are no longer called up in the twin ... counted against "equal"
    if extra: d = np.where(d < up[ids, 0] - up[ids, 1], up[ids, 0], d)
    s = np.array([[d[tp == k].sum(), (tp == k).sum()] for k in np.unique(tp)], float); q = rng.integers(0, len(s), (1500, len(s))); b = 100 * s[q, 0].sum(1) / s[q, 1].sum(1)
    lo, hi, hi90 = np.percentile(b, [2.5, 97.5, 95]); return 100 * d.mean(), lo > -10 and hi < 10, hi90 < 10


for extra, lab in ((0, "like run 5.9"), (.06, "a bit larger"), (.12, "clearly larger")):
    for n in (150, 180, 250, 400):
        r = np.array([one(n, extra) for _ in range(250)], float); print(f"{lab:15s} n {n}: true difference {r[:, 0].mean():+.1f} | passes: two-sided {100 * r[:, 1].mean():3.0f}%, one-sided {100 * r[:, 2].mean():3.0f}%")

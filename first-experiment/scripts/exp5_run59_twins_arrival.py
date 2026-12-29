"""
Exp #5 run 5.9, EXPLORATORY (not in the plan; written after the results, 22 Dec 2026): the cue calls the hidden word up in the twin almost as often as in the own sentence (test 1b). But does the
word also ARRIVE at the last word when the question does not need it? Uses the saved reading only.   Run it with:   <python> -I scripts/exp5_run59_twins_arrival.py
MY PREDICTION before running: own sentences 93%, twins 35%; among those called up by layer 15 in both: 96% against 40%.
"""
import importlib.util
import json
import os

import numpy as np

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("an", os.path.join(E, "scripts", "exp5_run59_analyze.py"))
an = importlib.util.module_from_spec(sp); sp.loader.exec_module(an)
with np.load(os.path.join(E, "results", "run 5.9", "exp5-run5.9-reading.npz")) as z:
    r = {k: z[k] for k in ("name", "kind", "offsets", "hid_place", "answer_ok", "answer")}
P = {(q["name"], q["kind"]): q for q in json.load(open(os.path.join(E, "results", "run 5.9", "exp5-run5.9-per-prompt.json")))}
F = {x["name"]: x for x in json.load(open(os.path.join(E, "data", "exp5-run59-facts.json")))["items"]}
R = {}
for i, (n, k) in enumerate(zip(r["name"], r["kind"])):
    if k == 2:
        continue
    x = F[str(n)]
    h = r["hid_place"][r["offsets"][i]:r["offsets"][i + 1]]
    cue = x["twin_cue_tokens"] if k == 1 else x["cue_tokens"]
    R[(str(n), int(k))] = dict(last=h[-1], cue=h[cue].min(0), ok=int(r["answer_ok"][i]), written=str(r["answer"][i]).strip()[:30], best=int(h[-1, 16:31].min()), at_cue=int(h[cue][:, :16].min()), later=int(h[cue[-1] + 1:-1, 16:31].min()) if len(h) - 1 > cue[-1] + 1 else 10 ** 6)
own = [n for n in F if R[(n, 0)]["ok"]]
topic = np.array([F[n]["family"] for n in own]); pl = np.isin(topic, an.PLACES)
A = np.array([[R[(n, k)]["best"] <= 10 for k in (0, 1)] for n in own], float)
Q = np.array([[R[(n, k)]["at_cue"] <= 10 for k in (0, 1)] for n in own], float)
twin_ok = np.array([R[(n, 1)]["ok"] for n in own]) == 1


def say(t, g):
    print(f"  {t:58s} n {g.sum():3d} | hidden word in the top 10 at the cue, layers 0-15: own {100 * Q[g, 0].mean():.0f}%, twin {100 * Q[g, 1].mean():.0f}% | ARRIVES at the last word: own {100 * A[g, 0].mean():.0f}%, twin {100 * A[g, 1].mean():.0f}%, "
          "difference {:+.0f} (95% {:+.0f} to {:+.0f})".format(*an.interval((A[:, 0] - A[:, 1])[g], topic[g], 90, level=95)))


print("The same cue, two questions: one needs the hidden word (own sentence), one does not (twin)")
say("all facts answered right", np.ones(len(own), bool))
say("lit at the cue in BOTH sentences", (Q == 1).all(1))
say("lit at the cue in both, twin answered right, too", (Q == 1).all(1) & twin_ok)
say("places", (Q == 1).all(1) & pl)
say("the rest", (Q == 1).all(1) & ~pl)
L = np.array([[np.median(R[(n, k)]["last"][16:31:2]) for k in (0, 1)] for n in own])
print("  share in the top 10 at the last word by layer, lit at the cue in both:")
g = np.flatnonzero((Q == 1).all(1))
for k, t in ((0, "own "), (1, "twin")):
    print(f"      {t}: " + " ".join(f"{l}:{100 * np.mean([R[(own[i], k)]['last'][l] <= 10 for i in g]):.0f}%" for l in range(14, 31)))
print("  examples (best place at the last word, layers 16-30):")
for n in ("twostep4-japan", "twostep4-portugal", "twostep4-egypt", "twostep4-jamaica", "twostep4-everest", "twostep4-santa", "twostep4-paris", "twostep4-elvis", "twostep4-football", "twostep4-greece"):
    if (n, 0) in R:
        x = F[n]
        print(f"      {x['intermediates'][0]:10s} own {R[(n, 0)]['best']:5d} -> {R[(n, 0)]['written']!r:34s} twin {R[(n, 1)]['best']:5d} -> {R[(n, 1)]['written']!r} | {x['prompt'][6:].strip()} || {x['twin'][6:].strip()}")

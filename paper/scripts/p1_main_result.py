"""
Paper 1, main result, calculated again from the raw reading of run 5.9 with new code (26 Dec 2026).
The same cue stands in two questions: one needs the hidden word (own sentence), one does not (twin).
  called up = the hidden word is in the J-lens top 10 at some cue token, layers 0-15
  arrives   = it is in the top 10 at the last token, some layer 16-30
FOUND AFTER THE RUN (exploratory). Intervals: 95%, bootstrap over topics (10,000 draws).
Run it with:  <python> -I scripts/p1_main_result.py        Writes: figures/p1-main-result.json
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(os.path.dirname(HERE), "first-experiment")
z = np.load(os.path.join(E, "results", "run 5.9", "exp5-run5.9-reading.npz"))
name, kind, off, place, ok = (z[k] for k in ("name", "kind", "offsets", "hid_place", "answer_ok"))
facts = {f["name"]: f for f in json.load(open(os.path.join(E, "data", "exp5-run59-facts.json")))["items"]}
row = {(str(n), int(k)): i for i, (n, k) in enumerate(zip(name, kind))}
rng = np.random.default_rng(20261226)

own = sorted(n for n in facts if ok[row[(n, 0)]] == 1)
topic = np.array([facts[n]["family"] for n in own])


def curves(n, k):
    h = place[off[row[(n, k)]]:off[row[(n, k)] + 1]]                       # tokens x layers, place of the hidden word
    cue = facts[n]["cue_tokens" if k == 0 else "twin_cue_tokens"]
    return h[cue].min(0) <= 10, h[-1] <= 10


C = np.array([[curves(n, k) for k in (0, 1)] for n in own])                 # facts x (own, twin) x (cue, last) x layers
up = C[:, :, 0, :16].any(-1).astype(float)
arr = C[:, :, 1, 16:31].any(-1).astype(float)


def ci(v, draws=10000):
    g = [v[topic == t] for t in np.unique(topic)]
    s = np.array([[x.sum(), len(x)] for x in g], float)
    pick = rng.integers(0, len(g), (draws, len(g)))
    b = s[pick, 0].sum(1) / s[pick, 1].sum(1)
    return [round(100 * float(x), 1) for x in (v.mean(), *np.percentile(b, [2.5, 97.5]))]


R = {"n": len(own), "topics": int(len(np.unique(topic))), "layers": int(C.shape[-1]),
     "called up, needed": ci(up[:, 0]), "called up, not needed": ci(up[:, 1]), "called up, difference": ci(up[:, 0] - up[:, 1]),
     "arrives, needed": ci(arr[:, 0]), "arrives, not needed": ci(arr[:, 1]), "arrives, difference": ci(arr[:, 0] - arr[:, 1]),
     "difference of the differences": ci((arr[:, 0] - arr[:, 1]) - (up[:, 0] - up[:, 1]))}
both = (up == 1).all(1); topic_all = topic; topic = topic_all[both]
R["n called up in both"] = int(both.sum()); R["called up in both: arrives, needed"] = ci(arr[both, 0]); R["called up in both: arrives, not needed"] = ci(arr[both, 1])
topic = topic_all
R["by layer (percent): cue needed, cue not needed, last needed, last not needed"] = [[round(100 * float(x), 1) for x in C[:, k, s].mean(0)] for s, k in ((0, 0), (0, 1), (1, 0), (1, 1))]
json.dump(R, open(os.path.join(HERE, "figures", "p1-main-result.json"), "w"), indent=1)
for k, v in R.items(): print(f"{k:42s}", v if not isinstance(v, list) or len(v) < 5 else "")
for lab, v in zip(("cue, needed", "cue, not needed", "last, needed", "last, not needed"), R["by layer (percent): cue needed, cue not needed, last needed, last not needed"]): print(f"{lab:18s}", " ".join(f"{x:.0f}" for x in v))

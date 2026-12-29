"""
Paper 1, version 6 of Figure 4 (27 Dec 2026): the curves now keep ALL prompts at every distance ("shown so far" can no longer go down; point SW7 of the review by Sonnet). Everything else as in p1_planet_then_sun.py.
Paper 1 (26 Dec 2026, description, after the run): when a planet is shown before the hidden word, does the hidden word follow more often than the planet's OTHER nearest words? (Is the planet a sign of the hidden word, or only of its neighborhood?)
For every prompt in which a planet appears in an earlier layer than the hidden word itself: the first planet, layer l. Followed = shown (top 10, any token) in a later layer up to 15 (and up to 30). Compared with the planet's other 9 nearest words that were not shown up to layer l; words of the prompt, pieces and forms of the hidden word are left out.
Also: closeness of the tenth nearest word, and of random pairs of words.      Run it with:  <python> -I scripts/p1_planet_then_sun.py "<run folder with p1-run510-7B.npz>" [label]
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
MODEL = os.environ.get("P1_MODEL", "7B"); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"; an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); z = {k: v for k, v in np.load(os.path.join(run, f"p1-run510-{MODEL}.npz")).items()}; items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); forms = [str(w) for w in z["forms"]]; num = {w: i for i, w in enumerate(forms)}; stem = np.array([w[:4] for w in forms]); NN = z["near20"][:, :10]; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; T, S15, S30, O15, O30, gap = [], [], [], [], [], []; n = first = 0; HALF = int(z["n_layers"]) // 2; CURVE = []
for x in items:
    i = row.get((x["name"], 0))
    if i is None or z["ok"][i] != 1: continue
    n += 1; a, b = z["offsets"][i], z["offsets"][i + 1]; L = z["top"][a:b, :, :10]; h = num[an.plain(x["hidden"])]; ban = {num[v] for q in re.findall(r"[a-z]+", x["sentences"][0].lower()) for v in (q, q + "s", q.rstrip("s")) if v in num}; pc = {tk.decode([int(t)]).strip().lower()[:4] for t in z["token_ids"][a:b] if tk.decode([int(t)]).strip().lower() in num}; no = np.isin(stem, list(pc)) | (stem == stem[h]); no[list(ban)] = True; sets = [set(np.unique(L[:, l]).tolist()) - {-1} for l in range(L.shape[1])]
    sun = next((l for l, s in enumerate(sets) if h in s), 99); pl = next(((l, w) for l, s in enumerate(sets[:HALF]) for w in sorted(s) if NN[w, 0] >= 0 and not no[w] and h in NN[w]), None)
    if pl is None or pl[0] >= sun: continue
    first += 1; l, w = pl; seen = set().union(*sets[:l + 1]); oth = [int(k) for k in NN[w] if k != h and k >= 0 and not no[k] and int(k) not in seen]
    if not oth: continue
    later15, later30 = set().union(*sets[l + 1:HALF]), set().union(*sets[l + 1:]); T.append(x["family"]); S15.append(h in later15); S30.append(h in later30); O15.append(np.mean([k in later15 for k in oth])); O30.append(np.mean([k in later30 for k in oth])); gap.append(min(sun, len(sets)) - l)
    cum, cs, co = set(), [], []
    for q in range(1, 25):
        if l + q < len(sets): cum |= sets[l + q]; cs.append(float(h in cum)); co.append(float(np.mean([k in cum for k in oth])))
        else: cs.append(cs[-1]); co.append(co[-1])                      # fixed group: a prompt whose layers end keeps its last value
    CURVE.append((cs, co))
iv = lambda v: an.interval(np.array(v, float), T, 95); d = lambda a, b: an.interval(np.array(a, float) - np.array(b, float), T, 99); O = dict(prompts=n, planet_first=first, compared=len(T), sun_follows_to_15=iv(S15), other_neighbors_to_15=iv(O15), difference_15=d(S15, O15), sun_follows_to_30=iv(S30), other_neighbors_to_30=iv(O30), difference_30=d(S30, O30), middle_number_of_layers_between=float(np.median(gap)))
cv = np.array(CURVE, float); T_ = np.array(T); keep = [q for q in range(24) if np.isfinite(cv[:, 0, q]).mean() > .8]; O["curve"] = {"layers_after": [q + 1 for q in keep], **{lab: [an.interval(cv[np.isfinite(cv[:, j, q]), j, q], T_[np.isfinite(cv[:, j, q])], 95, draws=10000) for q in keep] for j, lab in enumerate(("sun", "others"))}}
for k, v in O.items(): k == "curve" or print(f"{k:34s}", v)
json.dump(O, open(os.path.join(P1, "figures", f"p1-planet-then-sun-fixed-{label}.json"), "w"), indent=1)

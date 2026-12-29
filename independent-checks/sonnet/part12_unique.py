"""Replication of parts 1 and 2, written from the Methods section and the reviewers' guide only.
usage: python -I part12.py 7B|13B"""
import sys, json, re
from pathlib import Path
from collections import defaultdict
import numpy as np
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
M = sys.argv[1]
z = np.load(ROOT / f"results/run 5.10/{M}/p1-run510-{M}.npz")
tok = Tokenizer.from_file(str(ROOT.parent / "OLMo-2-7B tokenizer/tokenizer.json"))
facts = {x["name"]: x for x in json.load(open(ROOT / "data/p1-run510-all.json"))["items"]}

forms = [str(w) for w in z["forms"]]
fid = {w: i for i, w in enumerate(forms)}
name, cond, ok, off = [z[k] for k in ("name", "cond", "ok", "offsets")]
token_ids = z["token_ids"]
TOP = z["top"][:, :, :10].copy()
near = z["near20"][:, :10].copy()

nbrs_of = defaultdict(set)            # sun form -> forms that have the sun among their 10 nearest
for p in range(len(forms)):
    for s in near[p]:
        if s >= 0 and s != p:
            nbrs_of[int(s)].add(p)

good = {str(name[i]) for i in range(len(name)) if cond[i] == 0 and ok[i] == 1}
by_family = defaultdict(list)
for n in sorted(good):
    by_family[facts[n]["family"]].append(n)

if M == "7B":
    S, F3, H, W, H2 = 22, 11, 16, (22, 29), (16, 31)
else:
    S, F3, H, W, H2 = 25, 13, 20, (25, 33), (20, 39)
RANGES = {"sens": (0, S), "third": (0, F3), "half": (0, H), "second": H2, "work": W}

_dec = {}
def dec(t):
    if t not in _dec:
        _dec[t] = tok.decode([int(t)], skip_special_tokens=False).strip().lower()
    return _dec[t]

def excluder(sentence, toks):
    words = set(re.findall(r"[^\W\d_]+", sentence.lower()))
    words |= {w + "s" for w in words} | {w[:-1] for w in words if w.endswith("s")}
    tk = {dec(t) for t in toks}
    words |= tk
    pre = {t[:4] for t in tk if len(t) >= 4}
    def ex(f):
        w = forms[f]
        return w in words or (len(w) >= 4 and w[:4] in pre)
    return ex

recs = defaultdict(list)              # cond -> list of per-prompt records
for i in range(len(name)):
    n, c = str(name[i]), int(cond[i])
    if n not in good or c > 1:
        continue
    x = facts[n]
    a, b = off[i], off[i + 1]
    L = b - a
    toks = token_ids[a:b]
    ex = excluder(x["sentences"][c], toks)
    cue = x["cue_tokens"][c]
    top = TOP[a:b]
    pos = {"cue": list(cue), "all": list(range(L)), "last": [L - 1], "before": list(range(min(cue)))}

    # first layer (any token of the position set) at which each form is shown
    first = {}
    for pname, ts in pos.items():
        d = {}
        sub = top[ts]                   # tokens x layers x 10
        for l in range(sub.shape[1]):
            for f in np.unique(sub[:, l]):
                if f >= 0 and int(f) not in d:
                    d[int(f)] = l
        first[pname] = d

    def shown(forms_set, pname, rng):
        lo, hi = RANGES[rng]
        sub = top[pos[pname]][:, lo:hi]
        return bool(np.isin(sub, list(forms_set)).any()) if forms_set else False

    cache = {}
    def shownset(pname, rng):
        if (pname, rng) not in cache:
            lo, hi = RANGES[rng]
            cache[(pname, rng)] = set(np.unique(top[pos[pname]][:, lo:hi]).tolist()) - {-1}
        return cache[(pname, rng)]

    sun = x["hidden"].lower()
    def forms_for(w, planets):
        """itself: the word form; planets: neighbours of the word, not prompt words, not other forms of it"""
        s = fid.get(w)
        if s is None:
            return set()
        if planets:
            return {p for p in nbrs_of[s] if not ex(p) and not (len(w) >= 4 and forms[p][:4] == w[:4])}
        return set() if ex(s) else {s}

    controls = [facts[m]["hidden"].lower() for m in by_family[x["family"]]
                if m != n and facts[m]["hidden"].lower() != sun]
    controls = sorted(set(controls))
    rec = {"name": n, "family": x["family"], "hid": {}, "ctl": {}, "nctl": len(controls)}
    sets = {w: (forms_for(w, False), forms_for(w, True)) for w in set(controls) | {sun}}
    for pname in pos:
        for rng in RANGES:
            have = shownset(pname, rng)
            def vals(w):
                it, pl = sets[w]
                i_ = bool(it & have)
                return np.array([i_, bool(pl & have), i_ or bool(pl & have)], float)
            rec["hid"][(pname, rng)] = vals(sun)
            if controls:
                rec["ctl"][(pname, rng)] = np.mean([vals(w) for w in controls], axis=0)
    # order of hidden word and planets, sensory layers
    it, pl = sets[sun]
    for pname in ("all", "cue"):
        d = first[pname]
        a1 = min([d[f] for f in it if f in d and d[f] < S], default=None)
        a2 = min([d[f] for f in pl if f in d and d[f] < S], default=None)
        if a1 is None and a2 is None: o = "neither"
        elif a1 is None: o = "only planet"
        elif a2 is None: o = "only hidden"
        elif a1 < a2: o = "both, hidden first"
        elif a2 < a1: o = "both, planet first"
        else: o = "same layer"
        rec["order_" + pname] = o
    recs[c].append(rec)

# ---------------- output ----------------
out = {"model": M, "n_prompts": {c: len(r) for c, r in recs.items()},
       "no_control": {c: sum(r["nctl"] == 0 for r in v) for c, v in recs.items()},
       "median_ctl": {c: [float(np.median([r["nctl"] for r in v if r["nctl"]])),
                          min(r["nctl"] for r in v if r["nctl"]), max(r["nctl"] for r in v)] for c, v in recs.items()},
       "topics": len({r["family"] for r in recs[0]}), "share": {}, "order": {}, "ci": {}}
for c, v in recs.items():
    for key in v[0]["hid"]:
        h = 100 * np.mean([r["hid"][key] for r in v], axis=0)
        k = 100 * np.mean([r["ctl"][key] for r in v if r["ctl"]], axis=0)
        out["share"][f"c{c}|{key[0]}|{key[1]}"] = {"itself": [h[0], k[0]], "planet": [h[1], k[1]], "either": [h[2], k[2]]}
for p in ("all", "cue"):
    cnt = defaultdict(int)
    for r in recs[0]:
        cnt[r["order_" + p]] += 1
    out["order"][p] = dict(cnt)

# bootstrap over topics, 10,000 resamples, percentile intervals
fams = sorted({r["family"] for r in recs[0]})
rng_ = np.random.default_rng(1)
draw = rng_.integers(0, len(fams), (10000, len(fams)))
def boot(values, families):
    s = np.zeros(len(fams)); n = np.zeros(len(fams))
    for val, f in zip(values, families):
        s[fams.index(f)] += val; n[fams.index(f)] += 1
    m = 100 * s[draw].sum(1) / n[draw].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
fam0 = [r["family"] for r in recs[0]]
second = {r["name"]: r for r in recs[1]}
for c, v in recs.items():
    fam = [r["family"] for r in v]
    for p, rg in (("cue", "sens"), ("cue", "third"), ("cue", "half"), ("last", "sens"), ("last", "work"), ("last", "second"), ("all", "sens")):
        out["ci"][f"c{c}|{p}|{rg}"] = boot([r["hid"][(p, rg)][0] for r in v], fam)
for rg in ("sens", "third", "half"):
    diff = [r["hid"][("cue", rg)][0] - second[r["name"]]["hid"][("cue", rg)][0] for r in recs[0]]
    out["ci"][f"diff|cue|{rg}"] = [100 * float(np.mean(diff))] + boot(diff, fam0)
(HERE / f"part12-{M}-unique-controls.json").write_text(json.dumps(out, indent=1, default=float))

print(M, "prompts", out["n_prompts"], "no control", out["no_control"], "median ctl", out["median_ctl"], "topics", out["topics"])
for k, v in out["share"].items():
    print(f"{k:18s}" + "  ".join(f"{a} {b[0]:5.1f}/{b[1]:5.1f}" for a, b in v.items()))
for k, v in out["ci"].items():
    print("CI", k, [round(x, 1) for x in v])
print(out["order"])

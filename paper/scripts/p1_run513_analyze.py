"""
Paper 1, run 5.13 (region search): the frozen analysis. Rules and tests: "Run 5.13 - test plan (region search).md".
Region = the first K words of the J-lens list. A word is found if its place is at most K at one or more of the searched tokens and layers. Control words of a prompt: the hidden words of the other correctly completed prompts of the topic, once per fact; words of the prompt and words that begin like a piece of the prompt (same first four letters) count as not found (rule of the paper). For the answers: the one-word answers of these other prompts.
Test sets: 7B = the new prompts, 13B = the prompts of both experiments; "7B first" = first experiment, only a description. Intervals: 10,000 resamples of the topics.
Run it with:  <python> -I scripts/p1_run513_analyze.py ["<folder with 7B/ and 13B/ npz>" "<output json>"]
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); KS = (10, 20, 40, 60, 80, 100, 150, 200, 300, 500, 1000, 2000); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); BIG = 10 ** 9; TK = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); FORMS = set(np.load(os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"))["forms"].astype(str))
def interval(v, t, level=95, seed=513, draws=10000):
    v, t = np.asarray(v, float), np.asarray(t); g = ~np.isnan(v); v, t = v[g], t[g]
    if not len(v): return [float("nan")] * 3
    U = np.unique(t); s = np.array([[v[t == u].sum(), (t == u).sum()] for u in U], float); q = np.random.default_rng(seed).integers(0, len(U), (draws, len(U))); b = s[q, 0].sum(1) / s[q, 1].sum(1); a = (100 - level) / 2; return [round(100 * float(k), 1) for k in (v.mean(), np.percentile(b, a), np.percentile(b, 100 - a))]
class Run:
    """places[layer, token] of any word of the topic for every prompt"""
    def __init__(s, path):
        z = np.load(path); s.name, s.cond, s.off, s.words = z["name"].astype(str), z["cond"], z["offsets"], [str(w) for w in z["words"]]; s.num = {w: i for i, w in enumerate(s.words)}; s.place, s.ids = z["place"], z["token_ids"]; s.N = s.place.shape[0] + 1; pt, pw = z["pair_token"].astype(np.int64), z["pair_word"]; s.row = {(n, int(c)): i for i, (n, c) in enumerate(zip(s.name, s.cond))}; s.a = np.searchsorted(pt, s.off); s.pw = pw
    def prompt(s, n, c):
        """words of the topic and their places: layers x tokens x words"""
        i = s.row[n, c]; a, b = s.a[i], s.a[i + 1]; T = int(s.off[i + 1] - s.off[i]); w = s.pw[a:a + (b - a) // T]; return {int(k): j for j, k in enumerate(w)}, s.place[:, a:b].reshape(s.place.shape[0], T, len(w)).astype(np.int64)
def facts(run, items, good):
    """one entry per correctly completed fact: best place of every word of the topic in every layer, at the cue and at every token"""
    D = []; hw = lambda x: run.num[an.plain(x["hidden"])]; one = lambda x: sorted({run.num[str(q).strip().lower()] for q in x["answers"][0] if re.fullmatch(r"[A-Za-z]+", str(q).strip()) and str(q).strip().lower() in run.num})
    for x in items:
        if x["name"] not in good or (x["name"], 0) not in run.row: continue
        at, P = run.prompt(x["name"], 0); text = set(re.findall("[a-z]+", x["sentences"][0].lower())); text |= {w + "s" for w in text} | {w.rstrip("s") for w in text}; own = hw(x); i = run.row[x["name"], 0]; pc = {TK.decode([int(q)]).strip().lower() for q in run.ids[run.off[i]:run.off[i + 1]]}; st = {w[:4] for w in pc if w.isalpha() and w in FORMS}; ban = [j for k, j in at.items() if (run.words[k] in text or run.words[k][:4] in st) and k != own]; C, E = P[:, x["cue_tokens"][0]].min(1), P.min(1); C[:, ban] = BIG; E[:, ban] = BIG; D.append(dict(name=x["name"], topic=x["family"], h=own, a=[k for k in one(x) if at[k] not in ban and k != own], at=at, cue=C, every=E))
    return D
def analyse(run, D, say=print):
    N = run.N; third, half = round(N / 3), N // 2; t = np.array([d["topic"] for d in D]); R = dict(n=len(D), topics=len(set(t)), layers=dict(third=third, half=half)); others = [[e for e in D if e["topic"] == d["topic"] and e["h"] != d["h"]] for d in D]
    def share(d, o, area, layers, K, key="h"):                                # hidden word found?, share of the control words found
        m = d[area][layers].min(0) if isinstance(layers, slice) else d[area][layers]; return m[d["at"][d["h"]]] <= K, (np.mean([m[d["at"][e["h"]]] <= K for e in o]) if o else np.nan)
    R["regions"] = {}; G = {}
    for area in ("cue", "every"):
        for K in KS: v = np.array([share(d, o, area, slice(0, third), K) for d, o in zip(D, others)], float); G[area, K] = v; R["regions"][f"{area} {K}"] = dict(hidden=interval(v[:, 0], t), control=interval(v[:, 1], t), difference=interval(v[:, 0] - v[:, 1], t))
    for lab, area in (("test 1a (cue)", "cue"), ("test 1b (every token)", "every")): v = (G[area, 100][:, 0] - G[area, 100][:, 1]) - (G[area, 40][:, 0] - G[area, 40][:, 1]); g = interval(v, t); R[lab] = dict(gain=g, passed=bool(g[1] > 0))
    R["layers"] = {str(K): dict(hidden=[], control=[]) for K in (10, 40, 100, 1000)}
    for K in (10, 40, 100, 1000):
        for l in range(half): v = np.array([share(d, o, "cue", l, K) for d, o in zip(D, others)], float); R["layers"][str(K)]["hidden"].append(round(100 * float(v[:, 0].mean()), 1)); R["layers"][str(K)]["control"].append(round(100 * float(np.nanmean(v[:, 1])), 1))
        df = np.array(R["layers"][str(K)]["hidden"]) - np.array(R["layers"][str(K)]["control"]); q = np.flatnonzero(df >= 20); R["layers"][str(K)]["first layer with 20 points"] = int(q[0]) if len(q) else None
    # test 2: one layer before the hidden word is first shown (first ten words) at the cue: where is the answer?
    r2, t2, pl = [], [], {d: dict(hidden=[], answer=[]) for d in (0, 1, 2, 3, 4)}; r3, t3, tie, never = [], [], 0, 0
    for d, o in zip(D, others):
        if not d["a"]: continue
        H = d["cue"][:, d["at"][d["h"]]]; A = d["cue"][:, [d["at"][k] for k in d["a"]]].min(1); s = np.flatnonzero(H[:half] <= 10)
        if len(s) and s[0] > 0:
            f = int(s[0]); c = [min(d["cue"][f - 1, d["at"][k]] for k in e["a"]) <= 100 for e in o if e["a"] and not set(e["a"]) & set(d["a"])]; r2.append([A[f - 1] <= 100, np.mean(c) if c else np.nan]); t2.append(d["topic"]); [(pl[q]["hidden"].append(int(H[f - q])), pl[q]["answer"].append(int(A[f - q]))) for q in pl if f - q >= 0]
        fh, fa = (int(np.flatnonzero(v[:half] <= 100)[0]) if (v[:half] <= 100).any() else 99 for v in (H, A))
        if fh == fa == 99: never += 1
        elif fh == fa: tie += 1
        else: r3.append(fh < fa); t3.append(d["topic"])
    r2 = np.array(r2, float).reshape(-1, 2); g = interval(r2[:, 0] - r2[:, 1], t2); R["test 2 (the answer is near)"] = dict(n=len(r2), answer=interval(r2[:, 0], t2), other_answers=interval(r2[:, 1], t2), difference=g, passed=bool(g[0] >= 10 and g[1] > 0)); R["places before the first appearance"] = {str(k): {w: float(np.median(v)) for w, v in q.items() if v} for k, q in pl.items()}
    g = interval(r3, t3); R["test 3 (order)"] = dict(n=len(r3), hidden_first=g, same_layer=tie, neither=never, passed=bool(g[1] > 50)); return R
def main(folder, out):
    items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); O = {}; old = {"7B first": os.path.expanduser("~/Library/Caches/my-studies-tmp/p1/on59b/p1-run510-7B.npz"), "7B": os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz"), "13B": os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz")}
    for lab, f in old.items():
        run = Run(os.path.join(folder, f"p1-run513-{lab.split()[0]}.npz")); z = np.load(f); nm, cd, ok, off, pc = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["place"]; good = {n for n, c, k in zip(nm, cd, ok) if c == 0 and k == 1}; use = [x for x in items if lab == "13B" or (x["set"] == "old59") == (lab == "7B first")]; same = tot = 0
        for i in np.flatnonzero(cd == 0):
            x = next(q for q in use if q["name"] == nm[i]) if any(q["name"] == nm[i] for q in use) else None
            if x is None or (nm[i], 0) not in run.row: continue
            at, P = run.prompt(nm[i], 0); a = P[:, :, at[run.num[an.plain(x["hidden"])]]].T; b = pc[off[i]:off[i + 1], :a.shape[1]]; same += int((np.abs(a - b) <= np.maximum(1, .01 * b)).sum()); tot += a.size
        D = facts(run, use, good); O[lab] = analyse(run, D); O[lab]["places as in run 5.10 (within 1% or 1 place)"] = round(100 * same / max(tot, 1), 2); r = O[lab]; print(f"\n##### {lab}: {r['n']} prompts, {r['topics']} topics | hidden-word places as in the earlier run: {O[lab]['places as in run 5.10 (within 1% or 1 place)']}%")
        for area in ("cue", "every"): print(f"  region, {area}:", "; ".join(f"{K}: {r['regions'][f'{area} {K}']['hidden'][0]} / {r['regions'][f'{area} {K}']['control'][0]} = {r['regions'][f'{area} {K}']['difference'][0]}" for K in KS))
        [print(f"  {k}:", v) for k, v in r.items() if k.startswith("test")]; print("  first layer with 20 points:", {K: v["first layer with 20 points"] for K, v in r["layers"].items()}, "\n  median places before the first appearance:", r["places before the first appearance"])
    json.dump(O, open(out, "w"), indent=1); return O
if __name__ == "__main__": main(*(sys.argv[1:3] if len(sys.argv) > 2 else (os.path.join(P1, "results", "run 5.13"), os.path.join(P1, "figures", "p1-run513-analysis.json"))))

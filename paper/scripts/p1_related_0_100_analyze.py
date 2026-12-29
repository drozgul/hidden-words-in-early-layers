"""
Paper 1 (27 Dec 2026, exploratory): analysis of the scores from 0 to 100 for the words at the name. Written before any score was opened. Plan: "Words at the name, 0 to 100 - plan (frozen).md".
Score = mean of both judges (N = 0 if the other judge gave a number; N from both = no meaning). Related = 45 or more. Words of the prompt and their forms (rule of the paper) are a group of their own.
Run it with:  <python> -I scripts/p1_related_0_100_analyze.py [test|preview]        "test" uses random scores (no judge file is opened), "preview" only the scores of Sonnet (for a preview of the page). Writes figures/p1-related-0-100.json and results/words at the name 0 to 100/scores.json
"""
import glob, json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
PREV = "preview" in sys.argv[1:]; TEST = "test" in sys.argv[1:] or PREV; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(P1, "results", "words at the name 0 to 100"); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); EARLY = {"7B": range(6, 11), "13B": range(7, 13)}
S = json.load(open(os.path.join(D, "lists.json"), encoding="utf8")); JU = ("sonnet",) * 2 if PREV else ("fable", "sonnet"); ANS = {}
if TEST and not PREV: rng = np.random.default_rng(1); ANS = {j: {e["id"]: {str(n): ("N" if rng.random() < .3 else str(int(rng.integers(0, 101)))) for n in e["number"].values()} for e in S} for j in JU}
else:
    for j in JU:
        ANS[j] = {}
        for f in sorted(glob.glob(os.path.join(D, f"judge-{j}-batch-*.json"))):
            for i, b in json.load(open(f, encoding="utf8"))["answers"].items(): ANS[j][i] = dict(q.split(":") for v in b.values() for q in v.split())
T = np.array([e["topic"] for e in S]); U = sorted(set(T)); Wt = np.random.default_rng(20261227).multinomial(len(U), np.ones(len(U)) / len(U), 10000)
def ci(a, b=None):                                                          # mean over prompts (or ratio of sums a/b) with a 95% bootstrap over topics
    a = np.asarray(a, float); b = np.ones(len(a)) if b is None else np.asarray(b, float); g = ~np.isnan(a); A = np.array([a[g & (T == u)].sum() for u in U]); B = np.array([b[g & (T == u)].sum() for u in U]); s = (Wt @ A) / np.maximum(Wt @ B, 1e-9); return [round(float(v), 4) for v in (A.sum() / max(B.sum(), 1e-9), *np.percentile(s, [2.5, 97.5]))]
MAP = {}
for m in ("7B", "13B"): q = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); f = [str(w) for w in q["forms"]]; nn = q["near20"][:, :10]; MAP[m] = dict(num={w: i for i, w in enumerate(f)}, forms=f, near={f[i]: [f[k] for k in nn[i]] for i in np.flatnonzero(nn[:, 0] >= 0)})
items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; R, pairs = [], []
for e in S:
    sc = {}
    for k, n in e["number"].items():
        v = [ANS[j][e["id"]][str(n)] for j in JU]; w = [None if x == "N" else float(x) for x in v]; sc[k] = None if w[0] is None and w[1] is None else ((w[0] or 0) + (w[1] or 0)) / 2; pairs.append((w[0], w[1]))
    e["score"] = sc; txt = e["text"].lower(); r = dict(id=e["id"], cue=e["cue"], hidden=e["hidden"], topic=e["topic"], text=e["text"], control=[sc[k] for k in e["control"]], models={}); hid = an.plain(e["hidden"]).lower(); toks = [tk.decode([int(t)]).strip().lower() for t in tk.encode(e["text"]).ids]
    for m in ("7B", "13B"):
        num, near = MAP[m]["num"], MAP[m]["near"]; pw = {v for w in re.findall("[a-z]+", txt) for v in (w, w + "s", w.rstrip("s")) if v in num}; roots = {w[:4] for w in toks if w.isalpha() and w in num}; ban = lambda k: k != hid and (k in pw or (k.isalpha() and k[:4] in roots and k in num) or k in toks); step = lambda k: k in near and not ban(k) and k[:4] != hid[:4]; pl = lambda k: step(k) and hid in near[k]
        kind = lambda k: "Sun" if k == hid else "prompt" if ban(k) else "form" if k[:4] == hid[:4] and len(k) >= 4 else "planet" if pl(k) else "moon" if step(k) and any(pl(y) for y in near[k]) else "other" if k in near else "off the map"
        M = e["models"][m]; r["models"][m] = {w: [[(k, s, p, sc.get(k), kind(k)) for k, s, p in l] for l in M[w]] for w in ("name", "last")}; r["models"][m]["periphery"] = {int(l): [(k, s, p, sc.get(k), kind(k)) for k, s, p in v] for l, v in M["periphery"].items()}; r["models"][m]["place"] = {"name": M["place_name"], "last": M["place_last"]}
    r["by word"] = sc; R.append(r)
rel = lambda w: w[4] != "prompt" and w[3] is not None and w[3] >= 45; grp = lambda w: "word of the prompt" if w[4] == "prompt" else "no meaning" if w[3] is None else "close" if w[3] >= 75 else "medium" if w[3] >= 45 else "far" if w[3] >= 15 else "unrelated"; GR = ("close", "medium", "far", "unrelated", "no meaning", "word of the prompt"); O = dict(prompts=len(R), topics=len(U), words=sum(len(e["number"]) for e in S), test=TEST); per = lambda l: 10 / max(len(l), 1)
a, b = (np.array([p[k] or 0 for p in pairs]) for k in (0, 1)); x, y = a >= 45, b >= 45; po = np.mean(x == y); pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean()); O["judges"] = dict(correlation=round(float(np.corrcoef(a, b)[0, 1]), 3), kappa_related=round(float((po - pe) / (1 - pe)), 3), no_meaning_agree=round(float(np.mean([(p[0] is None) == (p[1] is None) for p in pairs])), 3))
c = [[v is not None and v >= 45 for v in r["control"]] for r in R]; pc = float(np.mean(c)); O["control words related"] = ci([np.sum(v) for v in c], [len(v) for v in c])
for m in ("7B", "13B"):
    L = len(R[0]["models"][m]["name"]); q = O[m] = {}; q["by layer"] = {w: [{g: round(float(np.mean([per(r["models"][m][w][l]) * sum(grp(z) == g for z in r["models"][m][w][l]) for r in R])), 2) for g in GR} for l in range(L)] for w in ("name", "last")}
    E = EARLY[m]; q["early layers"] = [E[0], E[-1]]
    for w in ("name", "last"): q[f"1. related words among ten, {w}, early"] = ci([np.mean([per(r["models"][m][w][l]) * sum(rel(z) for z in r["models"][m][w][l]) for l in E]) for r in R]); q[f"1b. without the hidden word, {w}, early"] = ci([np.mean([per(r["models"][m][w][l]) * sum(rel(z) and z[4] != "Sun" for z in r["models"][m][w][l]) for l in E]) for r in R]); q[f"1c. words of the prompt among ten, {w}, early"] = ci([np.mean([per(r["models"][m][w][l]) * sum(z[4] == "prompt" for z in r["models"][m][w][l]) for l in E]) for r in R]); q[f"1d. lists with at least one related word, {w}, early"] = ci([np.mean([any(rel(z) for z in r["models"][m][w][l]) for l in E]) for r in R])
    for lab, ls in (("all layers", range(L)), ("early", E)):
        for kd in ("Sun", "planet", "moon", "other", "off the map", "form"):
            n, g, su = [], [], []
            for r in R: W = {z[0]: z for l in ls for z in r["models"][m]["name"][l] if z[4] == kd}; n.append(len(W)); g.append(sum(z[3] is not None and z[3] >= 45 for z in W.values())); su.append(sum(z[3] or 0 for z in W.values()))
            if sum(n): q[f"2. {kd}, {lab}"] = dict(words=int(sum(n)), related=ci(g, n), mean_score=round(sum(su) / sum(n), 1))
    cen = [[z for l in E for z in r["models"][m]["name"][l] if z[4] != "prompt"] for r in R]; pe_ = [[z for l in E for z in r["models"][m]["periphery"][l] if z[4] != "prompt"] for r in R]; f = lambda v: np.array([[sum(rel(z) for z in s), len(s)] for s in v], float); A, B = f(cen), f(pe_); q["3. share related, center"] = ci(A[:, 0], A[:, 1]); q["3. share related, periphery"] = ci(B[:, 0], B[:, 1]); sA, sB = (np.array([[v[T == u, k].sum() for k in (0, 1)] for u in U]) for v in (A, B)); d = (Wt @ sA[:, 0]) / (Wt @ sA[:, 1]) - (Wt @ sB[:, 0]) / (Wt @ sB[:, 1]); q["3. center minus periphery"] = [round(float(v), 4) for v in (A[:, 0].sum() / A[:, 1].sum() - B[:, 0].sum() / B[:, 1].sum(), *np.percentile(d, [2.5, 97.5]))]
    no, yes, ex, sun = [], [], [], []
    for r in R:
        z0 = [l for l in E if not any(rel(z) for z in r["models"][m]["name"][l])]; P = [r["models"][m]["periphery"][l] for l in z0]; no.append(len(z0)); yes.append(sum(any(rel(z) for z in p) for p in P)); sun.append(sum(any(z[4] == "Sun" for z in p) for p in P)); ex.append(sum(1 - (1 - pc) ** sum(z[4] != "prompt" and z[0] in next(e for e in S if e["id"] == r["id"])["number"] for z in p) for p in P))
    q["4. lists without a related word in the center"] = [int(sum(no)), len(R) * len(E)]; q["4. periphery contains a related word"] = ci(yes, no); q["4. expected from the control words"] = round(sum(ex) / max(sum(no), 1), 4); q["4. periphery contains the hidden word"] = ci(sun, no)
if TEST: C_ = os.path.expanduser("~/Library/Caches/my-studies-tmp/p1/novelty3"); json.dump(O, open(os.path.join(C_, "related-test.json"), "w")); json.dump(R, open(os.path.join(C_, "scores-test.json"), "w", encoding="utf8"), ensure_ascii=False)
for r in R:                                                                  # control: the hidden word stands in a list exactly when its saved place is 10 or better
    for m in r["models"].values():
        for w in ("name", "last"): assert all(any(z[4] == "Sun" for z in l) == (m["place"][w][i] <= 10) for i, l in enumerate(m[w])), (r["cue"], w)
if not TEST: json.dump(O, open(os.path.join(P1, "figures", "p1-related-0-100.json"), "w"), indent=1); json.dump(R, open(os.path.join(D, "scores.json"), "w", encoding="utf8"), ensure_ascii=False)
print(json.dumps({k: v for k, v in O.items() if k not in ("7B", "13B")}, indent=0))
for m in ("7B", "13B"): print("\n" + m); [print("  ", k, v) for k, v in O[m].items() if k != "by layer"]; print("   by layer, name:", [round(v["close"] + v["medium"], 1) for v in O[m]["by layer"]["name"]]); print("   by layer, last:", [round(v["close"] + v["medium"], 1) for v in O[m]["by layer"]["last"]])

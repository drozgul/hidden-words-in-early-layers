"""
Paper 1: tests the analysis of run 5.13 (p1_run513_analyze.py) with invented places. Part 1: the same results as a slow, simple calculation of its own (no shared code). Part 2: planted effects must be found, and data without effects must not pass the tests. Part 3: with the real saved lists of run 5.10 (first 40 words), the program must give the control words of Table S16 (cue 6.9 / 8.3%, every token 11.0 / 14.5% with 40 words).
Run it with:  <python> -I scripts/p1_run513_test_synthetic.py "<scratch folder>"
"""
import json, os, re, sys, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); S = sys.argv[1]; os.makedirs(S, exist_ok=True); q = types.ModuleType("q"); q.__file__ = os.path.join(P1, "scripts", "p1_run513_analyze.py"); exec(compile(open(q.__file__, encoding="utf8").read(), "q", "exec"), q.__dict__); nb = json.load(open(os.path.join(P1, "p1_run513_colab.ipynb"), encoding="utf8")); c = "".join(nb["cells"][2]["source"]); import base64, gzip
I = json.loads(gzip.decompress(base64.b64decode(re.search(r'b64decode\("([^"]+)"', c).group(1)))); PR, WORDS = I["prompts"], I["words"]; items = q.an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); BY = {x["name"]: x for x in items}
def make(path, NL, rule, rng):
    off = np.cumsum([0] + [len(p["ids"]) for p in PR]); pt = np.concatenate([np.repeat(np.arange(off[i], off[i + 1]), len(p["w"])) for i, p in enumerate(PR)]); pw = np.concatenate([np.tile(p["w"], len(p["ids"])) for p in PR]); pl = []
    for i, p in enumerate(PR): A = rng.integers(1, 100279, (NL - 1, len(p["ids"]), len(p["w"]))); rule(A, p, rng); pl.append(A.reshape(NL - 1, -1))
    np.savez(path, name=np.array([p["n"] for p in PR]), cond=np.array([p["c"] for p in PR]), offsets=off, words=np.array(WORDS), token_ids=np.concatenate([p["ids"] for p in PR]), pair_token=pt, pair_word=pw, place=np.concatenate(pl, 1).astype(np.uint32))
def climb(gain, answer):                                                       # the hidden word climbs; `gain`: controls stay far (True) or climb, too (False); `answer`: "near", "first" or "far"
    def rule(A, p, rng):
        L = A.shape[0]; f = int(rng.integers(5, 10)); w = p["w"]; h = w.index(p["h"]); t = p["cue"][-1]
        for l in range(L): A[l, t, h] = max(1, int(10 ** (4.5 - 3.8 * min(1, l / f)) * rng.uniform(.5, 1.5))) if l < f else int(rng.integers(1, 11))
        if gain and rng.random() < .45: A[:, t, h] = np.maximum(A[:, t, h], rng.integers(45, 96))          # these hidden words never come closer than places 45 to 95
        if not gain and L > f:
            for j in rng.choice(len(w), max(1, len(w) // 3), replace=False):
                if j != h: A[f - 1, t, j] = int(rng.integers(41, 101))
        for a in p["a"]:
            j = w.index(a)
            if j != h and answer != "far": g = f + (0 if answer == "near" else -3); A[max(0, g - 1):, t, j] = rng.integers(20, 95, (L - max(0, g - 1),))
    return rule
ok = True; say = lambda n, g: print("ok   " if g else "WRONG", n)
for lab, rule, want in (("everything planted", climb(True, "near"), dict(gain=True, near=True, order=True)), ("controls climb, answer far", climb(False, "far"), dict(gain=False, near=False, order=True)), ("answer first", climb(True, "first"), dict(gain=True, near=True, order=False))):
    f = os.path.join(S, "p1-run513-7B.npz"); make(f, 32, rule, np.random.default_rng(3)); run = q.Run(f); good = {x["name"] for k, x in enumerate(items) if k % 5}; D = q.facts(run, items, good); R = q.analyse(run, D); got = dict(gain=R["test 1a (cue)"]["passed"], near=R["test 2 (the answer is near)"]["passed"], order=R["test 3 (order)"]["passed"]); g = got == want; ok &= g; say(f"{lab}: {got}", g)
    if lab == "everything planted":                                            # slow calculation of its own
        z = np.load(f); W = z["words"].astype(str).tolist(); use = [x for x in items if x["name"] in good]; hid = {x["name"]: re.sub("[^a-z]", "", x["hidden"].lower()) for x in items}; tab = {}
        for i, (n, cd) in enumerate(zip(z["name"].astype(str), z["cond"])):
            if cd == 0 and n in good: m = (z["pair_token"] >= z["offsets"][i]) & (z["pair_token"] < z["offsets"][i + 1]); tab[n] = (z["pair_token"][m] - z["offsets"][i], z["pair_word"][m], z["place"][:, m])
        H40, C40, H100, C100 = [], [], [], []
        for x in use:
            tt, ww, pp = tab[x["name"]]; low = re.findall("[a-z]+", x["sentences"][0].lower()); no = set(low) | {w + "s" for w in low} | {w.rstrip("s") for w in low}; pcs = [q.TK.decode([int(k)]).strip().lower() for p in PR if p["n"] == x["name"] and p["c"] == 0 for k in p["ids"]]; stems = {w[:4] for w in pcs if w.isalpha() and w in q.FORMS}; no |= {w for w in WORDS if w[:4] in stems}; cue = np.isin(tt, x["cue_tokens"][0]); best = lambda w: int(pp[:11, cue & (ww == W.index(w))].min()) if w == hid[x["name"]] or w not in no else 10 ** 9; o = [hid[e["name"]] for e in use if e["family"] == x["family"] and hid[e["name"]] != hid[x["name"]]]; b = {w: best(w) for w in {hid[x["name"]], *o}}
            for K, h, c_ in ((40, H40, C40), (100, H100, C100)): h.append(b[hid[x["name"]]] <= K); c_.append(np.mean([b[w] <= K for w in o]) if o else np.nan)
        mine = [round(100 * float(np.nanmean(v)), 1) for v in (H40, C40, H100, C100)]; prog = [R["regions"]["cue 40"]["hidden"][0], R["regions"]["cue 40"]["control"][0], R["regions"]["cue 100"]["hidden"][0], R["regions"]["cue 100"]["control"][0]]; g = np.allclose(mine, prog, atol=.051); ok &= g; say(f"slow calculation {mine}, program {prog}", g)
for m, size, want in (("7B", 32, (81.8, 6.9, 82.3, 11.0)), ("13B", 40, (76.0, 8.3, 77.6, 14.5))):
    z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); num = {w: k for k, w in enumerate(z["forms"].astype(str))}; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; top, off = z["top"], z["offsets"]; ids = np.array([num[w] for w in WORDS])
    def rule(A, p, rng):
        A[:] = 10 ** 5
        if (p["n"], p["c"]) in row:
            i = row[p["n"], p["c"]]; T = top[off[i]:off[i + 1]]
            for j, w in enumerate(p["w"]): hit = T == ids[w]; A[:, :, j] = np.where(hit.any(2), hit.argmax(2) + 1, 10 ** 5).T[:A.shape[0]]
    f = os.path.join(S, f"p1-run513-{m}.npz"); make(f, size, rule, np.random.default_rng(1)); good = {str(n) for n, c, k in zip(z["name"], z["cond"], z["ok"]) if c == 0 and k == 1}; run = q.Run(f); R = q.analyse(run, q.facts(run, [x for x in items if m == "13B" or x["set"] != "old59"], good)); got = tuple(R["regions"][f"{a} 40"][k][0] for a in ("cue", "every") for k in ("hidden", "control")); g = np.allclose(got, want, atol=.05); ok &= g; say(f"{m}, real lists of run 5.10, 40 words: {got}, Table S16 {want}", g)
print("ALL TESTS PASSED" if ok else "FAILED")

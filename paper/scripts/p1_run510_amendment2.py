"""
Paper 1, run 5.10, amendment 2: four more tests, found in the 7B results and fixed BEFORE the 13B read any prompt. Planned tests for the 13B, exploratory for the 7B. Definitions: "Run 5.10 - amendment 2 (13B).md".
  7   from a planet to the hidden word      8   landmark: does an early planet announce the hidden word?      9   prompts with a wrong answer      10   at the name: hidden word before the answer
Run it with:  <python> -I scripts/p1_run510_amendment2.py 7B|13B "<run folder>"       Writes p1-run510-<model>-amendment2.json and .txt into the run folder
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer

model, run = sys.argv[1:3]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; dec = lambda k: memo.setdefault(k, tk.decode([k]))
z = {k: v for k, v in np.load(os.path.join(run, f"p1-run510-{model}.npz")).items()}; items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); n = int(z["n_layers"]); half = n // 2; mark = round(8 * n / 32); forms = [str(f) for f in z["forms"]]; num = {f: i for i, f in enumerate(forms)}; stem = np.array([f[:4] for f in forms]); NN = z["near20"][:, :10]; row = {(str(a), int(c)): i for i, (a, c) in enumerate(zip(z["name"], z["cond"]))}; F = []; NEVER = 99
for x in items:                                                              # one line per prompt completed correctly
    i = row.get((x["name"], 0))
    if i is None or z["ok"][i] != 1: continue
    a, b = z["offsets"][i], z["offsets"][i + 1]; L = z["top"][a:b, :, :10]; h = num[an.plain(x["hidden"])]; ban = np.zeros(len(forms), bool); ban[[num[v] for q in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()) for v in (q, q + "s", q.rstrip("s")) if v in num]] = True
    pc = {dec(int(t)).strip().lower() for t in z["token_ids"][a:b]}; no = ban | np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]) | (stem == stem[h]); planet = (NN == h).any(1) & ~no; sets = []
    for l in range(n - 1): w = np.unique(L[:, l]); sets.append(set(w[w >= 0].tolist()))
    sun = next((l for l, s in enumerate(sets) if h in s), NEVER); pl = next((l for l, s in enumerate(sets) if any(planet[k] for k in s)), NEVER); d = dict(topic=x["family"], sun=sun, planet=pl, follow=None, order=None)
    if pl < min(half, sun):                                                  # test 7: the first planet (the smallest word number, if there are several in this layer)
        w = min(k for k in sets[pl] if planet[k]); seen = set().union(*sets[:pl + 1]); other = [int(k) for k in NN[w] if k >= 0 and k != h and not no[k] and int(k) not in seen]; later = set().union(set(), *sets[pl + 1:half])
        if other: d["follow"] = (float(h in later), float(np.mean([k in later for k in other])))
    A = {num[str(q).strip().lower()] for q in x["answers"][0] if re.fullmatch(r"[A-Za-z]+", str(q).strip()) and str(q).strip().lower() in num}
    if A: C = L[x["cue_tokens"][0]]; first = lambda S: next((l for l in range(n - 1) if np.isin(C[:, l], list(S)).any()), NEVER); u, v = first({h}), first(A); d["order"] = float(u < v) - float(v < u)
    F.append(d)
out, lines = {"n": len(F), "landmark": mark}, []; say = lambda s: (lines.append(s), print(s)); f = lambda v: f"{v[0]:+.1f} ({v[1]:+.1f} to {v[2]:+.1f})"; say(f"RUN 5.10, AMENDMENT 2 · OLMo-2-{model}-Instruct · {'planned before the reading' if model == '13B' else 'exploratory (the tests were found here)'} · {len(F)} prompts completed correctly · 99% intervals")
G = [d for d in F if d["follow"]]; t = np.array([d["topic"] for d in G]); V = np.array([d["follow"] for d in G]); d7 = an.interval(V[:, 0] - V[:, 1], t, 99); ok7 = bool(len(G) >= 50 and d7[0] >= 20 and d7[1] > 0); out["7"] = dict(n=len(G), hidden=an.interval(V[:, 0], t, 95), others=an.interval(V[:, 1], t, 95), difference=d7, passed=ok7)
say(f"TEST 7   from a planet to the hidden word, n {len(G)}: hidden word follows in {out['7']['hidden'][0]:.1f}%, the planet's other neighbors in {out['7']['others'][0]:.1f}%, {f(d7)}   {'PASS' if ok7 else 'NOT PASSED'}")
S, P, T = (np.array([d[k] for d in F]) for k in ("sun", "planet", "topic")); names = sorted(set(T)); at = {k: np.flatnonzero(T == k) for k in names}; rng = np.random.default_rng(510)
def two(ix): r, g, s = S[ix] > mark, P[ix] <= mark, S[ix] < half; return (s[r & g].mean() if (r & g).any() else np.nan), (s[r & ~g].mean() if (r & ~g).any() else np.nan)
al = np.arange(len(F)); a, b = two(al); D = [np.subtract(*two(np.concatenate([at[names[k]] for k in rng.integers(0, len(names), len(names))]))) for _ in range(10000)]; lo, hi = np.nanpercentile(D, [.5, 99.5]); d8 = [100 * (a - b), 100 * lo, 100 * hi]; n1, n0 = int(((S > mark) & (P <= mark)).sum()), int(((S > mark) & (P > mark)).sum()); ok8 = bool(min(n1, n0) >= 25 and d8[0] >= 10 and d8[1] > 0)
out["8"] = dict(n_planet=n1, n_none=n0, planet=100 * a, none=100 * b, difference=d8, difference95=[d8[0], *(100 * np.nanpercentile(D, [2.5, 97.5])).tolist()], passed=ok8); say(f"TEST 8   landmark at layer {mark}, hidden word not shown yet: it appears by layer {half - 1} in {100 * a:.1f}% if a planet was shown (n {n1}), in {100 * b:.1f}% if not (n {n0}), {f(d8)}   {'PASS' if ok8 else 'NOT PASSED'}")
z2 = dict(z); z2["ok"] = np.where(z["ok"] == 1, 0, 1); W = an.facts_table(z2, items, dec); v, t = an.early(W, 0, "half"); c = ~np.isnan(v[:, 1, 0]); d9 = an.interval((v[:, 0, 0] - v[:, 1, 0])[c], t[c], 99); ok9 = bool(len(W) >= 50 and d9[0] >= 30 and d9[1] > 0); out["9"] = dict(n=len(W), hidden=an.interval(v[:, 0, 0], t, 95), control=an.interval(v[c, 1, 0], t[c], 95), difference=d9, passed=ok9)
say(f"TEST 9   prompts with a wrong answer, n {len(W)}: hidden word itself early {out['9']['hidden'][0]:.1f}%, control words {out['9']['control'][0]:.1f}%, {f(d9)}   {'PASS' if ok9 else 'NOT PASSED'}")
Q = [d for d in F if d["order"] is not None]; o = np.array([d["order"] for d in Q]); d10 = an.interval(o, np.array([d["topic"] for d in Q]), 99); ok10 = bool(len(Q) >= 100 and d10[0] >= 20 and d10[1] > 0); out["10"] = dict(n=len(Q), hidden_first=int((o > 0).sum()), answer_first=int((o < 0).sum()), difference=d10, passed=ok10)
say(f"TEST 10  at the name, one-word answers, n {len(Q)}: hidden word first in {int((o > 0).sum())}, answer first in {int((o < 0).sum())}, {f(d10)}   {'PASS' if ok10 else 'NOT PASSED'}")
json.dump(out, open(os.path.join(run, f"p1-run510-{model}-amendment2.json"), "w"), indent=1); open(os.path.join(run, f"p1-run510-{model}-amendment2.txt"), "w").write("\n".join(lines) + "\n")

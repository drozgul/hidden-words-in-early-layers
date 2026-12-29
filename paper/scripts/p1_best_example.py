"""
Paper 1 (28 Dec 2026; question of the author). Searches all 677 facts for the clearest example for Figure 1, with fixed criteria, in BOTH models (first ten words of the J-lens, as in the main analysis):
  needed: the prompt was completed correctly; no mark for a shortcut and no doubt in the fact checks; the hidden word is shown at the cue in the first third of the layers; it is not shown before the cue in the first half; it is shown at the last token in the second half; the answer is not shown at the cue before the hidden word.
  order: number of layers of the first third in which the hidden word is shown at the cue (sum of the shares in both models), then the planets shown there.
Run it with:  <python> -I scripts/p1_best_example.py       Writes figures/p1-best-example.json
"""
import json, os, re, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); IT = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; ROW = {r["id"]: r for r in json.load(open(os.path.join(P1, "figures", "p1-supp-table1-rows.json"), encoding="utf8"))}
an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
SRC = {"7B": [os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz"), os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz")], "13B": [os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz")]}; THIRD, HALF = {"7B": 11, "13B": 13}, {"7B": 16, "13B": 20}; O = {}
def run(v):
    best = cur = 0
    for q in v: cur = cur + 1 if q else 0; best = max(best, cur)
    return best
for m, files in SRC.items():
    for f in files:
        z = np.load(f); F = z["forms"].astype(str); num = {w: k for k, w in enumerate(F)}; NN = z["near20"][:, :10]; N, C, off, top, place, ok = z["name"].astype(str), z["cond"], z["offsets"], z["top"], z["place"], z["ok"]; idx = {(n, int(c)): i for i, (n, c) in enumerate(zip(N, C))}
        for n in sorted(set(N)):
            x = IT[n]; h = num.get(an.plain(x["hidden"])); i, j = idx[n, 0], idx.get((n, 1))
            if h is None: continue
            a, b = off[i], off[i + 1]; P, T = place[a:b], top[a:b, :, :10]; cue = [t for t in x["cue_tokens"][0]]; S = P <= 10; Lt, Lh = THIRD[m], HALF[m]; A = {num[w] for q in x["answers"][0] for w in re.findall(r"[a-z]+", str(q).lower()) if w in num and len(w) > 2} - {h}
            at = S[cue].any(0); ans = np.isin(T, list(A)) if A else np.zeros(T.shape, bool); ac, al = ans[cue].any((0, 2)), ans[-1].any(1); fst = lambda v: int(np.flatnonzero(v)[0]) if v.any() else None; root = F[h][:4]; text = x["sentences"][0].lower()
            pl = {}
            for t in cue:
                for l in range(Lt):
                    for k in T[t, l]:
                        k = int(k)
                        if k >= 0 and h in NN[k] and F[k][:4] != root and F[k] not in text: pl.setdefault(F[k], l); pl[F[k]] = min(pl[F[k]], l)
            r = dict(ok=bool(ok[i] == 1), third=int(at[:Lt].sum()), run=max(run(S[t, :Lt]) for t in cue), first=fst(at), half=int(at[:Lh].sum()), before=bool(S[1:cue[0], :Lh].any()), after=fst(S[cue[-1] + 1:-1].any(0)) if cue[-1] + 1 < b - a - 1 else None, last=fst(S[-1]), last_n=int(S[-1, Lh:].sum()), ans_cue=fst(ac), ans_last=fst(al), planets=dict(sorted(pl.items(), key=lambda v: v[1])))
            if j is not None: c, d = off[j], off[j + 1]; q = x["cue_tokens"][1]; r.update(ok2=bool(ok[j] == 1), no_cue=fst((place[c:d][q] <= 10).any(0)), no_last_n=int((place[c:d][-1, Lh:] <= 10).sum()))
            O.setdefault(n, {})[m] = r
def good(n):
    d = O[n]; x = IT[n]
    return len(d) == 2 and not x["flags"] and not ROW[n]["doubt"] and all(r["ok"] and r["third"] and not r["before"] and r["last"] is not None and r["last_n"] and (r["ans_cue"] is None or r["ans_cue"] >= r["first"]) for r in d.values())
G = sorted((n for n in O if good(n)), key=lambda n: -(O[n]["7B"]["third"] / 11 + O[n]["13B"]["third"] / 13 + .01 * sum(len(r["planets"]) for r in O[n].values())))
json.dump(dict(all=O, good=G), open(os.path.join(P1, "figures", "p1-best-example.json"), "w"), indent=0); print(len(O), "facts;", sum(all(r["ok"] for r in d.values()) and len(d) == 2 for d in O.values()), "correct in both models;", len(G), "fulfil all criteria\n")
def show(n):
    x = IT[n]; print(f"{x['cue']} > {x['hidden']} > {x['answers'][0][0]} | {x['sentences'][0][6:].strip()}")
    for m, r in O[n].items(): print(f"    {m}: ok {r['ok']}, cue: first layer {r['first']}, {r['third']} layers in the first third (run {r['run']}), before the cue {r['before']}, last token from {r['last']} ({r['last_n']}), answer: cue {r['ans_cue']}, last {r['ans_last']} | not needed: cue {r.get('no_cue')}, last token {r.get('no_last_n')} layers | planets", dict(list(r["planets"].items())[:7]))
print("TODAY'S EXAMPLE"); show("twostep4-portugal"); print("\nBEST")
for n in G[:26]: show(n)

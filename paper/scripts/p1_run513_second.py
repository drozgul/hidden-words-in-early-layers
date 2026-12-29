"""
Paper 1, run 5.13: second calculation of the tests with separate code (written before the results were known; no function of p1_run513_analyze.py is used). Pandas-like tables are avoided: plain loops over the prompts.
Run it with:  <python> -I scripts/p1_run513_second.py       Compares with figures/p1-run513-analysis.json
"""
import collections, json, os, re
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ITEMS = json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]; REF = json.load(open(os.path.join(P1, "figures", "p1-run513-analysis.json"))); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); low = lambda s: re.sub("[^a-z]", "", s.lower()); good = {}
for lab, f in (("7B", os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz")), ("13B", os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"))): z = np.load(f); good[lab] = {str(a) for a, c, k in zip(z["name"], z["cond"], z["ok"]) if c == 0 and k == 1}
ALL = set(np.load(os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"))["forms"].astype(str)); fine = True
def boot(values, topics, seed):                                                # resamples whole topics; other random numbers than the first program
    by = collections.defaultdict(list); [by[t].append(v) for v, t in zip(values, topics) if v == v]; S = np.array([[sum(v), len(v)] for v in by.values()], float); r = np.random.default_rng(seed); d = r.multinomial(len(S), np.ones(len(S)) / len(S), 20000) @ S; b = 100 * d[:, 0] / d[:, 1]; return 100 * S[:, 0].sum() / S[:, 1].sum(), np.percentile(b, 2.5), np.percentile(b, 97.5)
for m, third, half in (("7B", 11, 16), ("13B", 13, 20)):
    z = np.load(os.path.join(P1, "results", "run 5.13", f"p1-run513-{m}.npz")); W = z["words"].astype(str); place, pt, pw, off, ids = z["place"], z["pair_token"], z["pair_word"], z["offsets"], z["token_ids"]; idx = {(str(a), int(c)): i for i, (a, c) in enumerate(zip(z["name"], z["cond"]))}; T = {}
    for x in ITEMS:
        if x["name"] in good[m]:
            i = idx[x["name"], 0]; a, b = np.searchsorted(pt, [off[i], off[i + 1]]); n = int(off[i + 1] - off[i]); block = place[:, a:b].reshape(len(place), n, -1).astype(float); names = [str(W[k]) for k in pw[a:a + block.shape[2]]]; plainw = re.findall("[a-z]+", x["sentences"][0].lower()); no = set(plainw) | {w + "s" for w in plainw} | {w.rstrip("s") for w in plainw}; heads = {q[:4] for q in (tk.decode([int(t)]).strip().lower() for t in ids[off[i]:off[i + 1]]) if q.isalpha() and q in ALL}; mine = low(x["hidden"])
            for j, w in enumerate(names):
                if w != mine and (w in no or w[:4] in heads): block[:, :, j] = np.inf
            T[x["name"]] = dict(t=x["family"], h=mine, col={w: j for j, w in enumerate(names)}, cue=block[:, x["cue_tokens"][0], :].min(1), all=block.min(1), a=[str(q).strip().lower() for q in x["answers"][0] if re.fullmatch("[A-Za-z]+", str(q).strip()) and str(q).strip().lower() in names and np.isfinite(block[0, 0, names.index(str(q).strip().lower())]) and str(q).strip().lower() != mine])
    top = collections.defaultdict(list); [top[d["t"]].append(d) for d in T.values()]; say = lambda n, a, b, tol: (print(f"  {'ok   ' if (g := bool(np.allclose(a, b, atol=tol))) else 'WRONG'} {n}: {np.round(a, 1).tolist()} | first program {b}"), g)[1]; print(m, len(T), "prompts")
    for lab, area in (("test 1a (cue)", "cue"), ("test 1b (every token)", "all")):
        G, tp = [], []
        for d in T.values():
            best = d[area][:third].min(0); o = [e["h"] for e in top[d["t"]] if e["h"] != d["h"]]; D = [float(best[d["col"][d["h"]]] <= K) - (np.mean([best[d["col"][w]] <= K for w in o]) if o else np.nan) for K in (40, 100)]; G.append(D[1] - D[0]); tp.append(d["t"])
        fine &= say(lab, boot(G, tp, 1), REF[m][lab]["gain"], .5)
    R2, t2, R3, t3 = [], [], [], []
    for d in T.values():
        if not d["a"]: continue
        H, A = d["cue"][:, d["col"][d["h"]]], np.min([d["cue"][:, d["col"][w]] for w in d["a"]], 0); f = next((l for l in range(half) if H[l] <= 10), None)
        if f: o = [e for e in top[d["t"]] if e["h"] != d["h"] and e["a"] and not set(e["a"]) & set(d["a"])]; R2.append((A[f - 1] <= 100, np.mean([min(d["cue"][f - 1, d["col"][w]] for w in e["a"]) <= 100 for e in o]) if o else np.nan)); t2.append(d["t"])
        a, b = (next((l for l in range(half) if v[l] <= 100), 99) for v in (H, A))
        if a != b: R3.append(float(a < b)); t3.append(d["t"])
    r = REF[m]["test 2 (the answer is near)"]; fine &= say("test 2, answer", boot([v[0] for v in R2], t2, 2), r["answer"], .6); fine &= say("test 2, difference", boot([v[0] - v[1] for v in R2], t2, 3), r["difference"], .6); fine &= say("test 3, hidden word first", boot(R3, t3, 4), REF[m]["test 3 (order)"]["hidden_first"], .8)
print("ALL EQUAL" if fine else "NOT EQUAL")

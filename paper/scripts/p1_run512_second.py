"""
Paper 1, run 5.12: second calculation, written separately from p1_run512_analyze.py (plain loops, other random numbers), before the results were seen. Counts persistence and next word again from the saved first words, applies the rule again, repeats the intervals, and compares the first words at our prompts with those of the older runs (same model and lens = the same words).
Run it with:  <python> -I scripts/p1_run512_second.py ["<results folder>"]
"""
import json, os, random, sys
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P1, "results", "run 5.12"); A = json.load(open(os.path.join(D, "p1-run512-analysis.json"))); P = {p["name"]: p for p in json.load(open(os.path.join(P1, "data", "p1-run512-prompts.json"), encoding="utf8"))}; res = []
def ok(name, a, b, tol): a, b = np.asarray(a, float), np.asarray(b, float); d = float(np.max(np.abs(a - b))); res.append(d <= tol); print(f"  {'equal ' if d <= tol else 'DIFFERENT'} {name}: largest difference {d:.3g}")
def rule(K, A_, N1):
    n = len(K); kmax = max(K[1:n - 1]); amax = max(A_[1:n - 1]); nmax = max(N1[1:]); good = [l for l in range(1, n - 1) if K[l] > kmax / 2 and A_[l] > amax / 2 and N1[l] < nmax / 2]; runs, start = [], None
    for l in range(1, n + 1):
        if l in good and start is None: start = l
        if l not in good and start is not None: runs.append((l - start, -start, start, l - 1)); start = None
    runs.sort(reverse=True); return (runs[0][2], runs[0][3]) if runs and runs[0][0] >= 3 else None
for size in ("7B", "13B"):
    f = os.path.join(D, f"p1-run512-{size}.npz")
    if not os.path.exists(f): continue
    z = dict(np.load(f)); N, T = z["K"].shape; t1, pred, sh = z["top1"], z["pred"], z["shuffle"].astype(int); adj, shu, nxt = np.zeros((N, T)), np.zeros((N, T)), np.zeros((N, T)); print(f"\n{size}: {N} layers, {T} texts")
    for s in range(T): w = t1[:, s]; adj[:, s] = (w[:, 1:] == w[:, :-1]).mean(1); shu[:, s] = (w == w[:, sh[s]]).mean(1); nxt[:, s] = (w == pred[s][None]).mean(1)
    K = z["K"].astype(float).mean(1) - z["K_random"]; a_ = adj.mean(1) - shu.mean(1); n1 = nxt.mean(1); R = A[size]; ok("persistence from the saved words", a_, R["persistence"], 6e-5); ok("next word from the saved words", n1, R["next_word"], 6e-5); ok("sharpness", K, R["sharpness"], 6e-5)
    b = rule(K.tolist(), a_.tolist(), n1.tolist()); res.append(list(b or ()) == list(R["workspace"] or ())); print("  workspace by the second program:", b, "| first program:", R["workspace"]); random.seed(99); S = []
    for _ in range(3000): i = [random.randrange(T) for _ in range(T)]; q = rule((z["K"][:, i].astype(float).mean(1) - z["K_random"]).tolist(), (adj[:, i] - shu[:, i]).mean(1).tolist(), nxt[:, i].mean(1).tolist()); S.append(q[0] if q else float("nan"))
    lo, hi = np.nanpercentile(S, [2.5, 97.5]); ok("95% interval of the first workspace layer (up to 1 layer)", [lo, hi], R["start_95"] if R["start_95"][0] is not None else [np.inf] * 2, 1); third = {"7B": 11, "13B": 13}[size]; off = z["prompt_offsets"]; v, tp = [], []
    for i, x in enumerate(z["prompt_name"]):
        k = z["prompt_K"][off[i]:off[i + 1], :third].astype(float).mean(1); c = set(P[str(x)]["cue"]); inn = [k[j] for j in range(len(k)) if j in c]; out = [k[j] for j in range(3, len(k)) if j not in c]; v.append(sum(inn) / len(inn) - sum(out) / len(out)); tp.append(P[str(x)]["topic"])
    u = sorted(set(tp)); g = {t: [v[i] for i in range(len(v)) if tp[i] == t] for t in u}; bs = []
    for _ in range(3000): q = [y for t in random.choices(u, k=len(u)) for y in g[t]]; bs.append(sum(q) / len(q))
    ok("name minus other tokens, first third", sum(v) / len(v), R["name"]["all other tokens"][0], 6e-4); ok("  its 95% interval", np.percentile(bs, [2.5, 97.5]), R["name"]["all other tokens"][1:], .03)
    for lab, p in (("run 5.10", os.path.join(P1, "results", "run 5.10", size, f"p1-run510-{size}.npz")),):
        o = np.load(p); row = {str(n): i for i, (n, c) in enumerate(zip(o["name"], o["cond"])) if c == 0}; tt = o["top_token"][:, :, 0]; eq = n_ = 0
        for i, x in enumerate(z["prompt_name"]):
            if str(x) not in row: continue
            j = row[str(x)]; a, e = int(o["offsets"][j]), int(o["offsets"][j + 1]); new = z["prompt_top1"][off[i] + 1:off[i + 1], :N - 1]; assert e - a == len(new); eq += int((new == tt[a:e, :N - 1]).sum()); n_ += new.size
        res.append(eq / n_ > .98); print(f"  first words at our prompts, the same as in {lab}: {100 * eq / n_:.2f}% of {n_}")
print("\n" + ("SECOND CALCULATION: ALL EQUAL" if all(res) else f"SECOND CALCULATION: {res.count(False)} DIFFERENCES"), f"({len(res)} comparisons)")

"""
Paper 1, before version 6 (27 Dec 2026, description, after the run): checks that a strict reviewer may ask for. Prompts that were completed correctly, first question, first half of the layers (and first third).
  a  every hidden word as its own control: how often is a hidden word shown in its own prompts, and how often in the other prompts of the same topic? (word frequency cancels out)
  b  control words that stand in the prompt can never be "shown" by the rule of the paper. How many are there, and does the control value change without them?
  c  a random word of the word map: how often is it shown?     d  hidden words that are close to a word of the prompt (20 nearest words) left out
  e  without a cut-off: in what share of the comparisons does the hidden word stand higher (best place at any token) than a control word? (both outside the first 40 = tie, one half)
Run it with:  <python> -I scripts/p1_review_checks.py 7B|13B        Writes figures/p1-review-checks-<model>.json
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); z = dict(np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))); items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); forms = [str(w) for w in z["forms"]]; num = {w: i for i, w in enumerate(forms)}; stem = np.array([w[:4] for w in forms]); NN = z["near20"]; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; n = int(z["n_layers"]); HALF, THIRD = n // 2, round(n / 3)
R = []
for x in items:
    i = row.get((x["name"], 0))
    if i is None or z["ok"][i] != 1: continue
    a, b = z["offsets"][i], z["offsets"][i + 1]; h = num[an.plain(x["hidden"])]; L = z["top"][a:b]; ban = np.zeros(len(forms), bool); q = re.findall(r"[A-Za-z]+", x["sentences"][0].lower())
    for w in q:
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; best = {}
    for lab, k in (("half", HALF), ("third", THIRD)):
        B = np.full(len(forms), 99); T = L[:, :k].reshape(-1, L.shape[2])
        for r in range(T.shape[1] - 1, -1, -1): w = T[:, r]; B[w[w >= 0]] = r + 1
        best[lab] = B
    toks = [num[w] for w in pc if w in num]; close = h in set(NN[toks].ravel().tolist()) if toks else False; R.append(dict(h=h, t=x["family"], ban=ban, best=best, close=close, set=x["set"]))
O = {"n": len(R)}; T = np.array([r["t"] for r in R]); H = np.array([r["h"] for r in R]); iv = lambda v, t, lv=95: an.interval(np.array(v, float), t, lv); on_map = np.flatnonzero(NN[:, 0] >= 0)
for lab in ("half", "third"):
    own, paper, clean, auc, chance, tc, share_ban = [], [], [], [], [], [], []
    for i, r in enumerate(R):
        c = [H[j] for j in np.flatnonzero((T == T[i]) & (H != H[i]))]                                # as in the paper: one entry for every other prompt of the topic
        b = r["best"][lab]; s = (b <= 10) & ~r["ban"]; own.append(b[r["h"]] <= 10); chance.append(100 * s[on_map].mean())
        if not c: paper.append(np.nan); clean.append(np.nan); auc.append(np.nan); continue
        c = np.array(c); ok = ~r["ban"][c]; share_ban.append(1 - ok.mean()); paper.append(s[c].mean()); clean.append(s[c[ok]].mean() if ok.any() else np.nan); bc = b[c[ok]]; auc.append(np.mean((b[r["h"]] < bc) + .5 * (b[r["h"]] == bc)) if ok.any() else np.nan)
    own, paper, clean, auc = (np.array(v, float) for v in (own, paper, clean, auc)); k = ~np.isnan(clean); far = np.array([not r["close"] for r in R])
    W = {}                                                               # every hidden word: own prompts, other prompts of the topic in which it does not stand
    for w in sorted(set(H.tolist())):
        mine = np.flatnonzero(H == w); t = T[mine[0]]; oth = [j for j in np.flatnonzero((T == t) & (H != w)) if not R[j]["ban"][w]]
        if oth: W[w] = (t, np.mean([R[j]["best"][lab][w] <= 10 for j in mine]), np.mean([R[j]["best"][lab][w] <= 10 for j in oth]))
    wt = np.array([v[0] for v in W.values()]); wa, wb = (np.array([v[q_] for v in W.values()], float) for q_ in (1, 2))
    O[lab] = {"control words as in the paper": iv(paper[~np.isnan(paper)], T[~np.isnan(paper)]), "b: control words that stand in the prompt, share": round(100 * float(np.mean(share_ban)), 2), "b: control words without them": iv(clean[k], T[k]), "b: difference without them, 99%": iv((own - clean)[k], T[k], 99),
              "a: hidden words": len(W), "a: shown in own prompts": iv(wa, wt), "a: shown in other prompts of the topic": iv(wb, wt), "a: difference, 99%": iv(wa - wb, wt, 99), "a: words shown more often in their own prompts": round(100 * float(np.mean(wa > wb)), 1), "a: less often": round(100 * float(np.mean(wa < wb)), 1),
              "c: a random word of the map": round(float(np.mean(chance)), 2), "d: hidden word close to a word of the prompt": int((~far).sum()), "d: hidden word shown, the others": iv(own[far], T[far]), "d: control": iv(clean[far & k], T[far & k]), "e: hidden word stands higher than a control word": iv(auc[k], T[k])}
json.dump(O, open(os.path.join(P1, "figures", f"p1-review-checks-{M}.json"), "w"), indent=1)
for lab in ("half", "third"): print(f"\n{M}, {lab}, n = {len(R)}"); [print(f"   {a:55s} {b}") for a, b in O[lab].items()]

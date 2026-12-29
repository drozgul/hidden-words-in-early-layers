"""Reviewer program (Fable, code review). Run 5.13 (wider search), own recalculation from the saved places:
  a  the places of the hidden word against run 5.10 (same side of the limits 10, 40, 100?)      b  first K words at the cue and at every token, sensory layers and first third, with control words
  c  test 13 (hidden word enters the first 100 words before the answer, first half, cue) and test 12 (answer among the first 100 words one layer before the hidden word is first shown)
  d  test 11 (gain of 100 over 40 words in the first third)
Run:  python -I f08_run513_recalc.py 7B|13B"""
import json, os, re, sys
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); z = np.load(os.path.join(P1, "results", "run 5.13", f"p1-run513-{M}.npz")); o = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))
facts = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); forms = set(o["forms"].astype(str).tolist())
name, cond, off, words, ids = z["name"].astype(str), z["cond"], z["offsets"], z["words"].astype(str), z["token_ids"]; wn = {w: i for i, w in enumerate(words)}; pt, pw, place = z["pair_token"].astype(np.int64), z["pair_word"].astype(np.int64), z["place"]; L = place.shape[0]; N = L + 1
print(M, "prompts", len(name), "conds", dict(zip(*np.unique(cond, return_counts=True))), "| words", len(words), "| layers read", L, "| pairs", len(pt))
letters = lambda s: re.sub(r"[^a-z]", "", s.lower()); o_row = {(n, int(c)): i for i, (n, c) in enumerate(zip(o["name"].astype(str), o["cond"]))}; good = [n for (n, c), i in o_row.items() if c == 0 and o["ok"][i] == 1]; row = {(n, int(c)): i for i, (n, c) in enumerate(zip(name, cond))}
start = np.searchsorted(pt, off)                                                       # first pair of every prompt
def table(i):
    """places [layer, token, word] and the word numbers of prompt i, taken pair by pair (no reshape trick)"""
    a, b = start[i], start[i + 1]; T = int(off[i + 1] - off[i]); ws = np.unique(pw[a:b]); col = {int(w): j for j, w in enumerate(ws)}; out = np.full((L, T, len(ws)), -1, np.int64); out[:, pt[a:b] - off[i], [col[int(w)] for w in pw[a:b]]] = place[:, a:b]; assert (out > 0).all(); return out, col
# a
same = {10: 0, 40: 0, 100: 0}; tot = 0; sent = 0
for n in good:
    i, j = row[n, 0], o_row[n, 0]; P, col = table(i); h = wn[letters(facts[n]["hidden"])]; a = P[:, :, col[h]].T; b = o["place"][o["offsets"][j]:o["offsets"][j + 1]]; sent += int((ids[off[i]:off[i + 1]] != o["token_ids"][o["offsets"][j]:o["offsets"][j + 1]]).any()); tot += a.size
    for k in same: same[k] += int(((a <= k) == (b <= k)).sum())
print(f"a  prompts with other tokens than in run 5.10: {sent}; same side of the limit as run 5.10:", {k: round(100 * v / tot, 3) for k, v in same.items()})
# the table of all correctly completed prompts
SENS = {"7B": 22, "13B": 25}[M]; third, half = round(N / 3), N // 2; D = []
for n in good:
    x = facts[n]
    if M == "7B" and x["set"] != "new": continue
    i = row[n, 0]; P, col = table(i); toks = [tk.decode([int(t)]).strip().lower() for t in ids[off[i]:off[i + 1]]]; text = re.findall(r"[a-z]+", x["sentences"][0].lower()); exact = set(text) | {w + "s" for w in text} | {w.rstrip("s") for w in text}; stems = {t[:4] for t in toks if t.isalpha() and t in forms}; h = wn[letters(x["hidden"])]
    ban = {w for w in col if w != h and (words[w] in exact or words[w][:4] in stems)}; ans = [wn[str(q).strip().lower()] for q in x["answers"][0] if re.fullmatch(r"[A-Za-z]+", str(q).strip()) and str(q).strip().lower() in wn]; ans = sorted({a for a in ans if a not in ban and a != h})
    D.append(dict(n=n, t=x["family"], h=h, col=col, ban=ban, ans=ans, cue=P[:, x["cue_tokens"][0]].min(1), every=P.min(1)))
T = np.array([d["t"] for d in D]); print("prompts:", len(D), "| topics:", len(set(T)), "| with a one-word answer:", sum(bool(d["ans"]) for d in D))
def boot(v, t, level=95, seed=99, draws=10000):
    v, t = np.asarray(v, float), np.asarray(t); g = ~np.isnan(v); v, t = v[g], t[g]; U = np.unique(t); s = np.array([v[t == u].sum() for u in U]); c = np.array([(t == u).sum() for u in U]); r = np.random.default_rng(seed).integers(0, len(U), (draws, len(U))); d = s[r].sum(1) / c[r].sum(1); lo = (100 - level) / 2; return f"{100 * v.mean():.1f} ({100 * np.percentile(d, lo):.1f} to {100 * np.percentile(d, 100 - lo):.1f})"
def found(d, w, area, lo, hi, K): return w not in d["ban"] and d[area][lo:hi, d["col"][w]].min() <= K
G = {}
for lab, hi in (("first third", third), ("sensory", SENS)):
    for area in ("cue", "every"):
        for K in (10, 40, 100):
            hid = [found(d, d["h"], area, 0, hi, K) for d in D]; ctl = []
            for d in D: c = [found(d, e["h"], area, 0, hi, K) for e in D if e["t"] == d["t"] and e["h"] != d["h"]]; ctl.append(np.mean(c) if c else np.nan)
            G[lab, area, K] = np.array(hid, float) - np.array(ctl); print(f"b  {lab:11s} {area:5s} first {K:3d}: hidden {boot(hid, T):20s} control {boot(ctl, T):20s} difference {boot(G[lab, area, K], T)}")
for area in ("cue", "every"): print(f"d  test 11, {area}: gain of 100 over 40 words, first third: {boot(G['first third', area, 100] - G['first third', area, 40], T)}")
# c
r3, t3, tie, never, r2, t2 = [], [], 0, 0, [], []
for d in D:
    if not d["ans"]: continue
    Hh = d["cue"][:half, d["col"][d["h"]]]; A = d["cue"][:half, [d["col"][a] for a in d["ans"]]].min(1); fh = next((l for l in range(half) if Hh[l] <= 100), None); fa = next((l for l in range(half) if A[l] <= 100), None)
    if fh is None and fa is None: never += 1
    elif fh == fa: tie += 1
    else: r3.append(fa is None or (fh is not None and fh < fa)); t3.append(d["t"])
    f = next((l for l in range(half) if Hh[l] <= 10), None)
    if f:                                                                         # shown in the first half, not in layer 0
        oth = [min(d["cue"][f - 1, d["col"][a]] if a not in d["ban"] else 10 ** 9 for a in e["ans"]) <= 100 for e in D if e["t"] == d["t"] and e["h"] != d["h"] and e["ans"] and not set(e["ans"]) & set(d["ans"])]; r2.append((A[f - 1] <= 100, np.mean(oth) if oth else np.nan)); t2.append(d["t"])
r2 = np.array(r2, float); print(f"c  test 13: n {len(r3)}, hidden word first {boot(r3, t3)}; same layer {tie}, neither {never}"); print(f"c  test 12: n {len(r2)}, answer {boot(r2[:, 0], t2)}, other answers {boot(r2[:, 1], t2)}, difference {boot(r2[:, 0] - r2[:, 1], t2)}")

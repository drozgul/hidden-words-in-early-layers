"""Reviewer program (Fable, code review). Own recalculation of the planned tests 4, 5, 6, 7, 8 and 10 from the Methods text, with the choices of the programs that the text does not mention switched on and off:
  test 6   a  as the program (planets that are an accepted answer are left out; the prompt must also show another word at the cue)      b  as the text (all planets shown at the cue)
  test 10  ties and "neither shown" stay in the denominator (program) or are left out
Run:  python -I f09_tests_4_to_10.py 7B|13B"""
import json, os, re, sys
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))
items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
name, cond, ok, off, ids, place = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["token_ids"], z["place"]; forms = z["forms"].astype(str); num = {w: i for i, w in enumerate(forms)}; N = int(z["n_layers"]); top = z["top"][:, :, :10]; near = z["near20"][:, :10]; half = N // 2; row = {(n, int(c)): i for i, (n, c) in enumerate(zip(name, cond))}; mark = {32: 8, 40: 10}[N]
letters = lambda s: re.sub(r"[^a-z]", "", s.lower())
def boot(v, t, level, seed=4711, draws=10000):
    v, t = np.asarray(v, float), np.asarray(t); U = np.unique(t); s = np.array([v[t == u].sum() for u in U]); c = np.array([(t == u).sum() for u in U]); r = np.random.default_rng(seed).integers(0, len(U), (draws, len(U))); d = s[r].sum(1) / c[r].sum(1); lo = (100 - level) / 2; return f"{100 * v.mean():.1f} ({100 * np.percentile(d, lo):.1f} to {100 * np.percentile(d, 100 - lo):.1f})"
R = []
for (n, c), i in row.items():
    if c != 0 or ok[i] != 1: continue
    x = items[n]; a, b = int(off[i]), int(off[i + 1]); j = row[n, 1]; a2, b2 = int(off[j]), int(off[j + 1]); h = num[letters(x["hidden"])]; cue, cue2 = np.array(x["cue_tokens"][0]), np.array(x["cue_tokens"][1])
    words = re.findall(r"[a-z]+", x["sentences"][0].lower()); exact = set(words) | {w + "s" for w in words} | {w.rstrip("s") for w in words}; stems = {p[:4] for p in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if p.isalpha() and p in num}
    usable = lambda w: w >= 0 and forms[w] not in exact and forms[w][:4] not in stems and forms[w][:4] != forms[h][:4]            # may count as a planet
    d = dict(t=x["family"], cue1=(place[a + cue, :half] <= 10).any(), cue2=(place[a2 + cue2, :half] <= 10).any(), last1=(place[b - 1, half:] <= 10).any(), last2=(place[b2 - 1, half:] <= 10).any())
    # test 6
    at_cue = {int(w) for w in np.unique(top[a + cue, :half]) if usable(int(w)) and near[int(w), 0] >= 0}; last = set(top[b - 1, half:].ravel().tolist()); answers = {num[q.lower()] for A in x["answers"] for t in A for q in re.findall(r"[A-Za-z]+", str(t)) if q.lower() in num}
    pl_all = [w for w in at_cue if h in near[w]]; pl_prog = [w for w in pl_all if w not in answers]; oth_prog = [w for w in at_cue if h not in near[w] and w not in answers]
    d["t6_text"] = (float(d["last1"]), float(np.mean([w in last for w in pl_all]))) if d["cue1"] and pl_all else None; d["t6_prog"] = (float(d["last1"]), float(np.mean([w in last for w in pl_prog]))) if d["cue1"] and pl_prog and oth_prog else None
    # tests 7, 8: first layer of the hidden word and of a planet, any token
    L = top[a:b]; shown = [set(np.unique(L[:, l]).tolist()) for l in range(N - 1)]; isplanet = lambda w: usable(w) and h in near[w]; sun = next((l for l in range(N - 1) if h in shown[l]), 99); pl = next((l for l in range(N - 1) if any(isplanet(w) for w in shown[l])), 99); d.update(sun=sun, pl=pl, t7=None)
    if pl < min(half, sun):
        w0 = min(w for w in shown[pl] if isplanet(w)); seen = set().union(*shown[:pl + 1]); later = set().union(set(), *shown[pl + 1:half]); others = [int(k) for k in near[w0] if k >= 0 and k != h and usable(int(k)) and int(k) not in seen]
        if others: d["t7"] = (float(h in later), float(np.mean([k in later for k in others])))
    # test 10
    A1 = {num[str(q).strip().lower()] for q in x["answers"][0] if re.fullmatch(r"[A-Za-z]+", str(q).strip()) and str(q).strip().lower() in num}; d["t10"] = None
    if A1: C = top[a + cue]; fh = next((l for l in range(N - 1) if (C[:, l] == h).any()), 99); fa = next((l for l in range(N - 1) if np.isin(C[:, l], list(A1)).any()), 99); d["t10"] = (fh, fa)
    R.append(d)
T = np.array([d["t"] for d in R]); g = lambda k: np.array([float(d[k]) for d in R]); print(M, len(R), "prompts")
print("test 4:", f"last token {100 * g('last1').mean():.1f} / {100 * g('last2').mean():.1f}, cue {100 * g('cue1').mean():.1f} / {100 * g('cue2').mean():.1f}, difference of the differences, 99%: {boot((g('last1') - g('last2')) - (g('cue1') - g('cue2')), T, 99)}")
print("test 5:", f"cue, needed minus not needed, 95%: {boot(g('cue1') - g('cue2'), T, 95)}")
for k, lab in (("t6_prog", "as the program"), ("t6_text", "as the text (answers stay planets)")):
    S = [d for d in R if d[k]]; v = np.array([d[k] for d in S]); t = [d["t"] for d in S]; print(f"test 6 {lab}: n {len(S)}, hidden {100 * v[:, 0].mean():.1f}, planets {100 * v[:, 1].mean():.1f}, difference 99%: {boot(v[:, 0] - v[:, 1], t, 99)}")
S = [d for d in R if d["t7"]]; v = np.array([d["t7"] for d in S]); print(f"test 7: n {len(S)}, hidden follows {100 * v[:, 0].mean():.1f}, other neighbors {100 * v[:, 1].mean():.1f}, difference 99%: {boot(v[:, 0] - v[:, 1], [d['t'] for d in S], 99)}")
s, p = g("sun"), g("pl"); r = s > mark; a_, b_ = r & (p <= mark), r & (p > mark); print(f"test 8: landmark layer {mark}: with a planet n {int(a_.sum())}: {100 * (s[a_] < half).mean():.1f}; without n {int(b_.sum())}: {100 * (s[b_] < half).mean():.1f}; difference {100 * ((s[a_] < half).mean() - (s[b_] < half).mean()):.1f}")
Q = [d for d in R if d["t10"]]; o = np.array([d["t10"] for d in Q]); hf, af = o[:, 0] < o[:, 1], o[:, 1] < o[:, 0]; tq = np.array([d["t"] for d in Q]); dec = hf | af
print(f"test 10: n {len(Q)}: hidden first or alone {int(hf.sum())} ({100 * hf.mean():.1f}%), answer first or alone {int(af.sum())} ({100 * af.mean():.1f}%), same layer {int(((o[:, 0] == o[:, 1]) & (o[:, 0] < 99)).sum())}, neither {int(((o[:, 0] == 99) & (o[:, 1] == 99)).sum())}; difference 99%: {boot(hf.astype(float) - af, tq, 99)} | without ties and neither: n {int(dec.sum())}, hidden first {boot(hf[dec], tq[dec], 95)}")

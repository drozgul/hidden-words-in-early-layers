"""Reviewer program (Fable, code review). Own recalculation of the main numbers (hidden word itself, planet, either; at the cue and at every token; sensory layers, first third, first half),
written from the Methods section and not from the programs of the paper, and four variants of the rules to see how much the unmentioned choices matter:
  V1  control words that are banned in a prompt (word or piece of the prompt, same first four letters) are left out instead of counted as "not shown"
  V2  the four-letter rule is applied to the hidden word too (the programs exempt it: ban[h] = False)
  V3  planets: "other forms" are excluded for the word that is searched (for a control word its own forms, not the forms of the hidden word)
  V3s as the paper, but the own forms of a control word are left out, too (strictest for the hidden word's forms, shows the size of the other half of the asymmetry)
  V4  every control word once per prompt (not once per fact)
Run:  python -I f05_recalc.py 7B|13B
"""
import json, os, re, sys
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))
items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
name, cond, ok, off, ids = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["token_ids"]; forms = z["forms"].astype(str); num = {w: i for i, w in enumerate(forms)}; N = int(z["n_layers"]); top = z["top"][:, :, :10]; near = z["near20"][:, :10]
SENS = {"7B": 22, "13B": 25}[M]; RANGES = {"first third": round(N / 3), "first half": N // 2, "sensory": SENS}
letters = lambda s: re.sub(r"[^a-z]", "", s.lower())
# planets_of[w] = the words that have w among their ten nearest words
planets_of = {}
for w in range(len(forms)):
    for k in near[w]:
        if k >= 0: planets_of.setdefault(int(k), []).append(w)
P = []
for i in np.flatnonzero((cond == 0) & (ok == 1)):
    x = items[name[i]]; a, b = int(off[i]), int(off[i + 1]); h = num[letters(x["hidden"])]; words = re.findall(r"[a-z]+", x["sentences"][0].lower()); pieces = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}
    exact = set(); exact_strict = set()
    for w in words:
        exact |= {w, w + "s", w.rstrip("s")}; exact_strict |= {w, w + "s", w[:-1] if w.endswith("s") else w}
    stems = {p[:4] for p in pieces if p.isalpha() and p in num}
    P.append(dict(i=i, a=a, b=b, h=h, topic=x["family"], cue=x["cue_tokens"][0], exact=exact, exact_strict=exact_strict, stems=stems, name=x["name"]))
T = np.array([p["topic"] for p in P]); H = np.array([p["h"] for p in P])
def banned(p, w, strict=False): return forms[w] in (p["exact_strict"] if strict else p["exact"]) or forms[w][:4] in p["stems"]
def boot(v, t, level, seed=20261228, draws=10000):
    v, t = np.asarray(v, float), np.asarray(t); keep = ~np.isnan(v); v, t = v[keep], t[keep]; U = np.unique(t); s = np.array([v[t == u].sum() for u in U]); c = np.array([(t == u).sum() for u in U]); r = np.random.default_rng(seed).integers(0, len(U), (draws, len(U))); d = s[r].sum(1) / c[r].sum(1); lo = (100 - level) / 2
    return f"{100 * v.mean():.1f} ({100 * np.percentile(d, lo):.1f} to {100 * np.percentile(d, 100 - lo):.1f})"
print(f"{M}: {len(P)} prompts, {len(np.unique(T))} topics; prompts without a control word: {sum(1 for i in range(len(P)) if not ((T == T[i]) & (H != H[i])).any())}")
# how often do the rules bite?
hb = [p["name"] for p in P if banned(p, p["h"])]; print(f"hidden word would be banned by the rules for control words (V2) in {len(hb)} prompts:", [(n, items[n]["hidden"], items[n]["sentences"][0][6:]) for n in hb][:12])
pairs = banned_pairs = strict_diff = 0
for i, p in enumerate(P):
    for k in H[(T == T[i]) & (H != H[i])]: pairs += 1; banned_pairs += banned(p, int(k)); strict_diff += banned(p, int(k)) != banned(p, int(k), True)
print(f"control words that are banned in their prompt: {banned_pairs} of {pairs} pairs ({100 * banned_pairs / pairs:.2f}%); pairs where rstrip('s') decides differently from 'one final s': {strict_diff}")
for lab, hi in RANGES.items():
    for where in ("cue", "every token"):
        R = {k: [] for k in ("paper: itself", "paper: planet", "paper: either", "V1: itself", "V1: either", "V2: itself", "V3: planet", "V3: either", "V3s: planet", "V3s: either", "V4: itself")}; C = {k: [] for k in R}
        for i, p in enumerate(P):
            rows = p["a"] + (np.array(p["cue"]) if where == "cue" else np.arange(p["b"] - p["a"])); shown = set(np.unique(top[rows][:, :hi]).tolist()) - {-1}; h = p["h"]; ctl = [int(k) for k in H[(T == T[i]) & (H != H[i])]]
            ok_src = [w for w in shown if not banned(p, w)]                                      # shown words that may count
            def itself(k): return k in shown and (k == h or not banned(p, k))
            def planet(k, own_forms=h, also=None):                                               # a shown planet of k; the paper leaves out the forms of the hidden word (also for control words)
                if k != h and banned(p, k): return False
                return any(w in shown and not banned(p, w) and forms[w][:4] != forms[own_forms][:4] and (also is None or forms[w][:4] != forms[also][:4]) for w in planets_of.get(k, []))
            R["paper: itself"].append(itself(h)); C["paper: itself"].append(np.mean([itself(k) for k in ctl]) if ctl else np.nan)
            R["paper: planet"].append(planet(h)); C["paper: planet"].append(np.mean([planet(k) for k in ctl]) if ctl else np.nan)
            R["paper: either"].append(itself(h) or planet(h)); C["paper: either"].append(np.mean([itself(k) or planet(k) for k in ctl]) if ctl else np.nan)
            free = [k for k in ctl if not banned(p, k)]
            R["V1: itself"].append(itself(h)); C["V1: itself"].append(np.mean([itself(k) for k in free]) if free else np.nan)
            R["V1: either"].append(itself(h) or planet(h)); C["V1: either"].append(np.mean([itself(k) or planet(k) for k in free]) if free else np.nan)
            R["V2: itself"].append(h in shown and not banned(p, h)); C["V2: itself"].append(C["paper: itself"][-1])
            R["V3: planet"].append(planet(h)); C["V3: planet"].append(np.mean([planet(k, k) for k in ctl]) if ctl else np.nan)
            R["V3: either"].append(itself(h) or planet(h)); C["V3: either"].append(np.mean([itself(k) or planet(k, k) for k in ctl]) if ctl else np.nan)
            R["V3s: planet"].append(planet(h)); C["V3s: planet"].append(np.mean([planet(k, h, k) for k in ctl]) if ctl else np.nan)   # V3s: forms of the hidden word AND own forms of the control word left out
            R["V3s: either"].append(itself(h) or planet(h)); C["V3s: either"].append(np.mean([itself(k) or planet(k, h, k) for k in ctl]) if ctl else np.nan)
            u = sorted(set(ctl)); R["V4: itself"].append(itself(h)); C["V4: itself"].append(np.mean([itself(k) for k in u]) if u else np.nan)
        print(f"\n{M} | {lab} (layers 0 to {hi - 1}) | {where}")
        for k in R:
            r, c = np.array(R[k], float), np.array(C[k], float); d = r - c; print(f"   {k:16s} hidden {boot(r, T, 95):22s} control {boot(c, T, 95):22s} difference, 99% {boot(d, T, 99)}   count {int(r.sum())}")

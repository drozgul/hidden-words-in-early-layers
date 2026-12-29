"""Reviewer program (Fable, code review). Test 9 (prompts with a wrong answer): hidden word itself in the first half of the layers, minus control words.
  a  control words as the program takes them: hidden words of the other WRONGLY completed facts of the topic      b  hidden words of the CORRECTLY completed facts of the topic (the definition of the Methods section)
Run:  python -I f15_test9.py 7B|13B"""
import json, os, re, sys
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))
items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
name, cond, ok, off, ids = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["token_ids"]; forms = z["forms"].astype(str); num = {w: i for i, w in enumerate(forms)}; N = int(z["n_layers"]); top = z["top"][:, :N // 2, :10]
def boot(v, t, level, seed=9, draws=10000):
    v, t = np.asarray(v, float), np.asarray(t); g = ~np.isnan(v); v, t = v[g], t[g]; U = np.unique(t); s = np.array([v[t == u].sum() for u in U]); c = np.array([(t == u).sum() for u in U]); r = np.random.default_rng(seed).integers(0, len(U), (draws, len(U))); d = s[r].sum(1) / c[r].sum(1); lo = (100 - level) / 2; return f"{100 * v.mean():.1f} ({100 * np.percentile(d, lo):.1f} to {100 * np.percentile(d, 100 - lo):.1f})"
W, G = [], []
for i in np.flatnonzero(cond == 0):
    x = items[name[i]]; h = num[re.sub(r"[^a-z]", "", x["hidden"].lower())]
    if ok[i] == 1: G.append((x["family"], h)); continue
    a, b = int(off[i]), int(off[i + 1]); words = re.findall(r"[a-z]+", x["sentences"][0].lower()); exact = set(words) | {w + "s" for w in words} | {w.rstrip("s") for w in words}; stems = {p[:4] for p in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if p.isalpha() and p in num}; shown = set(np.unique(top[a:b]).tolist())
    W.append(dict(t=x["family"], h=h, hit=h in shown, found=lambda k, shown=shown, exact=exact, stems=stems: k in shown and forms[k] not in exact and forms[k][:4] not in stems))
T = np.array([d["t"] for d in W]); hid = np.array([d["hit"] for d in W], float); print(M, "prompts with a wrong answer:", len(W), "| hidden word itself, first half:", boot(hid, T, 95))
for lab, pool in (("a  other wrongly completed facts", [(d["t"], d["h"]) for d in W]), ("b  correctly completed facts", G)):
    c = np.array([np.mean([d["found"](k) for t, k in pool if t == d["t"] and k != d["h"]]) if any(t == d["t"] and k != d["h"] for t, k in pool) else np.nan for d in W]); print(f"   {lab:34s} control {boot(c, T, 95):20s} difference, 99%: {boot(hid - c, T, 99)}   (prompts with a control word: {int((~np.isnan(c)).sum())})")

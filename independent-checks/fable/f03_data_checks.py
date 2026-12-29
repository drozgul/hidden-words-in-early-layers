"""Reviewer program (Fable, code review). Checks of the saved data of run 5.10, written independently of the programs of the paper.
  1  place <= 10 must be the same as "hidden word among the first 10 words of top" (and <= 40 for the first 40)
  2  the cue tokens must spell the cue; the last token; the first tokens of every prompt ("Fact", ":")
  3  are hidden words shown at the tokens that are the same in every prompt ("Fact", ":")?
Run:  python -I f03_data_checks.py 7B|13B
"""
import json, os, re, sys
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))
items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
name, cond, ok, off, place, ids = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["place"], z["token_ids"]; forms = z["forms"].astype(str); num = {w: i for i, w in enumerate(forms)}; N = int(z["n_layers"]); top = z["top"]
print(M, "layers", N, "| prompts", len(name), "| tokens", len(ids), "| place", place.shape, "| top", top.shape, "| forms", len(forms), "| unique forms", len(set(forms.tolist())))
plain = lambda s: re.sub(r"[^a-z]", "", s.lower())
# 1
bad10 = bad40 = tot = 0; n_first = {}
for i in range(len(name)):
    x = items[name[i]]; h = num[plain(x["hidden"])]; a, b = int(off[i]), int(off[i + 1]); T = top[a:b]; P = place[a:b]
    in10 = (T[:, :, :10] == h).any(2); in40 = (T == h).any(2); bad10 += int((in10 != (P <= 10)).sum()); bad40 += int((in40 != (P <= 40)).sum()); tot += P.size
print(f"1  place against top: {bad10} disagreements for the first 10, {bad40} for the first 40, of {tot} token-layer pairs | smallest place {place.min()}, largest {place.max()}")
# 2
miss = 0; ex = []; firsts = {}; lastcue = 0; gaps = 0
for i in range(len(name)):
    x = items[name[i]]; c = int(cond[i]); a, b = int(off[i]), int(off[i + 1]); t = [tk.decode([int(k)]) for k in ids[a:b]]; cue = x["cue_tokens"][c]; s = "".join(t[k] for k in cue).strip(); firsts[tuple(t[:3])] = firsts.get(tuple(t[:3]), 0) + 1
    if plain(s) != plain(x["cue"]): miss += 1; ex.append((x["name"], c, x["cue"], s))
    if "".join(t).strip() != x["sentences"][c].strip(): print("   sentence differs:", x["name"], c, repr("".join(t)), repr(x["sentences"][c]))
    lastcue += int(max(cue) == b - a - 1); gaps += int(cue != list(range(min(cue), max(cue) + 1)))
print(f"2  cue tokens that do not spell the cue: {miss} of {len(name)} prompts", ex[:12]); print("   first three tokens of the prompts:", firsts); print(f"   cue is the last token in {lastcue} prompts; cue with a gap in {gaps} prompts")
# 3
I0 = np.flatnonzero((cond == 0) & (ok == 1)); H = np.array([num[plain(items[name[i]]["hidden"])] for i in I0]); hs = set(H.tolist())
for r, lab in ((0, "token 0"), (1, "token 1")):
    a = int(off[I0[0]]); same = all((top[int(off[i]) + r] == top[a + r]).all() for i in I0[:50]); w = np.unique(top[a + r][:22 if M == "7B" else 25, :10]); w = w[w >= 0]
    print(f"3  {lab} ({tk.decode([int(ids[a + r])])!r}): same lists in the first 50 prompts: {same}; different words among the first 10 in the sensory layers: {len(w)}; hidden words of the data set among them: {[forms[k] for k in w if k in hs]}")
print("   prompts ok (cond 0):", len(I0), "| conds:", {int(c): int((cond == c).sum()) for c in np.unique(cond)}, "| ok by cond:", {int(c): int(((cond == c) & (ok == 1)).sum()) for c in np.unique(cond)})

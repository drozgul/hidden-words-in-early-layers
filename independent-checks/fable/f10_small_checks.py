"""Reviewer program (Fable, code review). Small checks.
  a  "completed correctly": where in the eight written tokens does the accepted answer stand? (the rule accepts it anywhere)
  b  is the hidden word itself hit by the rules for control words (word or piece of the prompt, same first four letters)? The programs exempt it (ban[h] = False)
  c  which control words are banned in which prompt (the pairs)?
Run:  python -I f10_small_checks.py 7B|13B"""
import json, os, re, sys
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))
items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
name, cond, ok, off, ids, ans = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["token_ids"], z["answer"].astype(str); forms = set(z["forms"].astype(str).tolist()); clean = lambda s: " " + re.sub(r"[\W_]+", " ", s.lower()).strip() + " "
# a
pos = {"at the start": 0, "after 'the', 'a', 'an'": 0, "later": 0}; ex = []; redo = 0
for i in np.flatnonzero((cond == 0)):
    x = items[name[i]]; w = clean(ans[i]); hit = [clean(a) for a in x["answers"][0] if clean(a) in w]; redo += int(bool(hit)) != int(ok[i] == 1)
    if ok[i] != 1: continue
    k = min(w.index(a) for a in hit); before = w[:k].split()
    key = "at the start" if not before else "after 'the', 'a', 'an'" if all(b in ("the", "a", "an") for b in before) else "later"; pos[key] += 1
    if key == "later": ex.append((x["sentences"][0][6:], ans[i], x["answers"][0]))
print(M, "a  first prompts completed correctly:", int(((cond == 0) & (ok == 1)).sum()), "| own recount differs in", redo, "| the accepted answer stands:", pos); [print("     ", e) for e in ex[:40]]
# b, c
P = []
for i in np.flatnonzero((cond == 0) & (ok == 1)):
    x = items[name[i]]; a, b = int(off[i]), int(off[i + 1]); words = re.findall(r"[a-z]+", x["sentences"][0].lower()); exact = set(words) | {w + "s" for w in words} | {w.rstrip("s") for w in words}; pieces = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; stems = {p[:4] for p in pieces if p.isalpha() and p in forms}; h = re.sub(r"[^a-z]", "", x["hidden"].lower()); P.append((x, h, exact, stems))
hb = [(x["name"], h, x["sentences"][0][6:]) for x, h, e, s in P if h in e or h[:4] in s]; print(M, "b  prompts in which the hidden word would be banned by the rule for control words:", len(hb)); [print("     ", v) for v in hb[:20]]
out = []
for x, h, e, s in P:
    for y, h2, _, _ in P:
        if y["family"] == x["family"] and h2 != h and (h2 in e or h2[:4] in s): out.append((x["hidden"], x["sentences"][0][6:], "control word:", h2, "word of the prompt" if h2 in e else "same first four letters as a piece"))
print(M, "c  banned control words (pairs):", len(out)); [print("     ", v) for v in out[:20]]

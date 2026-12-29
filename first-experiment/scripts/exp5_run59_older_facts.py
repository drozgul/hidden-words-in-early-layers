"""
Exp #5 run 5.9: the 389 older facts (runs 5.7 and 5.8, answered right there) with their cues, marked by reading on 22 December 2026, before any block was ever tried.
In : scripts/exp5_run59_older_cues.txt (number | cue); the order is the order of the two sentence files, facts answered right only.   Out: data/exp5-run59-older-facts.json
Run it with:   <python> -I scripts/exp5_run59_older_facts.py "<folder with the OLMo-2 tokenizer>"
"""
import hashlib
import json
import os
import sys

import numpy as np
from transformers import AutoTokenizer

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tok = AutoTokenizer.from_pretrained(sys.argv[1])
src = open(os.path.join(E, "scripts", "exp5_run59_make_sentences.py")).read()
exec(src[src.index("def spans(prompt, cue):"):src.index("old = []")])                       # spans: the same function as for the new facts
old = []
for run, f in (("5.7", "exp5-run57-twostep-new2.json"), ("5.8", "exp5-run58-twostep-new3.json")):
    d = np.load(os.path.join(E, "results", f"run {run}", f"exp5-run{run}-ranks.npz"))
    ok = {str(x): int(y) for x, y in zip(d["item_name"], d["item_answer_ok"])}
    old += [dict(x, run=run) for x in json.load(open(os.path.join(E, "data", f)))["items"] if ok.get(x["name"]) == 1]
cues = dict(l.rstrip("\n").split("|", 1) for l in open(os.path.join(E, "scripts", "exp5_run59_older_cues.txt")) if l.strip())
assert len(old) == 389 == len(cues), (len(old), len(cues))
# SECOND POINTER (the CV chat's proposal, 22 Dec): with the cue covered, do the other words still give the hidden word or the answer? Marked by reading, before any block.
SECOND = {int(k) for k in open(os.path.join(E, "scripts", "exp5_run59_older_second_pointer.txt")).read().split("#")[-1].split("\n", 1)[1].split()}
bad, few, out = [], [], []
for k, x in enumerate(old):
    c = cues[str(k)]
    if x["prompt"].count(c) != 1:
        bad.append((k, c, x["prompt"]))
        continue
    n, idx = spans(x["prompt"], c)
    if idx != list(range(idx[0], idx[-1] + 1)) or idx[-1] >= n - 1:
        bad.append((k, c, "tokens", idx, n))
    if idx[0] - 3 < len(idx):
        few.append(x["name"])
    out.append(dict(name=x["name"], prompt=x["prompt"], target=x["target"], intermediates=x["intermediates"], family=x["family"], also=x.get("also", []), run=x["run"], cue=c, n=n, cue_tokens=idx, second_pointer=int(k in SECOND)))
print(len(out), "facts;", len(bad), "with a problem;", len(few), "with fewer other words before the end of the cue than the cue has (no control block)")
for b in bad:
    print("  ", b)
if bad:
    sys.exit(1)
json.dump({"items": out}, open(os.path.join(E, "data", "exp5-run59-older-facts.json"), "w"), indent=1, ensure_ascii=False)
L = [len(x["cue_tokens"]) for x in out]
print(sum(x["second_pointer"] for x in out), "facts with a second pointer outside the cue;", sum(x["second_pointer"] == 0 and x["name"] not in few for x in out), "without one and with room for the control block")
A = [x["n"] - 1 - x["cue_tokens"][-1] for x in out]
print(f"cue: {np.mean(L):.1f} tokens on average ({min(L)} to {max(L)}); words after the cue: {np.mean(A):.1f} ({min(A)} to {max(A)})")
print("SHA-256 of exp5-run59-older-facts.json:", hashlib.sha256(open(os.path.join(E, "data", "exp5-run59-older-facts.json"), "rb").read()).hexdigest())

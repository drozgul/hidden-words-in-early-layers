"""
Paper 1, for version 6.35 (28 Dec 2026): sharpness of the readouts at the cue minus the other tokens of the prompt (677 first prompts, run 5.12), for the sensory layers instead of the first third. The function of p1_run512_analyze.py is used; first the old values (first third) must come out again.
Run it with:  <python> -I scripts/p1_sensory_sharpness.py       Writes figures/p1-sensory-sharpness.json
"""
import json, os, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); src = open(os.path.join(P1, "scripts", "p1_run512_analyze.py"), encoding="utf8").read(); D = os.path.join(P1, "results", "run 5.12"); old = json.load(open(os.path.join(D, "p1-run512-analysis.json"))); LG = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); prompts = json.load(open(os.path.join(P1, "data", "p1-run512-prompts.json"), encoding="utf8")); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; words = lambda t: memo.setdefault(int(t), tk.decode([int(t)])); O = {}
a, b = 'THIRD, HALF, DRAWS = {"7B": 10, "13B": 12}', "for _ in range(DRAWS):"; assert src.count(a) == 1 and src.count(b) == 1; src = src.replace(b, "for _ in range(20):")          # the many draws are only needed for the borders of the groups
for lab, T in (("first third", {"7B": 10, "13B": 12}), ("sensory", {m: int(LG[m]["sensory"][1]) for m in ("7B", "13B")})):
    q = types.ModuleType("q"); q.__file__ = os.path.join(P1, "scripts", "p1_run512_analyze.py"); exec(compile(src.replace(a, f"THIRD, HALF, DRAWS = {T!r}"), "q", "exec"), q.__dict__)
    for m in ("7B", "13B"):
        r = q.analyse(dict(np.load(os.path.join(D, f"p1-run512-{m}.npz"))), m, prompts, words, lambda s: None)
        if lab == "first third": assert r["name"] == old[m]["name"], m
        k = np.array(old[m]["sharpness"]); O[f"{m} | {lab}"] = dict(layers=[0, T[m]], difference=r["name"], highest_sharpness_percent_of_maximum=round(100 * float(k[:T[m] + 1].max() / k[1:-1].max()), 1)); print(m, lab, O[f"{m} | {lab}"])
json.dump(O, open(os.path.join(P1, "figures", "p1-sensory-sharpness.json"), "w"), indent=1)

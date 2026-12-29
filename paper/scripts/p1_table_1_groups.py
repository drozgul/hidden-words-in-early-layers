"""
Paper 1: counts for Tables 1A and 1B (27 Dec 2026): facts, topics, prompts and different control words per prompt, separately for both experiments. Control words: the hidden words of the other correctly completed facts of the same topic (rule of p1_run510_analyze.py). Writes figures/p1-table-1-groups.json
Run it with:  <python> -I scripts/p1_table_1_groups.py
"""
import json, os, re, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); f = os.path.join(P1, "scripts", "p1_run510_analyze.py"); an = types.ModuleType("an"); an.__file__ = f; exec(compile(open(f, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); X = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; hid = lambda n: an.plain(X[n]["hidden"]); out = {}
for lab, p in (("first, 7B", os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz")), ("second, 7B", os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz")), ("both, 13B", os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"))):
    z = np.load(p); ok = {(str(n), int(c)): int(o) for n, c, o in zip(z["name"], z["cond"], z["ok"]) if str(n) in X}; good = [n for (n, c), o in ok.items() if c == 0 and o]; fam = {}; [fam.setdefault(X[n]["family"], set()).add(hid(n)) for n in good]; k = np.array([len(fam[X[n]["family"]] - {hid(n)}) for n in good]); k = k[k > 0]
    out[lab] = dict(facts=sum(c == 0 for _, c in ok), topics=len({X[n]["family"] for n, c in ok if c == 0}), first_prompts=sum(c == 0 for _, c in ok), control_prompts=sum(c > 0 for _, c in ok), hidden_words=len({hid(n) for n, c in ok if c == 0}), correct=len(good), with_control_words=len(k), control_words=[float(np.median(k)), int(k.min()), int(k.max())]); print(lab, out[lab])
json.dump(out, open(os.path.join(P1, "figures", "p1-table-1-groups.json"), "w"), indent=1)

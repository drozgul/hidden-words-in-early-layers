"""
Paper 1: do the main results depend on our cut-offs? (criticism 1 and 3 of the reading of the Anthropic articles, 26 Dec 2026). Description, after the run.
  a  tests 1 to 3 with other cut-offs: shown = top 3, 5, 10, 20; planet = the hidden word is among the 5, 10, 20 nearest words          b  is the ANSWER shown at the name before the hidden word?
Run it with:  <python> -I scripts/p1_robust_cutoffs.py "<run folder with p1-run510-7B.npz>" [label]       Writes figures/p1-robust-cutoffs-<label>.json
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer

MODEL = os.environ.get("P1_MODEL", "7B"); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"; src = open(os.path.join(P1, "scripts", "p1_run510_analyze.py"), encoding="utf8").read(); a = 'NN = z["near20"][:, :10]'; assert src.count(a) == 1; an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(src.replace(a, 'NN = z["near20"][:, :NK]').replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; dec = lambda k: memo.setdefault(k, tk.decode([k])); z = {k: v for k, v in np.load(os.path.join(run, f"p1-run510-{MODEL}.npz")).items()}; items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); O = {}; f = lambda v: f"{v[0]:5.1f}"
for shown, nk in ((3, 10), (5, 10), (10, 10), (20, 10), (10, 5), (10, 20)):
    an.SHOWN, an.NK = shown, nk; rows = an.facts_table(z, items, dec); O[f"top {shown}, {nk} nearest"] = q = {}
    for lab in ("third", "half"):
        v, t = an.early(rows, 0, lab); ok = ~np.isnan(v[:, 1, 0])
        for k, w in enumerate(("itself", "planet", "either")): q[f"{lab}, {w}"] = dict(hidden=an.interval(v[:, 0, k], t, 95, draws=10000), control=an.interval(v[ok, 1, k], t[ok], 95, draws=10000), minus=an.interval((v[:, 0, k] - v[:, 1, k])[ok], t[ok], 99, draws=10000))
    print(f"top {shown:2d}, {nk:2d} nearest | first half: itself {f(q['half, itself']['hidden'])} ({f(q['half, itself']['control'])}), planet {f(q['half, planet']['hidden'])} ({f(q['half, planet']['control'])}), either {f(q['half, either']['hidden'])} ({f(q['half, either']['control'])}) | first third, either {f(q['third, either']['hidden'])} ({f(q['third, either']['control'])}) | smallest lower end of the 99% intervals {min(q[k]['minus'][1] for k in ('half, itself', 'half, planet', 'third, either')):.1f}", flush=True)
an.SHOWN, an.NK = 10, 10; forms = [str(w) for w in z["forms"]]; num = {w: i for i, w in enumerate(forms)}; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; F = []
for x in items:
    if (x["name"], 0) not in row or z["ok"][row[(x["name"], 0)]] != 1: continue
    i = row[(x["name"], 0)]; s, e = z["offsets"][i], z["offsets"][i + 1]; L = z["top"][s:e][x["cue_tokens"][0]][:, :, :10]; h = num[an.plain(x["hidden"])]; A = {num[w.lower()] for q in x["answers"][0] for w in [str(q).strip()] if w.isalpha() and w.lower() in num}
    if not A: continue
    fl = lambda S: next((l for l in range(int(z["n_layers"]) - 1) if np.isin(L[:, l], list(S)).any()), 99); F.append((fl({h}), fl(A)))
F = np.array(F); n = len(F); O["answer at the name (one-word answers)"] = d = dict(n=n, answer_shown_first_half=int((F[:, 1] < int(z["n_layers"]) // 2).sum()), answer_first=int((F[:, 1] < F[:, 0]).sum()), same_layer=int(((F[:, 1] == F[:, 0]) & (F[:, 0] < 99)).sum()), hidden_first=int((F[:, 0] < F[:, 1]).sum()), neither=int((F.min(1) == 99).sum())); print("at the name, all layers:", d); json.dump(O, open(os.path.join(P1, "figures", f"p1-robust-cutoffs-{label}.json"), "w"), indent=1)

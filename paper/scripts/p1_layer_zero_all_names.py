"""
Paper 1 (27 Dec 2026, exploratory; asked for by the author): layer 0 for ALL 677 names in both models. The state of layer 0 depends only on the token itself, not on the other words and not on the answer. Therefore the prompts that were completed incorrectly are searched, too (marked). Place = exact place of the hidden word among about 100,000 tokens, best token of the name.
Control: the same search for the hidden words of the other facts of the topic (share of name-word pairs among the first 10 and 40 words).
Run it with:  <python> -I scripts/p1_layer_zero_all_names.py       Writes figures/p1-layer-zero-all-names.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); ALL = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); C = os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz"); R7 = os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz"); R13 = os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"); Z = {f: {k: v for k, v in np.load(f).items() if k in ("offsets", "ok", "cond", "name", "top", "token_ids", "place", "forms")} for f in (C, R7, R13)}
for z in Z.values(): z["row"] = {str(n): i for i, (n, c) in enumerate(zip(z["name"], z["cond"])) if c == 0}; z["num"] = {str(w): i for i, w in enumerate(z["forms"])}
T = np.array([x["family"] for x in ALL]); HW = [an.plain(x["hidden"]) for x in ALL]; out = []; ctl = {m: {10: [0, 0], 40: [0, 0]} for m in ("7B", "13B")}
for i, x in enumerate(ALL):
    e = dict(name=x["cue"].strip(), hidden=x["hidden"].strip(), topic=x["family"], first=x["set"] == "old59")
    for m, f in (("7B", C if e["first"] else R7), ("13B", R13)):
        z = Z[f]; r = z["row"].get(x["name"])
        if r is None: e[m] = None; continue
        a = int(z["offsets"][r]); ts = [a + t for t in range(min(x["cue_tokens"][0]), max(x["cue_tokens"][0]) + 1)]; pl = [int(z["place"][t, 0]) for t in ts]; k = int(np.argmin(pl)); e[m] = dict(place=pl[k], token=tk.decode([int(z["token_ids"][ts[k]])]).strip(), correct=int(z["ok"][r]) == 1); others = {HW[j] for j in np.flatnonzero(T == T[i]) if HW[j] != HW[i]}
        for c in (10, 40): S = {int(v) for t in ts for v in z["top"][t, 0, :c]}; ctl[m][c][0] += sum(z["num"].get(w, -9) in S for w in others); ctl[m][c][1] += len(others)
    out.append(e)
O = dict(names=len(out), control={m: {str(c): round(100 * v[0] / v[1], 3) for c, v in q.items()} for m, q in ctl.items()})
for m in ("7B", "13B"): O[m] = {str(c): sum(e[m] is not None and e[m]["place"] <= c for e in out) for c in (1, 10, 40)}; O[m]["n"] = sum(e[m] is not None for e in out); [O[m].__setitem__(f"share {c}", an.interval(np.array([e[m]["place"] <= c for e in out], float), T, 95)) for c in (10, 40)]
best = lambda e: min(e[m]["place"] for m in ("7B", "13B") if e[m]); O["ten"] = sorted([e for e in out if best(e) <= 10], key=best); O["forty"] = sorted([e for e in out if 10 < best(e) <= 40], key=best); json.dump(O, open(os.path.join(P1, "figures", "p1-layer-zero-all-names.json"), "w"), indent=1, ensure_ascii=False)
print({k: v for k, v in O.items() if k not in ("ten", "forty")}); sh = lambda q: "-" if q is None else f"{q['place']:,}{'' if q['correct'] else ' (x)'}"
print("\namong the first ten words in at least one model:", len(O["ten"])); [print(f"  {e['name']:26s} {e['hidden']:14s} token {(e['7B'] or e['13B'])['token']!r:14s} 7B {sh(e['7B']):>12s}   13B {sh(e['13B']):>12s}   {e['topic']}") for e in O["ten"]]
print("\nplaces 11 to 40:", len(O["forty"]), "; ".join(f"{e['name']} > {e['hidden']} ({sh(e['7B'])} | {sh(e['13B'])})" for e in O["forty"]))

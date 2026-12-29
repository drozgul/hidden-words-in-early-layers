"""
Paper 1: the order at the last token with an interval (description). Share of prompts in which the hidden word is shown first, minus the share in which the answer is shown first; bootstrap over topics, 95%.
Run it with:  <python> -I scripts/p1_order_interval.py       Writes figures/p1-order-interval.json
"""
import json, os, re, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); O = {}
for m in ("7B", "13B"):
    z = {k: v for k, v in np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")).items()}; num = {str(w): i for i, w in enumerate(z["forms"])}; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; n = int(z["n_layers"]); V, T = [], []
    for x in items:
        i = row.get((x["name"], 0))
        if i is None or z["ok"][i] != 1: continue
        A = {num[str(q).strip().lower()] for q in x["answers"][0] if re.fullmatch(r"[A-Za-z]+", str(q).strip()) and str(q).strip().lower() in num}
        if not A: continue
        L = z["top"][z["offsets"][i + 1] - 1, :, :10]; h = num[an.plain(x["hidden"])]; first = lambda S: next((l for l in range(n - 1) if np.isin(L[l], list(S)).any()), 99); u, v = first({h}), first(A); V.append(float(u < v) - float(v < u)); T.append(x["family"])
    O[m] = dict(n=len(V), hidden_first=int(sum(v > 0 for v in V)), answer_first=int(sum(v < 0 for v in V)), difference=an.interval(np.array(V), np.array(T), 95)); print(m, O[m])
json.dump(O, open(os.path.join(P1, "figures", "p1-order-interval.json"), "w"), indent=1)

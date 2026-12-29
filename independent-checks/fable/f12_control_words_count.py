"""Reviewer program (Fable, code review). Number of control words per prompt: once per fact (as the programs count) and every word once.   Run:  python -I f12_control_words_count.py"""
import json, os, re
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}
for M in ("7B", "13B"):
    z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); name, cond, ok = z["name"].astype(str), z["cond"], z["ok"]; G = [items[n] for n, c, k in zip(name, cond, ok) if c == 0 and k == 1]; T = np.array([x["family"] for x in G]); H = np.array([re.sub(r"[^a-z]", "", x["hidden"].lower()) for x in G])
    per_fact = np.array([int(((T == t) & (H != h)).sum()) for t, h in zip(T, H)]); per_word = np.array([len(set(H[(T == t) & (H != h)].tolist())) for t, h in zip(T, H)]); f = lambda v: f"median {np.median(v[v > 0]):.0f}, range {v[v > 0].min()} to {v.max()}, mean {v[v > 0].mean():.1f}"
    print(M, len(G), "prompts | without control word:", int((per_fact == 0).sum()), "| once per fact:", f(per_fact), "| every word once:", f(per_word), "| different hidden words:", len(set(H.tolist())), "| prompts whose hidden word is used in 2 or more correct facts of the topic:", int(sum(((T == t) & (H == h)).sum() > 1 for t, h in zip(T, H))))

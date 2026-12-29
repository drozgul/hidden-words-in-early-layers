"""
Paper 1, version 6.1 (27 Dec 2026, description, not planned): what is gained by reading the J-lens at EVERY token? Hidden word itself among the first 10 words, first question, correctly completed prompts:
only at the last token (where Gurnee et al. 2026 searched for the intermediate word of two-step questions), at the name, at every token; first third and first half of the layers. 95% CIs: bootstrap over topics.
Run it with:  <python> -I scripts/p1_last_token_or_every_token.py       Writes figures/p1-last-token-or-every-token.json
"""
import json, os, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); X = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; O = {}
for m in ("7B", "13B"):
    z = dict(np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz"))); N = int(z["n_layers"]); R = [(i, X[str(n)]) for i, (n, c) in enumerate(zip(z["name"], z["cond"])) if c == 0 and z["ok"][i] == 1]; T = np.array([x["family"] for _, x in R]); O[m] = {"n": len(R)}
    for lab, k in (("first third", round(N / 3)), ("first half", N // 2)):
        v = {w: [] for w in ("last token", "name", "every token")}
        for i, x in R: P = z["place"][z["offsets"][i]:z["offsets"][i + 1], :k] <= 10; v["last token"].append(P[-1].any()); v["name"].append(P[x["cue_tokens"][0]].any()); v["every token"].append(P.any())
        O[m][lab] = {w: an.interval(np.array(q, float), T, 95) for w, q in v.items()}; O[m][lab]["every token minus last token, 99%"] = an.interval(np.array(v["every token"], float) - np.array(v["last token"], float), T, 99); O[m][lab]["numbers"] = {w: int(sum(q)) for w, q in v.items()}
    print(m, json.dumps(O[m]))
json.dump(O, open(os.path.join(P1, "figures", "p1-last-token-or-every-token.json"), "w"), indent=1)

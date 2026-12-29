"""
Paper 1 (27 Dec 2026, exploratory; wish of the author: sensory, workspace and motor layers also in the interactive Table S1): how often are the hidden word and the control words shown (first ten words) in every group of layers, at every token, at the name, and at the last token? Groups from run 5.12 (figures/p1-layer-groups.json). Rules of the paper: correctly completed first prompts; control words = hidden words of the other correct facts of the topic, once per fact, mean share per prompt; the first third and the first half must give the values of the frozen analysis (checked). CIs: bootstrap over topics.
Run it with:  <python> -I scripts/p1_layer_groups_shares.py        Writes figures/p1-layer-groups-shares.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); G = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); allit = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); O = {}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
for M in ("first", "7B", "13B"):
    m = "13B" if M == "13B" else "7B"; z = dict(np.load(os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz") if M == "first" else os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz"))); items = [x for x in allit if M != "first" or x["set"] == "old59"]; forms = [str(w) for w in z["forms"]]; stem = np.array([w[:4] for w in forms]); num = {w: i for i, w in enumerate(forms)}; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; N = int(z["n_layers"]); lens = N - 1; w = G[m]["workspace"]
    P = {"first third": (0, round(N / 3) - 1), "first half": (0, N // 2 - 1), "sensory": (0, w[0] - 1), "workspace": tuple(w), "motor": (w[1] + 1, lens - 1)}; R = []
    for x in items:
        i = row.get((x["name"], 0))
        if i is None or z["ok"][i] != 1: continue
        a, b = int(z["offsets"][i]), int(z["offsets"][i + 1]); cue = np.array(x["cue_tokens"][0]); top = z["top"][a:b][:, :lens, :10]; S = {}; h = num[an.plain(x["hidden"])]; ban = np.zeros(len(forms), bool)                      # words and pieces of the prompt are not counted (rule of the paper)
        for u in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()):
            for v in (u, u + "s", u.rstrip("s")):
                if v in num: ban[num[v]] = True
        pc = {tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [u[:4] for u in pc if u.isalpha() and u in num]); ban[h] = False; out = set(np.flatnonzero(ban).tolist())
        for g, (p, q) in P.items():
            for pl, at in (("every token", slice(None)), ("name", cue), ("last token", slice(-1, None))): S[g, pl] = set(np.unique(top[at][:, p:q + 1]).tolist()) - out
        R.append((x["family"], h, S))
    T = np.array([r[0] for r in R]); H = np.array([r[1] for r in R]); O[M] = dict(n=len(R), ranges={k: list(v) for k, v in P.items()})
    for g in P:
        for pl in ("every token", "name", "last token"):
            h = np.array([H[i] in R[i][2][g, pl] for i in range(len(R))], float); c = np.full(len(R), np.nan)
            for i in range(len(R)):
                k = H[(T == T[i]) & (H != H[i])]
                if len(k): c[i] = np.mean([v in R[i][2][g, pl] for v in k])
            k = ~np.isnan(c); O[M][f"{g} | {pl}"] = dict(hidden=an.interval(h, T, 95), control=an.interval(c[k], T[k], 95), difference=an.interval(h[k] - c[k], T[k], 99))
    ring = json.load(open(os.path.join(P1, "figures", f"p1-three-rings-{M}.json")))
    for g in ("first third", "first half"): assert [O[M][f"{g} | every token"][k][0] for k in ("hidden", "control")] == [ring[g]["Sun itself"][k][0] for k in ("hidden", "control")], (M, g, O[M][f"{g} | every token"], ring[g]["Sun itself"])
    print(f"\n{M}: n = {len(R)}; {P}"); [print(f"   {k:28s} hidden {v['hidden'][0]:5.1f} ({v['hidden'][1]:.1f} to {v['hidden'][2]:.1f})   control {v['control'][0]:5.1f}   difference {v['difference']}") for k, v in O[M].items() if "|" in k]
json.dump(O, open(os.path.join(P1, "figures", "p1-layer-groups-shares.json"), "w"), indent=1)

"""
Paper 1 (28 Dec 2026), after the review of version 6.35: the rule for the planets of control words. A planet is a shown word that has the target among its ten nearest words.
  rule of the frozen analysis   words of the prompt and all forms of the HIDDEN WORD of the prompt are no planets, neither for the hidden word nor for the control words. Forms of a control word (Greek for Greece) can be its planets.
  symmetric rule                for every target (hidden word or control word), forms of this target are no planets. The hidden word of the prompt and its forms can now be planets of control words.
For the planned tests 2 and 3, for the first half and the sensory layers: values with both rules, also with moons, 99% CIs of the differences. Also the size of the searched region, counted only in words of the word map. The first rule must give the values of the paper.
Run it with:  <python> -I scripts/p1_planet_rule_check.py       Writes figures/p1-planet-rule-check.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); IT = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; LG = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); REF = json.load(open(os.path.join(P1, "figures", "p1-sensory-numbers.json"))); O = {}
for m in ("7B", "13B"):
    z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); off, top, ids, name = z["offsets"], z["top"][:, :, :10], z["token_ids"], z["name"].astype(str); W = z["forms"].astype(str); num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); NN = z["near20"][:, :10]; on = NN[:, 0] >= 0; N = int(z["n_layers"]); P = []
    for i in np.flatnonzero((z["cond"] == 0) & (z["ok"] == 1)):
        x = IT[name[i]]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; ban = np.zeros(len(W), bool); ban[[num[v] for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num]] = True; pc = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); base = ban.copy(); ban[h] = False; P.append((x["family"], h, ban, base, a, b))
    T, H = np.array([p[0] for p in P]), np.array([p[1] for p in P]); O[m] = dict(n=len(P))
    for r, k in (("first third", round(N / 3)), ("first half", N // 2), ("sensory", int(LG[m]["sensory"][1]) + 1)):
        V = np.full((len(P), 2, 2, 3), np.nan); size = []                                       # prompt x rule x (hidden word, control words) x (planet, itself or planet, itself or planet or moon)
        for i, (t, h, ban, base, a, b) in enumerate(P):
            w = np.unique(top[a:b, :k]); w = w[w >= 0]; S = np.zeros(len(W), bool); S[w[~ban[w]]] = True; src = w[~ban[w] & on[w]]; c = H[(T == t) & (H != h)]
            for rule in (0, 1):
                def both(g):
                    """(planet shown, moon shown) for the word g: steps from the shown words to their nearest words and from these to their nearest words; forms of h (first rule) or of g (symmetric rule) are no steps"""
                    no = stem[h if rule == 0 else g]; s = src[stem[src] != no]; y = np.unique(NN[s]); y = y[y >= 0]; y = y[~ban[y]]; pl = bool((y == g).any()); u = y[(stem[y] != no) & on[y]]; return pl, bool((NN[u] == g).any()) and not ban[g]
                a_, b_ = both(h); V[i, rule, 0] = a_, S[h] or a_, S[h] or a_ or b_
                if len(c): memo = {g: both(g) for g in set(c.tolist())}; V[i, rule, 1] = np.mean([memo[g][0] for g in c]), np.mean([S[g] or memo[g][0] for g in c]), np.mean([S[g] or any(memo[g]) for g in c])
            x0 = src[stem[src] != stem[h]]; y1 = np.unique(NN[x0]); y1 = y1[y1 >= 0]; y1 = y1[~ban[y1]]; r1 = np.union1d(src, y1); y2 = np.unique(NN[y1[(stem[y1] != stem[h]) & on[y1]]]); y2 = y2[y2 >= 0]; y2 = y2[~ban[y2]]; size.append((int(S.sum()), int(on[src].sum()), int(on[r1].sum()), int(on[np.union1d(r1, y2)].sum())))
        g = ~np.isnan(V[:, 0, 1, 0])
        O[m][f"{r} | size of the region"] = dict(zip(("shown words, all forms", "shown words of the map", "with their nearest words", "and with the nearest words of these"), (int(v) for v in np.median(np.array(size), 0)))); print(m, r, O[m][f"{r} | size of the region"])
        for j, what in enumerate(("planet", "either", "with moons")):
            e = {}
            for rule, n in enumerate(("rule of the frozen analysis", "symmetric rule")): d = V[g, rule, 0, j] - V[g, rule, 1, j]; e[n] = dict(hidden=round(100 * float(V[:, rule, 0, j].mean()), 1), control=round(100 * float(V[g, rule, 1, j].mean()), 1), difference=an.interval(d, T[g], 99))
            q = REF[m][f"{r} | every token"][what] if what != "with moons" else (lambda v: dict(hidden=v["hidden"], control=v["control"]))(json.load(open(os.path.join(P1, "figures", f"p1-three-rings-{m}.json")))[r]["Sun, planets or moons"] if r != "sensory" else json.load(open(os.path.join(P1, "figures", f"p1-sensory-checks-{m}-d.json")))["result"]["first half"]["Sun, planets or moons"]); assert (e["rule of the frozen analysis"]["hidden"], e["rule of the frozen analysis"]["control"]) == (q["hidden"][0], q["control"][0]), (m, r, what, e, q); O[m][f"{r} | {what}"] = e; print(m, r, what, e)
json.dump(O, open(os.path.join(P1, "figures", "p1-planet-rule-check.json"), "w"), indent=1)

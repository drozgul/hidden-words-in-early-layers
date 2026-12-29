"""
Paper 1 (28 Dec 2026, exploratory; proposed by the review of version 6.35): find the hidden word at the cue WITHOUT knowing it. All words that the J-lens shows at the cue in the sensory layers are ranked by a simple rule; the hidden word is only used at the end, to look at its place in this ranking.
  words    words of the word map; words of the prompt are left out (rule of the paper)        shown    among the first ten words at one or more tokens of the cue
  rarity   log(N / n): N = all first prompts of the data set that the model read, n = those at whose cue the word is shown in the sensory layers (no use of the hidden words)
  rules    layers = number of sensory layers in which the word is shown;   places = sum of 1 / best place over the sensory layers;   each with and without rarity
Step "develop": only the first experiment (7B model, 214 correctly completed prompts). Step "test": the rule named in "Rank at the cue - rule (fixed).md", new prompts of the 7B model and both groups of prompts of the 13B model.
Run it with:  <python> -I scripts/p1_rank_at_cue.py develop|test       "test" writes figures/p1-rank-at-cue.json
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); IT = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; FIRST = os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz"); FIRST = FIRST if os.path.exists(FIRST) else os.path.expanduser("~/Library/Caches/my-studies-tmp/p1/on59b/p1-run510-7B.npz"); RULES = ("layers", "layers x rarity", "places", "places x rarity")
def data(path, last, want=lambda x: True):
    """for every first prompt: words shown at the cue with the number of layers and the sum of 1 / best place"""
    z = np.load(path); off, top, ids = z["offsets"], z["top"][:, :, :10], z["token_ids"]; W = z["forms"].astype(str); num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); on = z["near20"][:, 0] >= 0; P = []
    for n, c, k, i in zip(z["name"].astype(str), z["cond"], z["ok"], range(len(z["name"]))):
        if c or n not in IT or not want(IT[n]): continue
        x = IT[n]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; ban = np.zeros(len(W), bool); ban[[num[v] for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num]] = True; pc = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); L = top[a + np.array(x["cue_tokens"][0])][:, :last + 1]; best = {}
        for l in range(last + 1):
            for r in range(9, -1, -1):
                for w in L[:, l, r]:
                    if w >= 0 and on[w] and not ban[w]: best.setdefault(int(w), {})[l] = r + 1
        P.append(dict(n=n, t=x["family"], h=h, ok=bool(k == 1), layers={w: len(v) for w, v in best.items()}, places={w: sum(1 / r for r in v.values()) for w, v in best.items()}, x=x))
    return P, W
def rank(P, rule):
    """place of the hidden word and of the control words in the ranking of every correctly completed prompt (0 = not shown at the cue)"""
    N = len(P); n = {}
    for d in P:
        for w in d["layers"]: n[w] = n.get(w, 0) + 1
    G = [d for d in P if d["ok"]]; T, H = np.array([d["t"] for d in G]), np.array([d["h"] for d in G]); out, ctl, size, order = [], [], [], []
    for d in G:
        s = d["places" if rule.startswith("places") else "layers"]; v = {w: q * (np.log(N / n[w]) if rule.endswith("rarity") else 1) for w, q in s.items()}; o = sorted(v, key=lambda w: (-v[w], -d["places"][w], w)); pl = {w: i + 1 for i, w in enumerate(o)}; c = [int(g) for g in H[(T == d["t"]) & (H != d["h"])]]; out.append(pl.get(d["h"], 0)); ctl.append([pl.get(g, 0) for g in c]); size.append(len(o)); order.append(o[:10])
    return np.array(out), ctl, T, size, order, G
def table(P, rule):
    p, c, T, size, order, G = rank(P, rule); R = dict(n=len(p), words_per_prompt=float(np.median(size)))
    for k in (1, 3, 10): R[f"first {k}"] = dict(hidden=an.interval([0 < v <= k for v in p], T, 95), control=an.interval([np.mean([0 < v <= k for v in q]) for q in c if q], [t for t, q in zip(T, c) if q], 95))
    R["median place when shown"] = float(np.median(p[p > 0])); return R, order, G
E = {"7B": 21, "13B": 24}
if sys.argv[1] == "develop":
    P, W = data(FIRST, E["7B"], lambda x: x["set"] == "old59")
    for rule in RULES: r, _, _ = table(P, rule); print(f"{rule:18s} first {r['first 1']['hidden'][0]:5.1f}%   first three {r['first 3']['hidden'][0]:5.1f}%   first ten {r['first 10']['hidden'][0]:5.1f}% (control words {r['first 10']['control'][0]}%)   median place {r['median place when shown']:.0f} of {r['words_per_prompt']:.0f} words   n {r['n']}")
else:
    rule = re.search(r"\*\*Rule:\*\* `([^`]+)`", open(os.path.join(P1, "Rank at the cue - rule (fixed).md"), encoding="utf8").read()).group(1); assert rule in RULES; O = dict(rule=rule); F = lambda m: os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")
    for lab, path, last, want in (("7B, first experiment (development)", FIRST, 21, lambda x: x["set"] == "old59"), ("7B, new prompts", F("7B"), 21, lambda x: True), ("13B, both experiments", F("13B"), 24, lambda x: True), ("13B, new prompts", F("13B"), 24, lambda x: x["set"] != "old59")):
        P, W = data(path, last, want); O[lab], order, G = table(P, rule); print(lab, json.dumps(O[lab]))
        if lab != "13B, new prompts": O[lab]["examples"] = {g["x"]["cue"].strip(): [W[w] for w in o] for g, o in zip(G, order) if g["x"]["cue"].strip() in ("Vasco da Gama", "Red Sox", "Parthenon", "cider", "Miles Davis", "Elon Musk")}; print("   ", O[lab]["examples"])
    json.dump(O, open(os.path.join(P1, "figures", "p1-rank-at-cue.json"), "w"), indent=1, ensure_ascii=False)

"""
Paper 1: "from a planet to the hidden word" calculated a second time, written new with plain Python sets (nothing is taken from p1_planet_then_sun.py or the frozen analysis).
  one   the first planet is one word (the smallest word number, as in the first program)      all   the mean over ALL planets that are shown in this first layer (no choice needed)
Run it with:  <python> -I scripts/p1_planet_then_sun_second.py 7B|13B "<run folder>"
"""
import json, os, re, sys
from statistics import mean, median
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); model, run = sys.argv[1:3]; tok = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); z = np.load(os.path.join(run, f"p1-run510-{model}.npz")); name, cond, off, ok, ids, word, near, layers = (z[k] for k in ("name", "cond", "offsets", "ok", "token_ids", "forms", "near20", "n_layers")); top = z["top"][:, :, :10]; layers = int(layers); word = [str(w) for w in word]; number = {w: i for i, w in enumerate(word)}
where = {str(n): i for i, (n, c) in enumerate(zip(name, cond)) if c == 0}; one, every, n = [], [], 0
for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]:
    i = where.get(x["name"])
    if i is None or ok[i] != 1: continue
    n += 1; sun = re.sub(r"[^a-z]", "", x["hidden"].strip().lower()); a, b = int(off[i]), int(off[i + 1]); said = set()
    for w in re.findall(r"[a-z]+", x["sentences"][0].lower()): said |= {w, w + "s", w.rstrip("s")}
    starts = {p[:4] for p in (tok.decode([int(t)]).strip().lower() for t in ids[a:b]) if p.isalpha() and p in number}; out = lambda w: w != sun and (w in said or w[:4] in starts or w[:4] == sun[:4]); shown = [{word[k] for k in np.unique(top[a:b, l]) if k >= 0} for l in range(layers - 1)]
    round_ = lambda w: [word[k] for k in near[number[w], :10] if k >= 0]; first = next((l for l, s in enumerate(shown) if sun in s), None); hit = None
    for l in range(layers // 2):
        P = [w for w in sorted(shown[l], key=number.get) if not out(w) and sun in round_(w)]
        if P: hit = l; break
    if hit is None or (first is not None and first <= hit): continue
    before = set().union(*shown[:hit + 1]); half, full = set().union(*shown[hit + 1:layers // 2]) if hit + 1 < layers // 2 else set(), set().union(*shown[hit + 1:]); V = []
    for w in P:
        others = [v for v in round_(w) if v != sun and not out(v) and v not in before]
        if others: V.append((mean(v in half for v in others), mean(v in full for v in others)))
    if not V: continue
    gap = (first if first is not None else layers - 1) - hit; one.append((sun in half, V[0][0], sun in full, V[0][1], gap)); every.append((sun in half, mean(v[0] for v in V), sun in full, mean(v[1] for v in V), gap, len(P)))
for lab, R in (("one planet ", one), ("all planets", every)): print(f"{lab}: {len(R)} of {n} prompts | first half: hidden word {100 * mean(r[0] for r in R):.1f}%, other neighbors {100 * mean(r[1] for r in R):.1f}% | all layers: {100 * mean(r[2] for r in R):.1f}% and {100 * mean(r[3] for r in R):.1f}% | middle distance {median(r[4] for r in R):g} layers")
print("prompts with more than one planet in the first layer:", sum(r[5] > 1 for r in every)); f = json.load(open(os.path.join(P1, "figures", f"p1-planet-then-sun-run510-{model}.json"))); print("first program:", f["planet_first"], *(f[k][0] for k in ("sun_follows_to_15", "other_neighbors_to_15", "sun_follows_to_30", "other_neighbors_to_30")), f["middle_number_of_layers_between"])

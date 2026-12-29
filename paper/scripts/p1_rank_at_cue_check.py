"""
Paper 1 (28 Dec 2026): second calculation of the ranking at the cue (p1_rank_at_cue.py), written separately and in another way: it starts from the saved TOKENS (not from the saved words), finds the cue itself in the text of the prompt, and calculates the ranking with plain Python.
Run it with:  <python> -I scripts/p1_rank_at_cue_check.py
"""
import collections, json, math, os, re
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
raw = json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))
items = raw if isinstance(raw, list) else next(v for v in raw.values() if isinstance(v, list))
by_name = {x["name"]: x for x in items}
SAVED = json.load(open(os.path.join(P1, "figures", "p1-rank-at-cue.json")))
form = {}
def word(t):
    if t not in form: s = tk.decode([int(t)]).strip().lower(); form[t] = s if s.isalpha() else ""
    return form[t]
def cue_positions(ids, cue):
    """token numbers whose letters overlap with the last place of the cue in the prompt"""
    text, spans = "", []
    for t in ids: s = tk.decode([int(t)], skip_special_tokens=True); spans.append((len(text), len(text) + len(s))); text += s
    a = text.rfind(cue); assert a >= 0, (cue, text); b = a + len(cue); return [i for i, (u, v) in enumerate(spans) if v > a and u < b and v > u]
def run(file, last, want):
    z = np.load(os.path.join(P1, file)); names, cond, ok, off, top, ids = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["top_token"], z["token_ids"]; on_map = set(z["forms"].astype(str)[z["map_words"]]); prompts, differ = [], 0
    for i, n in enumerate(names):
        if cond[i] != 0 or not want(by_name[n]): continue
        x = by_name[n]; t = ids[off[i]:off[i + 1]]; pos = cue_positions(t, x["cue"]); differ += pos != list(x["cue_tokens"][0]); said = set(re.findall("[a-z]+", x["sentences"][0].lower())); said |= {w + "s" for w in said} | {w.rstrip("s") for w in said}; four = {word(j)[:4] for j in t if len(word(j)) >= 3}; seen = collections.defaultdict(dict)
        for layer in range(last + 1):
            for p in pos:
                for place, j in enumerate(top[off[i] + p, layer, :10], 1):
                    w = word(int(j))
                    if w in on_map and w not in said and w[:4] not in four: seen[w][layer] = min(place, seen[w].get(layer, 99))
        prompts.append((x, bool(ok[i] == 1), seen))
    count = collections.Counter(w for _, _, s in prompts for w in s); N = len(prompts); result = []
    good = [(x, s) for x, k, s in prompts if k]
    for x, s in good:
        order = sorted(s, key=lambda w: (-len(s[w]) * math.log(N / count[w]), -sum(1 / v for v in s[w].values()))); place = {w: k for k, w in enumerate(order, 1)}; h = x["hidden"].lower(); others = [y["hidden"].lower() for y, _ in good if y["family"] == x["family"] and y["hidden"].lower() != h]; result.append((x, place.get(h, 0), [place.get(o, 0) for o in others]))
    return result, differ
for m, file, last, sets in (("7B", "results/run 5.10/7B/p1-run510-7B.npz", 21, {"7B, new prompts": lambda x: True}), ("13B", "results/run 5.10/13B/p1-run510-13B.npz", 24, {"13B, both experiments": lambda x: True, "13B, new prompts": lambda x: x["set"] != "old59"})):
    for title, want in sets.items():          # the rarity is counted over all first prompts of the same set
        q, differ = run(file, last, want); print(f"{m}: cue found at other tokens than in the data file: {differ} prompts"); old = SAVED[title]; line = []
        for k in (1, 3, 10): h = 100 * np.mean([0 < p <= k for _, p, _ in q]); c = 100 * np.mean([np.mean([0 < v <= k for v in o]) for _, _, o in q if o]); line.append(f"first {k}: {h:.1f} / {c:.1f} (saved {old[f'first {k}']['hidden'][0]:.1f} / {old[f'first {k}']['control'][0]:.1f})")
        print(f"  {title}, n = {len(q)} (saved {old['n']}): " + "; ".join(line))

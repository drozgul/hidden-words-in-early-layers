"""Reviewer program (Fable, code review). Table 8 (influence of the question) recalculated from the saved places: hidden word at the cue and at the last token, first and second prompt, by group of layers.
Also the order of the hidden word and its planets in the sensory layers (Figure 6A) and "two layers in a row".     Run:  python -I f14_table8.py"""
import json, os, re
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
for M, G in (("7B", {"sensory": (0, 22), "first third": (0, 11), "first half": (0, 16), "workspace": (22, 29), "motor (without the last layer)": (29, 31), "second half": (16, 31)}), ("13B", {"sensory": (0, 25), "first third": (0, 13), "first half": (0, 20), "workspace": (25, 33), "motor (without the last layer)": (33, 39), "second half": (20, 39)})):
    z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); name, cond, ok, off, place, ids = z["name"].astype(str), z["cond"], z["ok"], z["offsets"], z["place"], z["token_ids"]; row = {(n, int(c)): i for i, (n, c) in enumerate(zip(name, cond))}; good = [n for (n, c), i in row.items() if c == 0 and ok[i] == 1]; print(f"\n{M}: {len(good)} prompts, place has {place.shape[1]} layers")
    for g, (lo, hi) in G.items():
        r = []
        for n in good:
            x = items[n]; v = []
            for c in (0, 1): i = row[n, c]; a, b = int(off[i]), int(off[i + 1]); v += [(place[a + np.array(x["cue_tokens"][c]), lo:hi] <= 10).any(), (place[b - 1, lo:hi] <= 10).any()]
            r.append(v)
        r = 100 * np.array(r, float).mean(0); print(f"   {g:32s} layers {lo:2d} to {hi - 1:2d} | cue: needed {r[0]:.1f}, not needed {r[2]:.1f}, difference {r[0] - r[2]:.1f} | last token: needed {r[1]:.1f}, not needed {r[3]:.1f}, difference {r[1] - r[3]:.1f}")
    # order of the hidden word and its planets, sensory layers, every token; two layers in a row at the same token of the cue
    forms = z["forms"].astype(str); num = {w: i for i, w in enumerate(forms)}; top = z["top"][:, :, :10]; NN = z["near20"][:, :10]; lo, hi = G["sensory"]; cnt = dict(planet_first=0, hidden_first=0, same=0, neither=0); two = 0
    for n in good:
        x = items[n]; i = row[n, 0]; a, b = int(off[i]), int(off[i + 1]); h = num[re.sub(r"[^a-z]", "", x["hidden"].lower())]; words = re.findall(r"[a-z]+", x["sentences"][0].lower()); exact = set(words) | {w + "s" for w in words} | {w.rstrip("s") for w in words}; stems = {p[:4] for p in (tk.decode([int(t)]).strip().lower() for t in ids[a:b]) if p.isalpha() and p in num}
        isp = lambda w: w >= 0 and h in NN[w] and forms[w] not in exact and forms[w][:4] not in stems and forms[w][:4] != forms[h][:4]; fh = next((l for l in range(lo, hi) if (top[a:b, l] == h).any()), 99); fp = next((l for l in range(lo, hi) if any(isp(int(w)) for w in np.unique(top[a:b, l]))), 99)
        cnt["neither" if fh == fp == 99 else "same" if fh == fp else "planet_first" if fp < fh else "hidden_first"] += 1; q = place[a + np.array(x["cue_tokens"][0]), lo:hi] <= 10; two += bool((q[:, 1:] & q[:, :-1]).any())
    print("   order in the sensory layers:", {k: f"{v} ({100 * v / len(good):.1f}%)" for k, v in cnt.items()}, f"| two layers in a row at the same token of the cue: {100 * two / len(good):.1f}%")

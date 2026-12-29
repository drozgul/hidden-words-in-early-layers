"""
Paper 1 (27 Dec 2026, exploratory; question of the author: where does the target word lie in every layer, together with its planets, moons and unrelated words - in the center or in the periphery?). Rules: "Location of the target word - definitions (before the calculation).md".
Places in the list of the J-lens: center 1-10, rim 11-40, outside > 40. Kinds of words: 0 Sun, 1 planet, 2 moon, 3 unrelated (on the map), 4 not counted (word pieces, signs, words of the prompt, other forms of the target). The same for every control word as the target; mean per prompt.
Run it with:  <python> -I scripts/p1_location.py 7B|13B        Writes figures/p1-location-<model>.json
"""
import json, os, re, sys, time, types
import numpy as np
from tokenizers import Tokenizer
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
t0 = time.time(); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); q = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); z = {k: q[k] for k in ("n_layers", "name", "cond", "offsets", "ok", "place", "top", "token_ids", "forms", "near20")}; items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))
forms = [str(w) for w in z["forms"]]; num = {w: i for i, w in enumerate(forms)}; stem = np.array([w[:4] for w in forms]); NN = z["near20"][:, :10]; on = NN[:, 0] >= 0; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; N = int(z["n_layers"]); R = []
for x in items:
    i = row.get((x["name"], 0))
    if i is None or z["ok"][i] != 1: continue
    a, b = z["offsets"][i], z["offsets"][i + 1]; h = num[an.plain(x["hidden"])]; ban = np.zeros(len(forms), bool)
    for w in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()):
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False
    R.append(dict(t=x["family"], h=h, ban=ban, name=a + max(x["cue_tokens"][0]), last=b - 1))
T = np.array([r["t"] for r in R]); H = np.array([r["h"] for r in R]); L = z["place"].shape[1]; PL = {h: (NN == h).any(1) & on & (stem != stem[h]) for h in set(H.tolist())}


def kinds(u, h, ban):
    """kind of every word number in u (-1 = no word of the map) for the target h"""
    k = np.full(u.shape, 4, np.int8); ok = u >= 0; w = u[ok]; g = on[w] & ~ban[w] & (stem[w] != stem[h]); p = PL[h] & ~ban; pl = g & p[w]; mo = g & ~pl & p[NN[w]].any(1); v = np.full(len(w), 4, np.int8); v[g] = 3; v[mo] = 2; v[pl] = 1; v[w == h] = 0; k[ok] = v
    return k


O = dict(model=M, n=len(R), layers=L, where={})
for where in ("name", "last"):
    K = np.zeros((len(R), 2, L, 2, 5)); K[:, 1] = np.nan; place = np.array([z["place"][r[where]] for r in R]); C2 = np.full((len(R), L, 2), np.nan); deg = np.full((len(R), L, 5), np.nan); pct = np.full((len(R), L, 2), np.nan)      # composition: prompt x (Sun, control) x layer x (center, rim) x kind
    for i, r in enumerate(R):
        u = z["top"][r[where]]; ks = kinds(u, r["h"], r["ban"]); ctl = sorted({int(c) for c in H[(T == T[i]) & (H != H[i])]}); kc = [kinds(u, c, r["ban"]) for c in ctl]
        for j, s in enumerate((slice(0, 10), slice(10, 40))):
            K[i, 0, :, j] = np.stack([(ks[:, s] == k).sum(1) for k in range(5)], 1)
            if ctl: K[i, 1, :, j] = np.mean([np.stack([(y[:, s] == k).sum(1) for k in range(5)], 1) for y in kc], 0); C2[i, :, j] = np.mean([(u[:, s] == c).any(1) & ~r["ban"][c] for c in ctl], 0)
        for l in range(L):                                                                                                                                     # place on the word map: how many of the other shown words (first 40) have this word among their 10 nearest words
            w = np.unique(u[l]); w = w[w >= 0]; w = w[on[w] & ~r["ban"][w] & ((stem[w] != stem[r["h"]]) | (w == r["h"]))]
            if len(w) < 5: continue
            d = np.array([(NN[w] == v).any(1).sum() for v in w]); kw = kinds(w, r["h"], r["ban"])
            for k in range(4):
                if (kw == k).any(): deg[i, l, k] = d[kw == k].mean()
            deg[i, l, 4] = d.mean(); f = lambda v: float(((d < d[v]).sum() + 0.5 * ((d == d[v]).sum() - 1)) / (len(w) - 1))
            if (kw == 0).any(): pct[i, l, 0] = f(int(np.flatnonzero(kw == 0)[0]))
            c = [f(int(np.flatnonzero(w == v)[0])) for v in ctl if v in w]
            if c: pct[i, l, 1] = np.mean(c)
    ci = lambda v: an.interval(v, T, 95); has = ~np.isnan(C2[:, 0, 0]); rows = []
    for l in range(L):
        p = place[:, l]; e = dict(layer=l, median_place=int(np.median(p)), quartiles=[int(v) for v in np.percentile(p, [25, 75])], first=ci(p == 1), center=ci(p <= 10), rim=ci((p > 10) & (p <= 40)), near=ci((p > 40) & (p <= 1000)), far=ci(p > 1000), control_center=an.interval(C2[has, l, 0], T[has], 95), control_rim=an.interval(C2[has, l, 1], T[has], 95))
        e["kinds"] = {n: [round(float(v), 3) for v in np.nanmean(K[:, a_, l, b_], 0)] for n, a_, b_ in (("center", 0, 0), ("rim", 0, 1), ("center, control", 1, 0), ("rim, control", 1, 1))}; g = ~np.isnan(deg[:, l, 0]); e["shown_in_40"] = int(g.sum())
        if g.sum() >= 15: e["pointing"] = {n: round(float(np.nanmean(deg[g, l, k])), 2) for k, n in enumerate(("Sun", "planets", "moons", "unrelated", "all"))}; e["map_place"] = round(100 * float(np.nanmean(pct[g, l, 0])), 1)
        g = ~np.isnan(pct[:, l, 1]); e["control_map_place"] = [int(g.sum()), round(100 * float(np.nanmean(pct[g, l, 1])), 1)] if g.sum() >= 15 else None; rows.append(e)
    ls = {("7B", "name"): range(6, 11), ("7B", "last"): range(23, 29), ("13B", "name"): range(7, 13), ("13B", "last"): range(28, 36)}[(M, where)]; S = np.concatenate([K[place[:, l] <= 10, 0, l, 0] for l in ls]); O.setdefault("surroundings", {})[where] = dict(layers=[ls[0], ls[-1]], readouts=len(S), kinds=[round(float(v), 2) for v in S.mean(0)])      # what stands on the first ten places when the target word is among them
    O["where"][where] = rows; np.savez_compressed(os.path.join(os.path.join(P1, "results", "cache"), f"location-{M}-{where}.npz"), K=K, place=place, C2=C2, deg=deg, pct=pct, T=T, H=H)
json.dump(O, open(os.path.join(P1, "figures", f"p1-location-{M}.json"), "w"), indent=1); print(f"{M}: {len(R)} prompts, {time.time() - t0:.0f} s")
for where in ("name", "last"):
    print(f"\n{M}, {'LAST TOKEN OF THE NAME' if where == 'name' else 'LAST TOKEN OF THE PROMPT'}\nlayer | median place | center % | rim % | 41-1000 % | >1000 % | control: center, rim % | kinds in the first 10: Sun planet moon unrelated not-counted | rim (30): ...")
    for e in O["where"][where]: print(f"{e['layer']:3d} | {e['median_place']:6d} | {e['center'][0]:5.1f} | {e['rim'][0]:5.1f} | {e['near'][0]:5.1f} | {e['far'][0]:5.1f} | {e['control_center'][0]:4.1f} {e['control_rim'][0]:4.1f} | " + " ".join(f"{v:4.2f}" for v in e["kinds"]["center"]) + " | " + " ".join(f"{v:5.2f}" for v in e["kinds"]["rim"]) + (f" | points to it: Sun {e['pointing']['Sun']}, planets {e['pointing']['planets']}, moons {e['pointing']['moons']}, unrel. {e['pointing']['unrelated']}; place on map {e['map_place']} (control {e['control_map_place']})" if "pointing" in e else ""))

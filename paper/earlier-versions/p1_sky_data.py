"""
Paper 1: data for the 3D page "The sky of one prompt" (the author's idea, 26 Dec 2026). Step 1: which prompts have the richest sky in layers 0-15?
  planet  the hidden word            shown = in the J-lens top 10 at some token of the prompt in this layer
  moon    a shown word that is one of the planet's 100 nearest words on the word map (close moon: the planet is one of the moon's own 10 nearest words)
  region  the 10 nearest words around a moon
Run it with:  <python> -I scripts/p1_sky_data.py rank "<cache folder>"      then:  <python> -I scripts/p1_sky_data.py page "<cache folder>" name1 name2 ...
"""
import json, os, re, sys
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment"); CACHE = sys.argv[2]
src = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}; near_file = os.path.join(CACHE, "near10.npz")
cut = src.index("used = np.unique(np.concatenate") if os.path.exists(near_file) else src.index("J = np.flatnonzero(right); R = np.zeros")                      # the word map U, the shown words S and the 10 nearest NN: the same code as for the main numbers
exec(compile(src[:cut], "early", "exec"), g); F, S, U, W, at, forms, H, fam, right, z, off, row, tk, num, stem = (g[k] for k in ("F", "S", "U", "W", "at", "forms", "H", "fam", "right", "z", "off", "row", "tk", "num", "stem"))
if os.path.exists(near_file): NN = np.load(near_file)["NN"]
else: NN = g["NN"]; np.savez_compressed(near_file, NN=NN)


def layout(ws, pairs, planet_rank, seed=1, steps=900):
    """3D places that keep the NEIGHBORHOODS, not the exact distances: in 4,096 dimensions almost all words are equally far from each other.
    A moon and its 10 nearest words are pulled together (the closer on the map, the closer in the picture), related words are pulled toward the planet (place 0), all other words only push each other away.
    ws = word numbers, pairs = (moon, one of its 10 nearest), planet_rank = place of every word among the planet's neighbors"""
    V = U[at[ws]]; C = V @ V.T; n = len(ws); D = np.full((n, n), .95); w = np.full((n, n), .6); pull = np.zeros((n, n), bool)
    for q in range(1, n):
        if planet_rank[q] <= 100: D[0, q] = D[q, 0] = .3 + .45 * planet_rank[q] / 100; w[0, q] = w[q, 0] = 6; pull[0, q] = pull[q, 0] = True
    for a, b in pairs:
        if 0 in (a, b): D[a, b] = D[b, a] = .24; w[a, b] = w[b, a] = 30
        else: D[a, b] = D[b, a] = np.clip(.44 - .35 * C[a, b], .16, .4); w[a, b] = w[b, a] = 22
        pull[a, b] = pull[b, a] = True
    np.fill_diagonal(w, 0); r = np.random.default_rng(seed); X = r.normal(0, .5, (n, 3)); m, v = np.zeros((n, 3)), np.zeros((n, 3))
    for k in range(1, steps + 1):
        d = X[:, None] - X[None]; q = np.sqrt((d ** 2).sum(-1) + 1e-6); f = w * (q - D) / q; f[~pull & (q > D)] = 0; G = (f[..., None] * d).sum(1) / 20 + .01 * X; m = .9 * m + .1 * G; v = .99 * v + .01 * G ** 2
        X = X - .03 * (1 - .9 * k / steps) * (m / (1 - .9 ** k)) / (np.sqrt(v / (1 - .99 ** k)) + 1e-6)
    return X


def page(names):
    P = []
    for nm in names:
        j = next(i for i, f in enumerate(F) if f["name"] == nm); f = F[j]; h = H[j]; c = U @ U[at[h]]; o = np.argsort(-c, kind="stable"); rank = np.empty(len(W), int); rank[o] = np.arange(len(W)); T, ban, no = S[(j, 0)]; i = row[(nm, 0)]; ids = z["token_ids"][off[i]:off[i + 1]]; L = []
        for l in range(16):
            m, pl = {}, []
            for a in range(T.shape[0]):
                for p in range(10):
                    k = int(T[a, l, p])
                    if k == h: pl.append([a, p + 1])
                    elif k >= 0 and not no[k] and at[k] >= 0 and rank[at[k]] <= 100: m.setdefault(k, []); m[k] += [[a, p + 1]] if not any(x[0] == a for x in m[k]) else []
            L.append((sorted(m.items(), key=lambda x: (h not in NN[x[0]], rank[at[x[0]]])), pl))
        moons = sorted({k for m, _ in L for k, _ in m}); around = sorted({int(v) for k in moons for v in NN[k] if not ban[v]} - set(moons) - {h}); r = np.random.default_rng(7); rest = [int(k) for k in r.choice(W, 900, replace=False) if k not in moons and k not in around and k != h][:260]
        ws = [int(h)] + moons + around + rest; pos = {k: q for q, k in enumerate(ws)}; pairs = [(pos[k], pos[int(v)]) for k in moons for v in NN[k] if int(v) in pos]; X = layout(np.array(ws), pairs, [int(rank[at[k]]) for k in ws]); X = X - X[0]; X /= np.percentile(np.linalg.norm(X, axis=1), 97)
        ok = [len(set(np.argsort(np.linalg.norm(X - X[pos[k]], axis=1))[1:16]) & {pos[int(v)] for v in NN[k] if int(v) in pos}) / max(1, sum(int(v) in pos for v in NN[k])) for k in moons]
        P.append(dict(name=nm, hidden=f["intermediates"][0], answer=f["target"], prompt=f["prompt"][6:].strip(), tokens=[tk.decode([int(q)]) for q in ids], cue=f["cue_tokens"], words=[forms[k] for k in ws], n_moon=len(moons), n_around=len(around), xyz=np.round(X, 3).tolist(), near={str(pos[k]): [pos[int(v)] for v in NN[k] if int(v) in pos] for k in moons}, cos={str(pos[k]): round(float(c[at[k]]), 2) for k in moons},
                      place={str(pos[k]): int(rank[at[k]]) for k in moons}, layers=[dict(moons=[[pos[k], t_] for k, t_ in m], planet=pl) for m, pl in L], keep=round(100 * float(np.mean(ok)))))
        first = lambda q: next((l for l in range(16) if q(l)), None); print(f"{f['intermediates'][0]:10s} {len(moons)} moons, {len(around)} words around; around a moon from layer {first(lambda l: any(h in NN[k] for k, _ in L[l][0]))}, planet itself from layer {first(lambda l: L[l][1])}; in 3D {P[-1]['keep']}% of a moon's 10 nearest words stay among its 15 nearest")
    json.dump(P, open(os.path.join(CACHE, "page.json"), "w"), ensure_ascii=False, separators=(",", ":")); print("written", round(os.path.getsize(os.path.join(CACHE, "page.json")) / 1e3), "kB")


if sys.argv[1] == "page": page(sys.argv[3:]); sys.exit()
J = np.flatnonzero(right); out = []
for j in J:
    h = at[H[j]]; c = U @ U[h]; near = np.argsort(-c, kind="stable")[1:101]; rel = np.zeros(len(forms), bool); rel[W[near]] = True; T, ban, no = S[(j, 0)]; L = []
    for l in range(16):
        x = [(int(a), int(p) + 1, int(T[a, l, p])) for a in range(T.shape[0]) for p in range(10) if T[a, l, p] >= 0]; m = {w for a, p, w in x if rel[w] and not no[w]}; L.append(dict(moons=m, planet=any(w == H[j] for _, _, w in x), region=any(H[j] in NN[w] for w in m), around=set(int(v) for w in m for v in NN[w])))
    al = set().union(*[q["moons"] for q in L]); ar = set().union(*[q["around"] for q in L])
    out.append(dict(name=F[j]["name"], hidden=F[j]["intermediates"][0], topic=str(fam[j]), layers_moon=sum(bool(q["moons"]) for q in L), layers_moon_0_10=sum(bool(q["moons"]) for q in L[:11]), first_moon=next((l for l, q in enumerate(L) if q["moons"]), 99), first_region=next((l for l, q in enumerate(L) if q["region"]), 99), first_planet=next((l for l, q in enumerate(L) if q["planet"]), 99),
                    layers_region=sum(q["region"] for q in L), layers_planet=sum(q["planet"] for q in L), moons=len(al), around=len(ar), prompt=F[j]["prompt"][6:].strip(), words=[forms[w] for w in al][:14]))
json.dump(out, open(os.path.join(CACHE, "rank.json"), "w"), ensure_ascii=False)
for key, lab in ((lambda d: (-d["layers_moon_0_10"], -d["moons"]), "most layers 0-10 with a moon"), (lambda d: (-d["moons"], -d["layers_moon"]), "most different moons"), (lambda d: (d["first_region"] >= d["first_planet"], -d["layers_region"], -d["moons"]), "the planet is found around a moon BEFORE it is shown itself, in many layers")):
    print("\n##", lab)
    for d in sorted(out, key=key)[:11]: print(f"{d['name'][:26]:26s} {d['hidden']:12s} moons {d['moons']:2d} in {d['layers_moon']:2d} layers ({d['layers_moon_0_10']} of 0-10) | words around {d['around']:3d} | first moon {d['first_moon']}, first region {d['first_region']}, planet itself {d['first_planet']} | {d['prompt'][:88]} | {', '.join(d['words'][:9])}")

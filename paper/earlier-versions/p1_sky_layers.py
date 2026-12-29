"""
Paper 1: the page "The sky of one prompt" (the author's ideas, 26 Dec 2026).
  Sun      the hidden word of the prompt
  planet   a shown word that has the Sun among its 10 nearest words
  moon     a shown word that has a planet among its 10 nearest words
  shown    in the J-lens top 10 of this layer at some token of the prompt; words of the prompt, pieces of them ("snow" in "snowmen") and other forms of the Sun are left out
  map      every layer has its own: each word's J-lens arrow in this layer (output vector with the final gain, middle taken out, times the average Jacobian), length 1; closeness = cosine
Every planet has its own graph in every layer: with its own three directions (mixtures of all 4,096 numbers), or with three single numbers that the reader chooses.
  1  <python> -I scripts/p1_sky_layers.py maps "<cache>" name1 name2 ...          about 6 s per layer; run ONE process at a time (8 GB of memory). Needs <cache>/own*.json from p1_own_maps.py
  2  <python> -I scripts/p1_sky_layers.py layout "<cache>" name1                  small; one process per prompt
  3  <python> -I scripts/p1_sky_layers.py page "<cache>" "<out.html>" name1 name2 ...
"""
import base64, gzip, itertools, json, os, sys, time
from collections import Counter
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment"); MODE, CACHE = sys.argv[1], sys.argv[2]; NL, CARDS, STARS, STEP = 16, 6, 24, 1 / 512
path = lambda *a: os.path.join(CACHE, *a)
load = lambda f: json.load(open(path(f), encoding="utf8"))


def maps(names):
    src = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}
    a, b = src.index("U = np.zeros((len(W)"), src.index("def banned(f, k):"); exec(compile(src[:a] + src[b:src.index("used = np.unique(np.concatenate")], "early", "exec"), g)       # everything but the final word map
    F, S, W, at, forms, H, vec, mid, sps, lut, stem, num, z, off, row, tk = (g[k] for k in ("F", "S", "W", "at", "forms", "H", "vec", "mid", "sps", "lut", "stem", "num", "z", "off", "row", "tk")); LENS = np.load(os.path.join(E, "results", "run 5.8", "lens", "exp5-lens-average-f16.npy"), mmap_mode="r")
    stars = [int(k) for k in np.random.default_rng(7).choice(W, 400, replace=False)][:170]; M = load("own-meta-0.json"); own = [load(f"own{l}.json") for l in range(NL)]; top, piece = {}, {}
    for nm in names:
        j = next(i for i, f in enumerate(F) if f["name"] == nm); i = row[(nm, 0)]; q = {tk.decode([int(t)]).strip().lower() for t in z["token_ids"][off[i]:off[i + 1]]}; piece[nm] = np.isin(stem, [stem[num[w]] for w in q if w.isalpha() and w in num]); piece[nm][H[j]] = False
    for nm in names:                                                                                    # the planets that get their own graph: shown in the most layers, then the earliest
        i = M["names"].index(nm); c = Counter(w for l in range(NL) for w in set(own[l][i]) if not piece[nm][num[w]]); first = {w: next(l for l in range(NL) if w in own[l][i]) for w in c}; top[nm] = [int(num[w]) for w in sorted(c, key=lambda w: (-c[w], first[w]))[:CARDS]]
    for l in range(NL):
        t0 = time.time(); Jl = np.asarray(LENS[l], np.float32); U = np.zeros((len(W), 4096), np.float32)
        for a in range(0, len(sps), 8192):
            v = (vec(sps[a:a + 8192]) - mid) @ Jl; v /= np.linalg.norm(v, axis=1, keepdims=True); np.add.at(U, at[lut[sps[a:a + 8192]]], v)
        U /= np.linalg.norm(U, axis=1, keepdims=True)

        def nearest(ws):
            out = {}
            for a in range(0, len(ws), 700):
                q = at[np.array(ws[a:a + 700])]; C = U[q] @ U.T; C[np.arange(len(q)), q] = -9; p = np.argpartition(-C, 10, 1)[:, :10]
                for w_, r_, c_ in zip(ws[a:a + 700], p, C): out[int(w_)] = [int(W[k]) for k in r_[np.argsort(-c_[r_])]]
            return out
        D, lit = {}, {}
        for nm in names:
            j = next(i for i, f in enumerate(F) if f["name"] == nm); T, ban, no = S[(j, 0)]; no = no | piece[nm]; m = {}
            for a in range(T.shape[0]):
                for p in range(10):
                    k = int(T[a, l, p])
                    if k >= 0 and at[k] >= 0 and not no[k]: m.setdefault(k, []).append([a, p + 1])
            lit[nm] = (j, m, [[a, p + 1] for a in range(T.shape[0]) for p in range(10) if T[a, l, p] == H[j]], ban)
        N1 = nearest(sorted({k for _, m, _, _ in lit.values() for k in m} | {k for t in top.values() for k in t})); cand = {nm: [int(W[k]) for k in np.argsort(-(U @ U[at[H[v[0]]]]))[1:251]] for nm, v in lit.items()}
        N2 = nearest(sorted(({v for r in N1.values() for v in r} | {k for c in cand.values() for k in c}) - set(N1))); N = {**N2, **N1}; keep = set(stars)
        for nm, (j, m, sun, ban) in lit.items():
            h = int(H[j]); c = lambda x, y: float(U[at[x]] @ U[at[y]]); one = lambda t_: [list(x) for x in {a: (a, p) for a, p in sorted(t_, key=lambda x: -x[1])}.values()]; planets = [k for k in m if h in N[k]]; moons, cards = {}, []
            for k in m:
                if k not in planets:
                    via = [p for p in N[k] if p != h and stem[p] != stem[h] and h in N.get(p, []) and not ban[p]]
                    if via: moons[k] = max(via, key=lambda p: c(k, p) + c(p, h))
            allp = [k for k in cand[nm] if h in N[k] and stem[k] != stem[h] and not ban[k]][:16]
            for p in top[nm]:
                s = U @ U[at[p]]; mo = sorted((k for k in m if k != p and k not in planets and p in N[k]), key=lambda k: -c(k, p)); cards.append(dict(w=p, at=one(m.get(p, [])), c=round(c(p, h), 3), place=int((s > s[at[h]]).sum()), near=N[p], moons=[[k, one(m[k]), round(c(k, p), 3)] for k in mo[:8]])); keep |= {p, *N[p], *mo[:8]}
            D[nm] = dict(sun=one(sun), planets=[[k, one(m[k]), round(c(k, h), 3), N[k]] for k in sorted(planets, key=lambda k: -c(k, h))], moons=[[k, one(m[k]), moons[k], round(c(k, moons[k]), 3), N[k]] for k in sorted(moons, key=lambda k: -c(k, moons[k]))], all_planets=[[k, round(c(k, h), 3)] for k in allp], shown=len(m),
                         around=len({v for k in list(planets) + list(moons) for v in N[k] if not ban[v]}), cards=cards)
            keep |= {h, *planets, *moons, *moons.values(), *allp, *[v for k in planets for v in N[k]]}
        ks = sorted(keep); np.savez_compressed(path(f"layer{l}.npz"), ks=np.array(ks), U=U[at[np.array(ks)]].astype(np.float16)); json.dump(D, open(path(f"layer{l}.json"), "w"))
        print(f"layer {l}: {time.time() - t0:.0f} s |", "; ".join(f"{nm.split('-')[1]}: {'Sun, ' if d['sun'] else ''}{len(d['planets'])} planets, {len(d['moons'])} moons" for nm, d in D.items()), flush=True)
    json.dump(dict(forms=forms, stars=stars), open(path("words.json"), "w"))


def place3d(ks, V, D, prev, seed=1, steps=420):
    """the whole sky of one layer: neighbors on the map of this layer stay neighbors in the picture; the Sun is the middle. Starts from the picture of the layer before."""
    pos = {k: i for i, k in enumerate(ks)}; n = len(ks); C = V @ V.T; T = np.full((n, n), .62); w = np.full((n, n), .5); pull = np.zeros((n, n), bool); pl = {k: c for k, c in D["all_planets"]}; pl.update({p[0]: p[2] for p in D["planets"]}); cs = np.array(list(pl.values()) or [0]); lo, hi = cs.min(), max(cs.max(), cs.min() + 1e-6)

    def tie(a, b, d, s): T[a, b] = T[b, a] = d; w[a, b] = w[b, a] = s; pull[a, b] = pull[b, a] = True
    for k, _, _, nb in D["planets"]:
        for v in nb:
            if v in pos and v not in pl and pos[v] != 0: tie(pos[k], pos[v], float(np.clip(.36 - .3 * C[pos[k], pos[v]], .12, .3)), 14)
    for k, _, via, c, _ in D["moons"]:
        if k in pos: tie(pos[k], pos[via], float(np.clip(.34 - .3 * c, .12, .26)), 26)
    for k, c in pl.items(): tie(0, pos[k], .3 + .5 * (1 - (c - lo) / (hi - lo)), 40)
    T[0, ~pull[0]] = T[~pull[0], 0] = .95; np.fill_diagonal(w, 0); r = np.random.default_rng(seed); near = {}
    for k, _, _, nb in D["planets"]:
        for v in nb: near.setdefault(v, k)
    for k, _, via, _, _ in D["moons"]: near[k] = via
    X = np.array([prev[k] if k in prev else (np.array(prev[near[k]]) + r.normal(0, .12, 3) if near.get(k) in prev else r.normal(0, .55, 3)) for k in ks]); X[0] = 0; m, v = np.zeros((n, 3)), np.zeros((n, 3)); st = steps if prev else 3 * steps
    for t in range(1, st + 1):
        d = X[:, None] - X[None]; q = np.sqrt((d ** 2).sum(-1) + 1e-6); f = w * (q - T) / q; f[~pull & (q > T)] = 0; G = (f[..., None] * d).sum(1) / 20 + .012 * X; m = .9 * m + .1 * G; v = .99 * v + .01 * G ** 2; X = X - .025 * (1 - .9 * t / st) * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .99 ** t)) + 1e-6); X = X - X[0]
    sh = [i for i, k in enumerate(ks) if k in prev and i]
    if len(sh) > 5: A, B = X[sh], np.array([prev[ks[i]] for i in sh]); u, _, vt = np.linalg.svd(A.T @ B); X = X @ (u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt)
    return X


def family(V, nf, keys, prev, seed=1, steps=260):
    """own three directions of one planet: row 0 the planet (the middle), row 1 the Sun (on the left), then its moons and nearest words; from row nf on random words.
    Distance = 1 - closeness. For every named word the distance to the planet and to the Sun is kept; only the angle around the line planet-Sun is free, and it is chosen so that the other distances fit as well as possible.
    Random words keep their distance to the planet; every one has its own fixed direction, away from the Sun. With fewer words than 4,096 every such picture is an exact mixture of the 4,096 numbers (checked below)."""
    T = 1 - V[:nf] @ V[:nf].T; d = T[0, 1]; r = T[0]; ax = np.clip((r ** 2 + d ** 2 - T[1] ** 2) / (2 * d), -r, r); rho = np.sqrt(np.maximum(r ** 2 - ax ** 2, 0)); rng = np.random.default_rng(seed); best = None; w = 1 / np.maximum(T, .3) ** 2; np.fill_diagonal(w, 0); at = lambda ph: np.stack([-ax, rho * np.cos(ph), rho * np.sin(ph)], 1)
    for s in range(1 if prev else 6):
        ph = np.array([prev.get(k, rng.uniform(0, 2 * np.pi)) if s == 0 and prev else rng.uniform(0, 2 * np.pi) for k in keys[:nf]]); m, v = np.zeros(nf), np.zeros(nf)
        for t in range(1, steps + 1):
            Y = at(ph); dY = np.stack([0 * ax, -rho * np.sin(ph), rho * np.cos(ph)], 1); df = Y[:, None] - Y[None]; q = np.sqrt((df ** 2).sum(-1) + 1e-9); gr = (((w * (q - T) / q)[..., None] * df).sum(1) * dY).sum(1); gr[:2] = 0
            m = .9 * m + .1 * gr; v = .99 * v + .01 * gr ** 2; ph = ph - .09 * (1 - .9 * t / steps) * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .99 ** t)) + 1e-9)
        Y = at(ph); q = np.linalg.norm(Y[:, None] - Y[None], axis=-1); st = float((w * (q - T) ** 2).sum())
        if best is None or st < best[0]: best = (st, Y, ph, q)
    _, Y, ph, q = best; Z = []
    for i, k in enumerate(keys[nf:]):
        u = np.random.default_rng(int(k)).normal(size=3); u /= np.linalg.norm(u); u[0] = abs(u[0]) if u[0] < -.35 else u[0]; Z.append(u * float(1 - V[0] @ V[nf + i]))
    X = np.vstack([Y, np.array(Z).reshape(-1, 3)]); M = np.linalg.lstsq(V.astype(np.float64), X, rcond=None)[0]; return X, dict(zip(keys[:nf], ph)), float((np.abs(q[:2, 1:] - T[:2, 1:]) < .02).mean()), float(np.abs(V @ M - X).max())


def scaled(V, dims=None):
    """the picture with single numbers: the planet is the middle; every axis is divided by the value that 90% of the words stay under"""
    d = V - V[0] if dims is None else V[:, dims] - V[0, dims]; a = np.sort(np.abs(d[1:]), axis=0)[int(.9 * (len(V) - 2))]; return d / np.maximum(a, 1e-6)


def kept(Z2, near):
    """how many of the planet's 10 nearest words are among the 10 nearest in the picture. Z2: squared distances to the planet, words x pictures (without the planet); near: the rows of its 10 nearest words"""
    return (Z2[near] <= np.partition(Z2, 9, axis=0)[9]).sum(0)


def best3(V, near):
    Z2 = scaled(V)[1:] ** 2; rest = np.setdiff1d(np.arange(len(Z2)), near); pool = np.argsort(-(np.minimum(Z2[rest], 4).mean(0) - 1.5 * np.minimum(Z2[near], 4).mean(0)))[:40]; tr = np.array(list(itertools.combinations(pool, 3))); D2 = Z2[:, tr[:, 0]] + Z2[:, tr[:, 1]] + Z2[:, tr[:, 2]]; k = kept(D2, near); gap = np.sqrt(D2[rest]).mean(0) - np.sqrt(D2[near]).mean(0); i = np.lexsort((-gap, -k))[0]
    rt = np.random.default_rng(3).integers(0, 4096, (400, 3)); return [int(x) for x in tr[i]], int(k[i]), float(kept(Z2[:, rt[:, 0]] + Z2[:, rt[:, 1]] + Z2[:, rt[:, 2]], near).mean())


def layout(nm):
    J = load("words.json"); forms, stars = J["forms"], J["stars"]; F = json.load(open(os.path.join(E, "data", "exp5-run59-facts.json")))["items"]; from tokenizers import Tokenizer; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); num = {f: i for i, f in enumerate(forms)}
    f = next(x for x in F if x["name"] == nm); h = num[f["intermediates"][0].lower()]; prev, words, wi, layers, blob, turn = {}, [], {}, [], [], {}; Q = {"exact": [], "best": [], "random": [], "sky": [], "mix": [], "fake": [], "mixture_error": []}

    def w(k):
        if k not in wi: wi[k] = len(words); words.append(forms[k])
        return wi[k]
    w(h)
    for l in range(NL):
        z = np.load(path(f"layer{l}.npz")); D = load(f"layer{l}.json")[nm]; at = {int(k): i for i, k in enumerate(z["ks"])}; Uk = z["U"].astype(np.float32); Uk /= np.linalg.norm(Uk, axis=1, keepdims=True); D["moons"] = D["moons"][:26]
        ks = [h] + [k for k in dict.fromkeys([p[0] for p in D["planets"]] + [k for k, _ in D["all_planets"]] + [m[2] for m in D["moons"]] + [m[0] for m in D["moons"]] + [v for p in D["planets"] for v in p[3]] + stars) if k != h and k in at]; V = Uk[[at[k] for k in ks]]; pos = {k: i for i, k in enumerate(ks)}
        have = {k for k, _ in D["all_planets"]} | {p[0] for p in D["planets"]}; D["all_planets"] += [[m[2], round(float(V[pos[m[2]]] @ V[0]), 3)] for m in D["moons"] if m[2] not in have and not have.add(m[2])]
        X = place3d(ks, V, D, prev); prev = {k: X[i].tolist() for i, k in enumerate(ks)}
        for k, _, _, nb in D["planets"]:
            s = {pos[v] for v in nb if v in pos}; Q["sky"].append(len(s & set(np.argsort(np.linalg.norm(X - X[pos[k]], axis=1))[1:16].tolist())) / max(1, len(s)))
        pl = {k for k, _ in D["all_planets"]} | {p[0] for p in D["planets"]}; mo = {m[0] for m in D["moons"]}; around = {v for p in D["planets"] for v in p[3]}; cs = dict(D["all_planets"]); cs.update({p[0]: p[2] for p in D["planets"]}); kind = lambda k: 0 if k == h else 1 if k in pl else 2 if k in mo else 3 if k in around else 4
        cw = list(dict.fromkeys([h] + [c["w"] for c in D["cards"]] + [m[0] for c in D["cards"] for m in c["moons"]] + [v for c in D["cards"] for v in c["near"]])); ci = {k: i for i, k in enumerate(cw)}; few = [s for s in stars[:STARS]]; cards = []; blob.append(np.clip(np.round(Uk[[at[k] for k in cw]] / STEP), -127, 127).astype(np.int8))
        for i, c in enumerate(D["cards"]):
            fam = list(dict.fromkeys([c["w"], h] + [m[0] for m in c["moons"]] + c["near"])); st = [s for s in few if s not in fam]; keys = fam + st; Vf = Uk[[at[k] for k in keys]]; Y, turn[i], ex, er = family(Vf, len(fam), keys, turn.get(i), seed=i + 1); nr = np.array([keys.index(v) - 1 for v in c["near"]]); b, kb, kr = best3(Vf, nr)
            Q["exact"].append(ex); Q["mixture_error"].append(er); Q["fake"].append(best3(Vf, np.random.default_rng(l * 10 + i).choice(np.arange(len(fam) - 1, len(keys) - 1), 10, replace=False))[1]); Q["best"].append(kb); Q["random"].append(kr); Q["mix"].append(int(kept((Y[1:] ** 2).sum(1)[:, None], nr)[0])); cards.append(dict(c=c["c"], r=c["place"], at=c["at"], f=[ci[k] for k in fam], s=[few.index(k) for k in st], m=[[ci[m[0]], m[1], m[2]] for m in c["moons"]], nb=[ci[v] for v in c["near"]], y=[[round(float(q), 3) for q in p] for p in Y], b=b, bk=kb))
        layers.append(dict(n=[[w(k), *[round(float(c), 3) for c in X[i]], kind(k)] for i, k in enumerate(ks)], sun=D["sun"], p=[[w(p[0]), p[1], p[2], [w(v) for v in p[3] if v in pos]] for p in D["planets"]], m=[[w(m[0]), m[1], w(m[2]), m[3]] for m in D["moons"]], c={w(k): c for k, c in cs.items()}, shown=D["shown"], near=D["around"], w=[w(k) for k in cw], cards=cards))
    ids = tk.encode(f["prompt"].rstrip(" "), add_special_tokens=False).ids; Vb = np.concatenate(blob); np.save(path(f"blob-{nm}.npy"), Vb); O = dict(name=nm, hidden=f["intermediates"][0], answer=f["target"], cue=f["cue"], tokens=[tk.decode([q]) for q in ids], cueTokens=f["cue_tokens"], words=words, planets=[w(c["w"]) for c in D["cards"]], layers=layers); json.dump(dict(prompt=O, q=Q), open(path(f"prompt-{nm}.json"), "w"), ensure_ascii=False)
    print(f"{O['hidden']:10s} graphs: {', '.join(words[i] for i in O['planets'])} | {len(Vb)} word arrows | distances to planet and Sun kept {100 * np.mean(Q['exact']):.0f}% | near words kept: own directions {np.mean(Q['mix']):.1f} of 10, best three single numbers {np.mean(Q['best']):.1f}, any three {np.mean(Q['random']):.1f} | best three for ten random words {np.mean(Q['fake']):.1f} | largest error of the mixture {max(Q['mixture_error']):.1e}")


def page(out, names):
    R = [load(f"prompt-{nm}.json") for nm in names]; J = load("words.json"); st = []; places = json.load(open(os.path.join(P1, "figures", "p1-sun-places.json")))                  # best place of the hidden word itself in every layer: [token, place]
    for r, nm in zip(R, names):
        for l, x in enumerate(r["prompt"]["layers"]): x["sp"] = places[nm][l]
    for l in range(NL): z = np.load(path(f"layer{l}.npz")); at = {int(k): i for i, k in enumerate(z["ks"])}; V = z["U"][[at[s] for s in J["stars"][:STARS]]].astype(np.float32); V /= np.linalg.norm(V, axis=1, keepdims=True); st.append(np.clip(np.round(V / STEP), -127, 127).astype(np.int8))
    pack = lambda a: base64.b64encode(gzip.compress(a.tobytes(), 9, mtime=0)).decode(); B = {"stars": pack(np.concatenate(st)), **{str(i): pack(np.load(path(f"blob-{nm}.npy"))) for i, nm in enumerate(names)}}; m = {k: round(float(np.mean([x for r in R for x in r["q"][k]])), 3) for k in R[0]["q"]}
    js = lambda o: json.dumps(o, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"); t = open(os.path.join(P1, "scripts", "p1_sky_page.html"), encoding="utf8").read(); assert t.count("/*DATA*/") == 1 and t.count("<!--BLOBS-->") == 1
    t = t.replace("/*DATA*/", js(dict(prompts=[r["prompt"] for r in R], stars=[J["forms"][s] for s in J["stars"][:STARS]], q=m))).replace("<!--BLOBS-->", "".join(f'<script type="text/plain" id="v-{k}">{v}</script>\n' for k, v in B.items())); open(out, "w", encoding="utf8").write(t); print(out.split("/")[-1], round(len(t.encode()) / 1e6, 1), "MB |", m)


if MODE == "maps": maps(sys.argv[3:])
elif MODE == "layout": layout(sys.argv[3])
elif MODE == "page": page(sys.argv[3], sys.argv[4:])

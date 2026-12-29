"""
Paper 1 (28 Dec 2026): the page "The sky of one prompt - all layers" (idea of the author). The older page "The sky of one prompt - layers 0 to 15" stays as it is; it has an own word map for every layer.
  map      ONE word map for all layers, the map of the paper: output vectors with the final gain, middle taken out, length 1; nearest words = near20 of run 5.10
  planet   a shown word that has the Sun among its 10 nearest words            moon   a shown word that has a planet among its 10 nearest words
  shown    J-lens top 10 of this layer at some token; words and pieces of the prompt and words with the same first four letters as the Sun are left out (rules of p1_three_rings.py)
The places of the words in the pictures are the same in all layers; only the light changes.
  1  <python> -I scripts/p1_sky_one_map.py words "<cache>"                 finds all words, checks the map with near20, saves their vectors (one process, about 1.5 GB of memory)
  2  <python> -I scripts/p1_sky_one_map.py layout "<cache>" <name>         one process per prompt
  3  <python> -I scripts/p1_sky_one_map.py page "<cache>" "<out.html>" "7B=<cache>" "13B=<cache of the 13B>"
For the 13B model: P1_MODEL=13B before steps 1 and 2, with an own cache folder. Its output vectors were never saved on the Mac; step 1 reads "lm_head.weight" (1.03 GB) and "model.norm.weight" of allenai/OLMo-2-1124-13B-Instruct (model-00006-of-00006.safetensors, Hugging Face) into memory and keeps only the vectors of the words that are needed. The vectors of the 7B model had been saved from Colab after run 5.8.
"""
import base64, gzip, json, os, re, sys, types
from collections import Counter
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); MODE, CACHE = sys.argv[1], sys.argv[2]; ARG = sys.argv[3:]; os.makedirs(CACHE, exist_ok=True); path = lambda *a: os.path.join(CACHE, *a)
MODEL = os.environ.get("P1_MODEL", "7B"); NAMES = json.load(open(os.environ["P1_SKY_NAMES"], encoding="utf8")) if "P1_SKY_NAMES" in os.environ else ["twostep4-athens", "twostep4-winter", "twostep4-tiger", "twostep4-istanbul", "twostep4-utah", "twostep4-portugal"]; CARDS, STEP = 6, 1 / 512
old = types.ModuleType("old"); f = os.path.join(P1, "scripts", "p1_sky_layers.py"); old.__file__ = f; sys.argv = [f, "none", CACHE]; exec(compile(open(f, encoding="utf8").read(), f, "exec"), old.__dict__); STARS = old.STARS          # place3d, family, best3, kept: the drawing programs of the older page
def data():
    an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
    z = np.load(os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz") if MODEL == "7B" else os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz")); return an, {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}, {k: z[k] for k in ("ok", "name", "cond", "offsets", "top", "place", "token_ids", "forms", "near20")}, Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
def find(nm, an, items, z, tk):
    """planets and moons in every layer, with the rules of the paper"""
    forms = [str(w) for w in z["forms"]]; num = {w: i for i, w in enumerate(forms)}; stem = np.array([w[:4] for w in forms]); N = z["near20"][:, :10]; on = N[:, 0] >= 0; x = items[nm]; i = next(i for i in range(len(z["name"])) if str(z["name"][i]) == nm and z["cond"][i] == 0); a, b = int(z["offsets"][i]), int(z["offsets"][i + 1]); h = num[an.plain(x["hidden"])]; ban = np.zeros(len(forms), bool)
    for u in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()):
        for v in (u, u + "s", u.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [u[:4] for u in pc if u.isalpha() and u in num]); ban[h] = False; form = stem == stem[h]; isp = (N == h).any(1) & on & ~ban & ~form; L = []
    for l in range(z["top"].shape[1]):
        m, sun = {}, []
        for t in range(b - a):
            for p in range(10):
                k = int(z["top"][a + t, l, p])
                if k == h: sun.append([t, p + 1])
                elif k >= 0 and on[k] and not ban[k] and not form[k]: m.setdefault(k, []).append([t, p + 1])
        one = lambda q: sorted(([t, p] for t, p in {t: p for t, p in sorted(q, key=lambda v: -v[1])}.items()), key=lambda v: v[1]); pl = [k for k in m if isp[k]]; mo = {k: [int(p) for p in N[k] if isp[p]] for k in m if not isp[k]}; mo = {k: v for k, v in mo.items() if v}; pm = z["place"][a:b, l]; t = int(np.argmin(pm)); L.append(dict(sun=one(sun), planets={k: one(m[k]) for k in pl}, moons={k: (one(m[k]), v) for k, v in mo.items()}, shown=len(m), sp=[t, int(pm[t])]))
    return dict(ok=bool(z["ok"][i] == 1), h=h, ban=ban, isp=isp, layers=L, ids=[int(t) for t in z["token_ids"][a:b]], x=x)

def part(first, last):
    """bytes first ... last of the model file, into memory (nothing is written to the disk)"""
    import subprocess
    b = subprocess.run(["curl", "-s", "-L", "--fail", "--retry", "3", "-r", f"{first}-{last}", "https://huggingface.co/allenai/OLMo-2-1124-13B-Instruct/resolve/main/model-00006-of-00006.safetensors"], capture_output=True, check=True).stdout; assert len(b) == last - first + 1, (len(b), last - first + 1); return np.frombuffer(b, np.uint16)
def map13(z, tk):
    """the same formulas as in p1_early_layers.py, with the vectors of the 13B model"""
    lut = np.load(os.path.join(os.path.dirname(P1), "first-experiment", "data", "exp5-run59-words.npz"))["lut"]; real32 = lambda q: (q.astype(np.uint32) << 16).view(np.float32); gain = real32(part(2721160504, 2721170743)); wu = part(3384, 1027607863).reshape(100352, 5120); print("read:", wu.shape, "gain", gain.shape, "mean gain", round(float(gain.mean()), 3), flush=True); vec = lambda q: real32(wu[q]) * gain; real = np.flatnonzero(lut >= 0)
    mid = (sum(vec(real[a:a + 4096]).sum(0, dtype=np.float64) for a in range(0, len(real), 4096)) / len(real)).astype(np.float32); sps = np.array([q for q in real if tk.decode([int(q)])[:1] == " "]); W = np.unique(lut[sps]); at = np.full(len(z["forms"]) + 1, -1); at[W] = np.arange(len(W)); U = np.zeros((len(W), 5120), np.float32)
    for a in range(0, len(sps), 4096): v = vec(sps[a:a + 4096]) - mid; np.add.at(U, at[lut[sps[a:a + 4096]]], v / np.linalg.norm(v, axis=1, keepdims=True))
    U /= np.linalg.norm(U, axis=1, keepdims=True); return U, at, W

if MODE == "words":
    an, items, z, tk = data(); N = z["near20"][:, :10]
    if MODEL == "13B": U, at, W = map13(z, tk)
    else: src = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}; exec(compile(src[:src.index("def banned(f, k):")], "early", "exec"), g); U, at, W = g["U"], g["at"], g["W"]; assert [str(w) for w in z["forms"]] == g["forms"]
    stars = [int(k) for k in np.random.default_rng(7).choice(W, 400, replace=False)][:170]; keep = set(stars); R = {}
    for nm in NAMES:
        r = find(nm, an, items, z, tk); near16 = [int(k) for k in W[np.argsort(-(U @ U[at[r["h"]]]))] if r["isp"][k]][:16]; P = {k for l in r["layers"] for k in l["planets"]}; M = {k for l in r["layers"] for k in l["moons"]}; via = {p for l in r["layers"] for _, v in l["moons"].values() for p in v}; R[nm] = dict(near16=near16); keep |= {r["h"], *near16, *P, *M, *via, *(int(v) for k in P | set(near16) | via for v in N[k])}; print(f"{nm}: {len(P)} planets shown, {len(M)} moons shown; all planets on the map: {int(r['isp'].sum())}")
    ks = np.array(sorted(keep)); bad = 0
    for a in range(0, len(ks), 400):
        q = at[ks[a:a + 400]]; C = U[q] @ U.T; C[np.arange(len(q)), q] = -9; top = np.argpartition(-C, 10, 1)[:, :10]; bad += sum(len(set(W[t].tolist()) ^ set(N[k].tolist())) for k, t in zip(ks[a:a + 400], top))
    print("words kept:", len(ks), "| differences to the nearest words of the paper:", bad // 2, "of", 10 * len(ks)); np.savez_compressed(path("words.npz"), ks=ks, U=U[at[ks]].astype(np.float32)); json.dump(dict(stars=stars, near16={n: r["near16"] for n, r in R.items()}, forms={str(int(k)): str(z["forms"][k]) for k in ks}), open(path("words.json"), "w"))

if MODE == "layout":
    nm = ARG[0]; an, items, z, tk = data(); N = z["near20"][:, :10]; forms = [str(w) for w in z["forms"]]; stem = np.array([w[:4] for w in forms]); r = find(nm, an, items, z, tk); h, LS = r["h"], r["layers"]; J = json.load(open(path("words.json"))); stars = J["stars"]; f = np.load(path("words.npz")); pos = {int(k): i for i, k in enumerate(f["ks"])}; U = f["U"]; V = lambda q: U[[pos[int(k)] for k in q]]; c = lambda a, b: float(U[pos[a]] @ U[pos[b]]); words, wi = [], {}
    def w(k):
        k = int(k)
        if k not in wi: wi[k] = len(words); words.append(forms[k])
        return wi[k]
    w(h); count = Counter(k for l in LS for k in l["planets"]); first = {k: next(i for i, l in enumerate(LS) if k in l["planets"]) for k in count}; PL = sorted(count, key=lambda k: (-count[k], first[k])); MO = {}
    for l in LS:
        for k, (_, v) in l["moons"].items(): MO[k] = v
    best = {k: max(v, key=lambda p: c(k, p) + c(p, h)) for k, v in MO.items()}; allp = list(dict.fromkeys(PL + J["near16"][nm] + list(best.values())))
    # the whole sky: one place for every word, the same in all layers
    D = dict(planets=[[k, None, c(k, h), [int(v) for v in N[k]]] for k in PL], moons=[[k, None, best[k], c(k, best[k]), None] for k in MO], all_planets=[[k, c(k, h)] for k in allp]); ks = [h] + [k for k in dict.fromkeys(allp + list(MO) + [int(v) for k in PL for v in N[k]] + stars) if k != h]; X = old.place3d(ks, V(ks), D, {}); kind = {k: 4 for k in ks}; kind.update({int(v): 3 for k in PL for v in N[k] if int(v) in kind}); kind.update({k: 2 for k in MO}); kind.update({k: 1 for k in allp}); kind[h] = 0
    # one graph per planet, the same in all layers
    few = stars[:STARS]; geo, Q = [], dict(mix=[], best=[], random=[], fake=[], exact=[], mixture_error=[])
    for i, p in enumerate(PL):
        near = [int(v) for v in N[p]]; mo = [k for k, v in MO.items() if p in v]; fam = list(dict.fromkeys([p, h] + mo + near)); st = [s for s in few if s not in fam]; keys = fam + st; Y, _, ex, er = old.family(V(keys), len(fam), keys, {}, seed=i + 1); base = list(dict.fromkeys([p, h] + near)) + st; nr = np.array([base.index(v) - 1 for v in near]); b, kb, kr = old.best3(V(base), nr); yb = np.array([Y[keys.index(k)] for k in base]); Q["mix"].append(int(old.kept((yb[1:] ** 2).sum(1)[:, None], nr)[0])); Q["best"].append(kb); Q["random"].append(kr); Q["exact"].append(ex); Q["mixture_error"].append(er)
        Q["fake"].append(old.best3(V(base), np.random.default_rng(i).choice(np.arange(len(base) - len(st) - 1, len(base) - 1), 10, replace=False))[1]); geo.append(dict(c=round(c(p, h), 3), r=near.index(h) + 1, f=[w(k) for k in fam], s=[few.index(k) for k in st], nb=[w(k) for k in near], y=[[round(float(q), 3) for q in v] for v in Y], b=b, bk=kb))
    cards = [k for k, _ in sorted(wi.items(), key=lambda q: q[1])]; np.save(path(f"blob-{nm}.npy"), np.clip(np.round(V(cards) / STEP), -127, 127).astype(np.int8)); nw = len(cards); layers = []
    for l in LS:
        moc = [[[w(k), l["moons"][k][0], round(c(k, p), 3)] for k in l["moons"] if p in l["moons"][k][1]] for p in PL]; around = {int(v) for k in list(l["planets"]) + list(l["moons"]) for v in N[k] if not r["ban"][v]}
        layers.append(dict(sun=l["sun"], sp=l["sp"], shown=l["shown"], near=len(around), p=[[w(k), a, round(c(k, h), 3), [w(v) for v in N[k]]] for k, a in sorted(l["planets"].items(), key=lambda q: -c(q[0], h))], m=[[w(k), a, w(best[k]), round(c(k, best[k]), 3)] for k, (a, _) in sorted(l["moons"].items(), key=lambda q: -c(q[0], best[q[0]]))], k=[[l["planets"].get(p, []), m_] for p, m_ in zip(PL, moc)]))
    x = r["x"]; O = dict(name=nm, ok=r["ok"], hidden=x["hidden"].strip(), cue=x["cue"].strip(), tokens=[tk.decode([t]) for t in r["ids"]], cueTokens=[int(t) for t in x["cue_tokens"][0]], words=None, w=nw, planets=[w(p) for p in PL], n=[[w(k), *[round(float(q), 3) for q in X[i]], kind[k]] for i, k in enumerate(ks)], c={w(k): round(c(k, h), 3) for k in allp}, geo=geo, layers=layers); O["words"] = words; assert [wi[k] for k in cards] == list(range(nw)); json.dump(dict(prompt=O, q=Q), open(path(f"prompt-{nm}.json"), "w"), ensure_ascii=False)
    print(f"{O['cue']} > {O['hidden']}: {len(PL)} graphs ({', '.join(forms[p] for p in PL)}), {len(MO)} moons, {len(ks)} words in the sky | near words kept: own mix {np.mean(Q['mix']):.1f}, best three {np.mean(Q['best']):.1f}, any three {np.mean(Q['random']):.1f}, ten random words {np.mean(Q['fake']):.1f} | distances kept {100 * np.mean(Q['exact']):.0f}%, error of the mixture {max(Q['mixture_error'], default=0):.0e}")

if MODE == "page":                                                         # ARG: output file, then for every model "7B=<cache>" or "13B=<cache>"
    out, B, DM = ARG[0], {}, {}; G = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); pack = lambda a: base64.b64encode(gzip.compress(a.tobytes(), 9, mtime=0)).decode(); ORDER = ["twostep4-portugal"] + [n for n in NAMES if n != "twostep4-portugal"]
    for q in ARG[1:]:
        m, d = q.split("=", 1); g = lambda n: os.path.join(d, n); R = [json.load(open(g(f"prompt-{nm}.json"), encoding="utf8")) for nm in ORDER]; J = json.load(open(g("words.json"))); f = np.load(g("words.npz")); pos = {int(k): i for i, k in enumerate(f["ks"])}; st = np.clip(np.round(f["U"][[pos[s] for s in J["stars"][:STARS]]] / STEP), -127, 127).astype(np.int8); B[f"{m}-stars"] = pack(st); forms = J["forms"]
        for i, nm in enumerate(ORDER): B[f"{m}-{i}"] = pack(np.load(g(f"blob-{nm}.npy")))
        DM[m] = dict(prompts=[r["prompt"] for r in R], stars=[forms[str(s)] for s in J["stars"][:STARS]], L=len(R[0]["prompt"]["layers"]), d=int(st.shape[1]), g=G[m]["workspace"], q={k: round(float(np.mean([x for r in R for x in r["q"][k]])), 3) for k in R[0]["q"]})
    js = json.dumps(dict(m=DM), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"); t = open(os.path.join(P1, "scripts", "p1_sky_page_one_map.html"), encoding="utf8").read(); assert t.count("/*DATA*/") == 1 and t.count("<!--BLOBS-->") == 1; t = t.replace("/*DATA*/", js).replace("<!--BLOBS-->", "".join(f'<script type="text/plain" id="v-{k}">{v}</script>\n' for k, v in B.items())); open(out, "w", encoding="utf8").write(t); print(os.path.basename(out), f"{len(t.encode()) / 1e6:.1f} MB |", {m: (len(d["prompts"]), d["L"], d["g"], d["q"]) for m, d in DM.items()})

"""
Paper 1, check (26 Dec 2026, question of the author: does the word map change from layer to layer?). The main numbers use ONE word map for all layers (the final one).
Here every layer has its OWN map: every word's J-lens arrow in this layer. How often is the hidden word shown itself, or found among the 10 nearest words of a shown word? The same for control words. Exploratory.
  <python> -I scripts/p1_own_maps.py run "<cache>" 0-5      layers in parts, so that the parts can run at the same time
  <python> -I scripts/p1_own_maps.py join "<cache>"         writes figures/p1-own-maps.json and <cache>/own-rank.json
"""
import json, os, sys, time
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment"); MODE, CACHE = sys.argv[1], sys.argv[2]


def run(layers):
    src = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}
    a, b = src.index("U = np.zeros((len(W)"), src.index("def banned(f, k):"); exec(compile(src[:a] + src[b:src.index("used = np.unique(np.concatenate")], "early", "exec"), g)
    F, S, W, at, forms, H, vec, mid, sps, lut, fam, right = (g[k] for k in ("F", "S", "W", "at", "forms", "H", "vec", "mid", "sps", "lut", "fam", "right")); LENS = np.load(os.path.join(E, "results", "run 5.8", "lens", "exp5-lens-average-f16.npy"), mmap_mode="r"); J = np.flatnonzero(right)
    json.dump(dict(names=[F[j]["name"] for j in J], hidden=[F[j]["intermediates"][0] for j in J], prompts=[F[j]["prompt"][6:].strip() for j in J], fam=[str(fam[j]) for j in J], H=[int(H[j]) for j in J]), open(os.path.join(CACHE, f"own-meta-{layers[0]}.json"), "w"), ensure_ascii=False)
    for l in layers:
        try: json.load(open(os.path.join(CACHE, f"own{l}.json"))); np.load(os.path.join(CACHE, f"own{l}.npz"))["M1"]; continue                 # this layer is finished already
        except (OSError, ValueError, KeyError): pass
        t0 = time.time(); Jl = np.asarray(LENS[l], np.float32); U = np.zeros((len(W), 4096), np.float32)
        for a in range(0, len(sps), 8192):
            v = (vec(sps[a:a + 8192]) - mid) @ Jl; v /= np.linalg.norm(v, axis=1, keepdims=True); np.add.at(U, at[lut[sps[a:a + 8192]]], v)
        U /= np.linalg.norm(U, axis=1, keepdims=True); sh = {}
        for j in J: x = np.unique(S[(j, 0)][0][:, l]); sh[j] = x[x >= 0]
        ws = np.unique(np.concatenate([x[~S[(j, 0)][2][x]] for j, x in sh.items()])); ws = ws[at[ws] >= 0]; NN = np.full((len(forms), 10), -1, np.int32)
        for a in range(0, len(ws), 700):                                                       # small parts: this Mac has 8 GB of memory, so run ONE process at a time
            q = at[ws[a:a + 700]]; C = U[q] @ U.T; C[np.arange(len(q)), q] = -9; NN[ws[a:a + 700]] = W[np.argpartition(-C, 10, 1)[:, :10]]
        M0, M1 = np.zeros((len(J), len(J)), bool), np.zeros((len(J), len(J)), bool); P = []
        for n, j in enumerate(J):
            _, ban, no = S[(j, 0)]; x = sh[j]; s = np.zeros(len(forms), bool); s[x] = True; s[ban] = False; M0[n] = s[H[J]]; m = x[~no[x]]; m = m[at[m] >= 0]; y = np.unique(NN[m]); y = y[y >= 0]; s[y[~ban[y]]] = True; M1[n] = s[H[J]]; P.append([forms[k] for k in m if H[j] in NN[k]])
        np.savez_compressed(os.path.join(CACHE, f"own{l}.npz"), M0=M0, M1=M1); json.dump(P, open(os.path.join(CACHE, f"own{l}.json"), "w"), ensure_ascii=False); print(f"layer {l}: {len(ws)} shown words, {time.time() - t0:.0f} s", flush=True)


def join():
    M = json.load(open(os.path.join(CACHE, "own-meta-0.json"))); H, fam = np.array(M["H"]), np.array(M["fam"]); n = len(H); Z = [np.load(os.path.join(CACHE, f"own{l}.npz")) for l in range(16)]; Z = [{k: z[k] for k in ("M0", "M1")} for z in Z]; P = [json.load(open(os.path.join(CACHE, f"own{l}.json"))) for l in range(16)]
    same = (fam[:, None] == fam[None]) & (H[:, None] != H[None]); other = fam[:, None] != fam[None]; O = {"prompts": n}
    for L in (6, 10, 15):
        for k, lab in (("M0", "the hidden word itself"), ("M1", "itself, or among the 10 nearest words of a shown word")):
            A = np.any([Z[l][k] for l in range(L + 1)], 0); h = A.diagonal(); s = [A[i, same[i]].mean() for i in range(n) if same[i].any()]; o = [A[i, other[i]].mean() for i in range(n)]
            O[f"layers 0-{L}, {lab}"] = dict(prompts=int(h.sum()), percent=round(100 * float(h.mean()), 1), same_topic=round(100 * float(np.mean(s)), 1), other_topics=round(100 * float(np.mean(o)), 1))
    json.dump(O, open(os.path.join(P1, "figures", "p1-own-maps.json"), "w"), indent=1)
    for k, v in O.items(): print(f"{k:72s}", v)
    R = []
    for i in range(n):
        q = [P[l][i] for l in range(16)]; R.append(dict(name=M["names"][i], hidden=M["hidden"][i], prompt=M["prompts"][i], early=sum(bool(x) for x in q[:11]), layers=sum(bool(x) for x in q), planets=sorted(set().union(*map(set, q))), first=next((l for l, x in enumerate(q) if x), 99), itself=next((l for l in range(16) if Z[l]["M0"][i, i]), 99), per=[len(x) for x in q]))
    json.dump(R, open(os.path.join(CACHE, "own-rank.json"), "w"), ensure_ascii=False); print("\nrichest prompts with the own maps (planets = shown words with the hidden word among their 10 nearest):")
    for r in sorted(R, key=lambda r: (-r["early"], -len(r["planets"])))[:22]: print(f"{r['name'][9:22]:13s} {r['hidden']:11s} layers with a planet: {r['early']:2d} of 0-10, {r['layers']:2d} of 0-15 | {len(r['planets']):2d} different | first {r['first']}, itself {r['itself']} | {r['prompt'][:70]} | {', '.join(r['planets'][:8])}")


if MODE == "run": a, b = map(int, sys.argv[3].split("-")); run(range(a, b + 1))
else: join()

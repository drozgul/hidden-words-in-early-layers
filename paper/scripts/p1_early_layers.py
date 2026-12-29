"""
Paper 1, the author's main question: can hidden words be identified in the early layers, when every token is read, and with the moons? New code (26 Dec 2026), raw reading of run 5.9, 214 facts answered right.
  itself   the hidden word is in the J-lens top 10 at some token of the sentence, layers 0 to l
  region   the hidden word is one of the 10 nearest words (word map) of a word that is shown there (a moon). Moons are no words of the sentence and no forms of the hidden word.
  either   at least one of the two
Control words: the hidden words of the other facts of the same topic / of the other topics, looked for in the same sentence and in the same way.
Everything was counted after the run (exploratory). Expected from exp5_itself_or_moon.py for layers 0-15: 173, 163 and 191 of 214.
Run it with:  <python> -I scripts/p1_early_layers.py        Writes: figures/p1-early-layers.json
"""
import json, os, re
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment")
z = np.load(os.path.join(E, "results", "run 5.9", "exp5-run5.9-reading.npz")); w = np.load(os.path.join(E, "data", "exp5-run59-words.npz")); F = json.load(open(os.path.join(E, "data", "exp5-run59-facts.json")))["items"]
forms = [str(f) for f in w["forms"]]; num = {f: i for i, f in enumerate(forms)}; stem = np.array([f[:4] for f in forms]); lut = w["lut"]; TOP = lut[z["top_lens"][:, :, :10]]; row = {(str(n), int(k)): i for i, (n, k) in enumerate(zip(z["name"], z["kind"]))}; off = z["offsets"]
H = np.array([num[f["intermediates"][0].lower()] for f in F]); fam = np.array([f["family"] for f in F]); right = np.array([z["answer_ok"][row[(f["name"], 0)]] == 1 for f in F]); NL = TOP.shape[1]
from tokenizers import Tokenizer
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
# the word map: every word that begins with a space, output vectors with the final gain, the middle of all words taken out, length 1
t = np.load(os.path.join(E, "results", "run 5.8", "lens", "exp5-word-table-bf16.npz")); wu, gain = t["wu"], t["gain"].astype(np.float32); vec = lambda q: (wu[q].astype(np.uint32) << 16).view(np.float32) * gain; real = np.flatnonzero(lut >= 0)
mid = (sum(vec(real[a:a + 8192]).sum(0, dtype=np.float64) for a in range(0, len(real), 8192)) / len(real)).astype(np.float32); sps = np.array([q for q in real if tk.decode([int(q)])[:1] == " "]); W = np.unique(lut[sps]); at = np.full(len(forms) + 1, -1); at[W] = np.arange(len(W))
U = np.zeros((len(W), wu.shape[1]), np.float32)
for a in range(0, len(sps), 8192): v = vec(sps[a:a + 8192]) - mid; np.add.at(U, at[lut[sps[a:a + 8192]]], v / np.linalg.norm(v, axis=1, keepdims=True))
U /= np.linalg.norm(U, axis=1, keepdims=True); del wu, t


def banned(f, k):
    out = set()
    for q in re.findall(r"[A-Za-z]+", f["prompt" if k == 0 else "twin"]):
        for v in (q.lower(), q.lower() + "s", q.lower().rstrip("s")):
            if v in num: out.add(num[v])
    return out


S = {}
for j in np.flatnonzero(right):
    for k in (0, 1):
        i = row[(F[j]["name"], k)]; ban = np.zeros(len(forms), bool); ban[list(banned(F[j], k))] = True; no = ban | (stem == stem[H[j]]); S[(j, k)] = (TOP[off[i]:off[i + 1]], ban, no)
used = np.unique(np.concatenate([np.unique(x[0]) for x in S.values()])); used = used[used >= 0]; used = used[at[used] >= 0]; NN = np.full((len(forms), 10), -1, np.int32)
for a in range(0, len(used), 1500):
    q = used[a:a + 1500]; C = U[at[q]] @ U.T; C[np.arange(len(q)), at[q]] = -9; p = np.argpartition(-C, 10, 1)[:, :10]; NN[q] = W[p]
print(len(used), "different shown words; their 10 nearest of", len(W), "words are known")
J = np.flatnonzero(right); R = np.zeros((len(J), 2, NL, 4, 3))                                       # facts x (needed, not needed) x layers so far x (itself, region, either, itself at the last token) x (hidden word, same topic, other topics)
for n, j in enumerate(J):
    same, other = J[(fam[J] == fam[j]) & (H[J] != H[j])], J[fam[J] != fam[j]]
    for k in (0, 1):
        T, ban, no = S[(j, k)]; shown, area, last = (np.zeros(len(forms), bool) for _ in range(3))
        for l in range(NL):
            x = np.unique(T[:, l]); x = x[x >= 0]; shown[x] = True; shown[ban] = False; m = x[~no[x]]; m = m[at[m] >= 0]; area[NN[m].ravel()] = True; area[ban] = False; y = T[-1, l]; last[y[y >= 0]] = True
            for c, g in enumerate((shown, area, shown | area, last)): R[n, k, l, c] = [g[H[j]], g[H[same]].mean() if len(same) else np.nan, g[H[other]].mean()]
topic = fam[J]; rng = np.random.default_rng(5)


def ci(v):
    ok = ~np.isnan(v); v, tp = v[ok], topic[ok]; q = np.unique(tp); s = np.array([[v[tp == u].sum(), (tp == u).sum()] for u in q], float); b = s[rng.integers(0, len(q), (10000, len(q)))]; b = b[:, :, 0].sum(1) / b[:, :, 1].sum(1); return [round(100 * float(a), 1) for a in (v.mean(), *np.percentile(b, [2.5, 97.5]))]


lab = ("itself", "region", "either", "itself at the last token"); O = {"n": len(J), "words on the map": len(W)}
for l in (6, 10, 15, 20, 30):
    for c, nm in enumerate(lab):
        r = R[:, 0, l, c]; O[f"layers 0-{l}, {nm}"] = dict(count=int(r[:, 0].sum()), hidden=ci(r[:, 0]), same_topic=ci(r[:, 1]), other_topics=ci(r[:, 2]), minus_same_topic=ci(r[:, 0] - r[:, 1]), not_needed=ci(R[:, 1, l, c, 0]))
O["by layer"] = {f"{nm}, {who}": [round(100 * float(np.nanmean(R[:, 0, l, c, q])), 1) for l in range(NL)] for c, nm in enumerate(lab) for q, who in enumerate(("hidden", "same topic", "other topics"))}
only = [int(((R[:, 0, 15, 0, 0] > 0) & (R[:, 0, 15, 1, 0] == 0)).sum()), int(((R[:, 0, 15, 0, 0] == 0) & (R[:, 0, 15, 1, 0] > 0)).sum()), int(((R[:, 0, 15, 0, 0] > 0) & (R[:, 0, 15, 1, 0] > 0)).sum())]; O["layers 0-15: only itself, only region, both"] = only
# the example: Vasco da Gama
f = next(x for x in F if x["name"] == "twostep4-portugal"); j = F.index(f); T, ban, no = S[(j, 0)]; i = row[(f["name"], 0)]; ids = z["token_ids"][off[i]:off[i + 1]]; L = num["lisbon"]; EX = {"tokens": [tk.decode([int(q)]) for q in ids], "hidden": [], "answer": [], "moon": []}
for a in range(T.shape[0]):
    for l in range(NL):
        s = T[a, l]
        if H[j] in s: EX["hidden"].append([a, l, int(np.flatnonzero(s == H[j])[0]) + 1])
        if L in s: EX["answer"].append([a, l, int(np.flatnonzero(s == L)[0]) + 1])
        for q, v in enumerate(s):
            if v >= 0 and not no[v] and v != L and at[v] >= 0 and H[j] in NN[v]: EX["moon"].append([a, l, q + 1, forms[v]])
O["example"] = EX; json.dump(O, open(os.path.join(P1, "figures", "p1-early-layers.json"), "w"), indent=1, ensure_ascii=False)
for k, v in O.items():
    if k not in ("by layer", "example"): print(f"{k:42s}", v if not isinstance(v, dict) else f"{v['count']:3d} = {v['hidden']} | same topic {v['same_topic'][0]} other {v['other_topics'][0]} | minus same topic {v['minus_same_topic']} | not needed {v['not_needed'][0]}")
print("example tokens:", EX["tokens"]); print("Portugal shown:", EX["hidden"]); print("Lisbon shown:", EX["answer"][:12]); print("moons with Portugal among their 10 nearest:", EX["moon"][:24])

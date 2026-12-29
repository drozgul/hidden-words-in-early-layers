"""
Exp #5, pilot for run 5.9 (22 Dec 2026), saved data only: can the hidden word be found by layer 15 without knowing it, all words of the vocabulary competing? Finder: every token that the
average J-lens shows in its top 40 at some word of the prompt in layers 0-15; weight = sum of 1/place over (word of the prompt, layer); times how rare the token is in the other sentences
(log of all sentences / sentences that show it). Forms with the same letters (capital, space) are one word; words of the prompt and tokens with fewer than 3 letters are left out.
Run it with:   <python> -I scripts/exp5_run59_pilot.py
"""
import json
import os
import re

import numpy as np
from tokenizers import Tokenizer

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = Tokenizer.from_file(os.path.join(os.path.dirname(E), "OLMo-2-7B tokenizer", "tokenizer.json"))
plain = lambda s: re.sub(r"[^a-z]", "", s.lower())
S, ids = [], set()
for run, f, sn in (("5.7", "exp5-run57-twostep-new2.json", "twostep-new2"), ("5.8", "exp5-run58-twostep-new3.json", "twostep-new3")):
    e = np.load(os.path.join(E, "results", f"run {run}", f"exp5-run{run}-everyword.npz"))
    d = np.load(os.path.join(E, "results", f"run {run}", f"exp5-run{run}-ranks.npz"))
    ok = {str(a): int(b) for a, b in zip(d["item_name"], d["item_answer_ok"])}
    I = {x["name"]: x for x in json.load(open(os.path.join(E, "data", f)))["items"]}
    top, off, npr = e["top_tokens"], e["offsets"], e["n_prompt"]
    for i, n in enumerate(str(x) for x in e["item_name"]):
        if n in I and ok.get(n) == 1:
            m = top[off[i]:off[i] + npr[i]]
            ids.update(np.unique(m[:, :, :]).tolist())
            S.append(dict(n=n, fam=I[n]["family"], prompt=I[n]["prompt"], h=I[n]["intermediates"][0], a=I[n]["target"], m=m))
form = {t: plain(T.decode([t])) if re.fullmatch(r"\s?[A-Za-z]+", T.decode([t])) else "" for t in ids}
forms = sorted({v for v in form.values() if len(v) >= 3})
at = {w: k for k, w in enumerate(forms)}
lut = np.full(max(ids) + 1, -1)
for t, v in form.items():
    lut[t] = at.get(v, -1)
print(f"{len(S)} sentences, {len(forms):,} different words shown somewhere")


def finder(L0, L1, which):
    """weights: sentences x words, from layers L0..L1; which: 'all' words of the prompt, 'before' the last word, or only the 'last' word"""
    W = np.zeros((len(S), len(forms)), np.float32)
    p = 1 / np.arange(1, 41, dtype=np.float32)
    for i, s in enumerate(S):
        m = s["m"][:, L0:L1 + 1]
        m = m if which == "all" else m[:-1] if which == "before" else m[-1:]
        k = lut[m]
        w = np.broadcast_to(p, k.shape)
        np.add.at(W[i], k[k >= 0], w[k >= 0])
        for q in re.findall(r"[A-Za-z]+", s["prompt"]):                  # words of the prompt and longer or shorter forms of them
            q = q.lower()
            for v in (q, q + "s", q.rstrip("s")):
                if v in at:
                    W[i, at[v]] = 0
    return W


def places(W, target):
    df = (W > 0).sum(0)
    X = W * np.log(len(S) / np.maximum(df, 1))
    out = []
    for i, s in enumerate(S):
        t = at.get(plain(s[target]))
        v = X[i, t] if t is not None else 0
        out.append(int((X[i] > v).sum()) + 1 if v > 0 else 10 ** 6)
    return np.array(out), X


f = lambda r: f"first {100 * np.mean(r == 1):4.0f}% | first 10 {100 * np.mean(r <= 10):4.0f}% | first 50 {100 * np.mean(r <= 50):4.0f}% | first 100 {100 * np.mean(r <= 100):4.0f}% | median {np.median(r):,.0f}"
for name, a in (("all words of the prompt, layers 0-15", (0, 15, "all")), ("words before the last one, layers 0-15", (0, 15, "before")), ("only the last word, layers 0-15", (0, 15, "last")), ("all words, layers 0-10", (0, 10, "all")), ("all words, layers 6-15", (6, 15, "all")),
                ("for comparison: all words, layers 0-30", (0, 30, "all")), ("for comparison: only the last word, layers 16-30", (16, 30, "last"))):
    W = finder(*a)
    r, X = places(W, "h")
    print(f"   {name:50s}: hidden word {f(r)}   (list length, median {np.median((X > 0).sum(1)):.0f})")
    if name.startswith("all words of the prompt"):
        R, X0 = r, X
        ra, _ = places(W, "a")
        print(f"   {'the answer in the same list':50s}: {f(ra)}")
for n in ("twostep2-hurricane", "twostep2-turkey"):
    i = [s["n"] for s in S].index(n)
    print("  ", S[i]["prompt"][:95], "| hidden:", S[i]["h"], "place", R[i], "| list:", ", ".join(forms[k] for k in np.argsort(-X0[i])[:12]))
rng = np.random.default_rng(1)
for i in rng.choice(len(S), 8, replace=False):
    print("  ", S[i]["prompt"][:95], "| hidden:", S[i]["h"], "place", R[i], "| list:", ", ".join(forms[k] for k in np.argsort(-X0[i])[:8]))

# ---- two checks: hidden words of other sentences in this list; and a "thesaurus": the 40 nearest words of every word of the prompt in the model's plain word table (no context, no layers)
def other(X):
    F = [at.get(plain(s["h"])) for s in S]
    r = np.random.default_rng(5)
    v = []
    for i, s in enumerate(S):
        js = [j for j in r.choice(len(S), 60, replace=False) if S[j]["fam"] != s["fam"] and F[j] is not None and F[j] != F[i]]
        v += [int((X[i] > X[i, F[j]]).sum()) + 1 if X[i, F[j]] > 0 else 10 ** 6 for j in js]
    return np.array(v)


print(f"   {'control: hidden words of other sentences, layers 0-15':50s}: {f(other(X0))}")
import importlib.util
import sys
sys.argv = ["x", "run5.7"]
spec = importlib.util.spec_from_file_location("allw", os.path.join(E, "scripts", "exp5_moons_all_words.py"))
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)
tok = [[t for t in T.encode(s["prompt"].rstrip(), add_special_tokens=False).ids] for s in S]
u = np.unique(np.concatenate(tok))
n = A.WU.shape[0]
unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
Q = unit(A.rows(u))
C = np.concatenate([unit(A.rows(np.arange(a, min(a + 8192, n)))) @ Q.T for a in range(0, n, 8192)]).T
near = np.argpartition(-C, 40, axis=1)[:, :60]
near = np.take_along_axis(near, np.argsort(-np.take_along_axis(C, near, 1), 1), 1)
allform = {}
def word(t):
    if t not in allform:
        x = T.decode([int(t)]); allform[t] = plain(x) if re.fullmatch(r"\s?[A-Za-z]+", x) else ""
    return allform[t]
names, W = {}, []
for i, s in enumerate(S):
    ban = {v for q in re.findall(r"[A-Za-z]+", s["prompt"]) for v in (q.lower(), q.lower() + "s", q.lower().rstrip("s"))}
    d_ = {}
    for t in tok[i]:
        for k, b in enumerate(near[np.searchsorted(u, t)][1:41]):
            w = word(b)
            if len(w) >= 3 and w not in ban:
                d_[w] = d_.get(w, 0) + 1 / (k + 1)
    W.append(d_)
df = {}
for d_ in W:
    for w in d_:
        df[w] = df.get(w, 0) + 1
r = []
for i, s in enumerate(S):
    v = {w: x * np.log(len(S) / df[w]) for w, x in W[i].items()}
    h = plain(s["h"])
    r.append(sum(x > v[h] for x in v.values()) + 1 if h in v else 10 ** 6)
r = np.array(r)
print(f"   {'control: thesaurus of the words of the prompt':50s}: hidden word {f(r)}")
print(f"   hidden words that the thesaurus does not have in its first 100: {np.sum(r > 100)} of {len(r)}; of these the lens finds up to layer 15 in the first 10: {100 * np.mean(R[r > 100] <= 10):.0f}%")
for L in (2, 5, 8, 12):
    W2 = finder(0, L, "all"); r2, _ = places(W2, "h"); print(f"   lens, all words of the prompt, layers 0-{L:<2d}               : hidden word {f(r2)}")

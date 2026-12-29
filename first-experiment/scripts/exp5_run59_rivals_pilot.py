"""
Exp #5, pilot for test 3 of run 5.9 (22 Dec 2026; the author): of the first 10 words that the finder calls up by layer 15, does mostly the hidden word arrive at
the last word (top 10 in some layer 16-30)? Recalculation of the CV chat's exp5_run59_broadcast_pilot.py with own code. Saved data, older facts.
Rivals = the other words among the first 10, without: the answer, pieces of words (no token of the vocabulary with these letters begins with a space), words with the same first 4 letters as
the hidden word, the answer or a word of the prompt.      Run it with:   <python> -I scripts/exp5_run59_rivals_pilot.py
"""
import contextlib
import io
import os
import re

import numpy as np

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(E, "scripts", "exp5_run59_pilot.py")).read().split("# ---- two checks")[0]
g = {"__file__": os.path.join(E, "scripts", "exp5_run59_pilot.py"), "__name__": "pilot"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "pilot", "exec"), g)
S, at, plain, finder, forms, lut, T = (g[k] for k in ("S", "at", "plain", "finder", "forms", "lut", "T"))
W = finder(0, 15, "all")
X = W * np.log(len(S) / np.maximum((W > 0).sum(0), 1))
whole = {plain(T.decode([t])) for t in range(T.get_vocab_size()) if re.fullmatch(r" [A-Za-z]+", T.decode([t]))}
fam = np.unique([s["fam"] for s in S], return_inverse=True)[1]
rows, near, ahead, lit = [], [], [], []
for i, s in enumerate(S):
    h, a = at.get(plain(s["h"])), plain(s["a"].split()[0])
    order = np.argsort(-X[i], kind="stable")[:10]
    order = order[X[i, order] > 0]
    if h is None or h not in order:
        continue
    ban = {plain(q)[:4] for q in re.findall(r"[A-Za-z]+", s["prompt"])} | {plain(s["h"])[:4], a[:4]} | {plain(q)[:4] for q in s["a"].split()}
    rv = [w for w in order if w != h and forms[w] in whole and forms[w][:4] not in ban]
    if not rv:
        continue
    m = lut[s["m"][:, :, :10]]                                         # words of the prompt x layers x first 10
    arr = lambda w: bool((m[-1, 16:31] == w).any())
    tok = lambda w: (m[:, 20:27] == w).any(2).sum(0).mean()
    H, A = arr(h), [arr(w) for w in rv]
    rows.append((H, np.mean(A), len(rv), 2 if s["n"].startswith("twostep3") else 1, fam[i]))
    j = int(np.argmin([abs(X[i, w] - X[i, h]) for w in rv])); near.append(A[j])
    up = [k for k, w in enumerate(rv) if X[i, w] > X[i, h]]
    if up:
        ahead.append((H, np.mean([A[k] for k in up]), fam[i]))
    lit.append((tok(h), np.mean([tok(w) for w in rv])))
R, U = np.array(rows, float), np.array(ahead, float)
rng = np.random.default_rng(2)


def ci(d, f):
    n = int(fam.max()) + 1
    B = rng.multinomial(n, np.ones(n) / n, 8000)[:, f.astype(int)].astype(float)
    b = (B * d).sum(1) / np.maximum(B.sum(1), 1)
    return "{:+.1f} (98.75% {:+.1f} to {:+.1f})".format(100 * d.mean(), *(100 * np.percentile(b, [.625, 99.375])))


print(f"{len(R)} sentences, {R[:, 2].mean():.1f} rivals each: hidden word arrives {100 * R[:, 0].mean():.1f}%, rivals {100 * R[:, 1].mean():.1f}%, difference {ci(R[:, 0] - R[:, 1], R[:, 4])}; run 5.7 {100 * (R[:, 0] - R[:, 1])[R[:, 3] == 1].mean():+.1f}, run 5.8 {100 * (R[:, 0] - R[:, 1])[R[:, 3] == 2].mean():+.1f}")
print(f"the rival with the closest score: {100 * np.mean(near):.1f}%")
print(f"only rivals ahead of the hidden word: {len(U)} sentences, hidden {100 * U[:, 0].mean():.1f}%, rivals {100 * U[:, 1].mean():.1f}%, difference {ci(U[:, 0] - U[:, 1], U[:, 2])}")
L = np.array(lit); print(f"tokens of the prompt at which a word is in the top 10, mean of layers 20-26: hidden {L[:, 0].mean():.1f}, rivals {L[:, 1].mean():.1f}")

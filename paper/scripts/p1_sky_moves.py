"""Paper 1: the moving words of the page "The sky of one prompt" (29 December 2026, idea of the author).

In every layer, the J-lens looks for a word with another list of numbers (x0 to x4095 in the 7B model): the output vector of the
word (final gain, middle taken out) times the average Jacobian of the layer, length 1. A word has therefore another place in every
layer. Planets and moons are still defined by ONE word map, the map of the paper; this program changes only the places.

One graph per planet   the planet is the middle, the Sun is on the left. In every layer, the distances of all named words to the
                       planet and to the Sun are true (1 - closeness in this layer). Only the angle around the line planet-Sun is
                       free. It is chosen for all layers together: the other distances fit as well as possible, and a word
                       makes no unnecessary jumps. Checked for every graph: the same three mixes of the numbers give all places
                       in all layers. A word moves only because its numbers change.
Whole sky              the rules of place3d in p1_sky_layers.py, with the closeness of every layer, for all layers together. The
                       random words in the background do not move.

Run it with:  <python> -I scripts/p1_sky_moves.py 7B|13B "<cache of p1_sky_many.py>" "<J-lens .npy>"      (can be started again)
Writes        <cache>/moves-<prompt>.npz: A = whole numbers, layers x values, in the order of p1_sky_many_page.py; checks
              <cache>/dims-<example>.npy: x0 to x511 of every word in every layer, for the six examples
              <cache>/moves-numbers.json: how many numbers change their sign from one layer to the next
"""
import json
import os
import sys
import time

import numpy as np

MODEL, CACHE, LENS = sys.argv[1:4]
NAMES = sys.argv[4:]                                               # only these prompts, or "numbers" for the single numbers
STARS, BATCH, SMOOTH = 24, 16, 3.0
EXAMPLES = ["twostep4-" + n for n in ("portugal", "athens", "winter", "tiger", "istanbul", "utah")]          # with single numbers
STEP, FINE = 100, 400                                              # places: 1/100, values of single dimensions: 1/400
path = lambda *a: os.path.join(CACHE, *a)
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
WORDS = json.load(open(path("words.json"), encoding="utf8"))
with np.load(path("words.npz")) as z:
    KS, U = z["ks"], z["U"]
ROW = {WORDS["forms"][str(int(k))]: i for i, k in enumerate(KS)}
AT = {int(k): i for i, k in enumerate(KS)}
STAR = np.array([AT[s] for s in WORDS["stars"][:STARS]])
J = np.load(LENS, mmap_mode="r")
LAYERS = J.shape[0]


def adam(x, gradient, steps, rate):
    m, v = np.zeros_like(x), np.zeros_like(x)
    for t in range(1, steps + 1):
        g = gradient(x)
        m, v = .9 * m + .1 * g, .99 * v + .01 * g ** 2
        x = x - rate * (1 - .9 * t / steps) * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .99 ** t)) + 1e-8)
    return x


def smooth(X):
    """Pulls the places of neighboring layers together."""
    G = np.zeros_like(X)
    d = X[1:] - X[:-1]
    G[1:] += d
    G[:-1] -= d
    return G


def graph(V, fixed, nf):
    """V: layers x words x numbers (planet, Sun, moons and nearest words, then the random words); fixed: places on the map of the paper."""
    T = 1 - np.einsum("lid,ljd->lij", V[:, :nf], V[:, :nf])
    i = np.arange(nf)
    T[:, i, i] = 0
    d, r = T[:, 0, 1:2], T[:, 0]
    along = np.clip((r ** 2 + d ** 2 - T[:, 1] ** 2) / (2 * d), -r, r)
    out = np.sqrt(np.maximum(r ** 2 - along ** 2, 0))
    w = 1 / np.maximum(T, .3) ** 2
    w[:, i, i] = 0
    place = lambda a: np.stack([-along, out * np.cos(a), out * np.sin(a)], -1)

    def gradient(a):
        Y = place(a)
        D = Y[:, :, None] - Y[:, None]
        q = np.sqrt((D ** 2).sum(-1) + 1e-9)
        G = ((w * (q - T) / q)[..., None] * D).sum(2) + SMOOTH * smooth(Y)
        g = out * (G[..., 2] * np.cos(a) - G[..., 1] * np.sin(a))
        g[:, :2] = 0
        return g
    Y = place(adam(np.tile(np.arctan2(fixed[:nf, 2], fixed[:nf, 1]), (LAYERS, 1)), gradient, 350, .08))
    far = 1 - np.einsum("ld,lid->li", V[:, 0], V[:, nf:])          # random words: true distance to the planet, fixed direction
    X = np.concatenate([Y, far[..., None] * unit(fixed[nf:])[None]], 1)
    # the same three mixes for all layers? (V M = X; solved in the space of the words)
    A, b = V.reshape(-1, V.shape[-1]), X.reshape(-1, 3)
    K = (A @ A.T).astype(np.float64)
    a = np.linalg.solve(K + 1e-5 * np.eye(len(K)), b)
    way = np.linalg.norm(np.diff(Y, axis=0), axis=-1)[:, 1:]
    q = np.sqrt(((Y[:, :, None] - Y[:, None]) ** 2).sum(-1))
    return Y, far, (float(np.abs(K @ a - b).max()), float(np.sqrt(np.einsum("ij,ij->j", a, K @ a)).max()), float(way.mean()), float(way.max()),
                    float(np.abs(q - T)[:, 2:, 2:].mean()), float(np.linalg.norm(Y[-1] - Y[0], axis=-1)[1:].mean()))


def whole(q, C, X0):
    """All named words of the prompt; C: closeness, layers x words x words; X0: places on the map of the paper."""
    n = X0.shape[0]
    named = [x[0] for x in q["n"] if x[4] < 4]
    pos = {w: i for i, w in enumerate(named)}
    T, w, tied = np.full((LAYERS, n, n), .62, np.float32), np.full((n, n), .5, np.float32), np.zeros((n, n), bool)

    def tie(a, b, d, s):
        T[:, a, b] = T[:, b, a] = d
        w[a, b] = w[b, a] = s
        tied[a, b] = tied[b, a] = True
    planets = [int(k) for k in q["c"]]
    for p, g in zip(q["planets"], q["geo"]):
        for v in g["nb"]:
            if v in pos and v not in planets and v != 0:
                tie(pos[p], pos[v], np.clip(.36 - .3 * C[:, pos[p], pos[v]], .12, .3), 14)
    for k, via in {m[0]: m[2] for l in q["layers"] for m in l["m"]}.items():
        if k in pos:
            tie(pos[k], pos[via], np.clip(.34 - .3 * C[:, pos[k], pos[via]], .12, .26), 26)
    near = C[:, 0, [pos[k] for k in planets]]
    low, high = (near.min(), max(near.max(), near.min() + 1e-6)) if planets else (0, 1)
    for i, k in enumerate(planets):
        tie(0, pos[k], .3 + .5 * (1 - (near[:, i] - low) / (high - low)), 40)
    T[:, 0, ~tied[0]] = T[:, ~tied[0], 0] = .95
    np.fill_diagonal(w, 0)

    def gradient(X):
        D = X[:, :, None] - X[:, None]
        d = np.sqrt((D ** 2).sum(-1) + 1e-6)
        f = w * (d - T) / d
        f[:, ~tied] *= (d <= T)[:, ~tied]
        G = (f[..., None] * D).sum(2) / 20 + .012 * X + .15 * smooth(X)
        return G - G[:, :1]
    X = adam(np.tile(X0.astype(np.float32), (LAYERS, 1, 1)), gradient, 220, .02)
    return X - X[:, :1]


def numbers():
    """The single numbers of the words in every layer (six examples), and how much the numbers of all words change."""
    names, rows, out, before, flips = EXAMPLES, {}, {}, None, []
    for n in names:
        q = json.load(open(path(f"prompt-{n}.json"), encoding="utf8"))["prompt"]
        rows[n] = np.array([*(ROW[w] for w in q["words"][:q["w"]]), *STAR])
        out[n] = np.empty((LAYERS, len(rows[n]), 512), np.int8)
    for l in range(LAYERS):
        X = unit(U @ J[l].astype(np.float32))
        for n in names:
            out[n][l] = np.clip(np.round(FINE * X[rows[n]][:, :512]), -127, 127)
        if before is not None:
            flips.append(100 * float(np.mean((X > 0) != before)))
        before = X > 0
    for n in names:
        np.save(path(f"dims-{n}.npy"), out[n])
    json.dump(dict(sign=round(float(np.mean(flips)), 2), by_step=[round(f, 2) for f in flips], words=len(U)), open(path("moves-numbers.json"), "w"))
    print("numbers that change their sign from one layer to the next:", round(float(np.mean(flips)), 1), "% of", U.shape, "| at the limit:", [round(float(np.mean(np.abs(v) == 127)), 6) for v in out.values()], flush=True)


def main():
    names = NAMES or sorted(f[7:-5] for f in os.listdir(CACHE) if f.startswith("prompt-") and f.endswith(".json"))
    names = [n for n in names if not os.path.exists(path(f"moves-{n}.npz"))]
    print(MODEL, len(names), "prompts to do;", U.shape, J.shape, flush=True)
    t0 = time.time()
    for a in range(0, len(names), BATCH):
        Q = {n: json.load(open(path(f"prompt-{n}.json"), encoding="utf8"))["prompt"] for n in names[a:a + BATCH]}
        rows = {n: np.array([ROW[w] for w in q["words"]]) for n, q in Q.items()}
        all_named = {n: rows[n][[x[0] for x in q["n"] if x[4] < 4]] for n, q in Q.items()}
        need = np.unique(np.concatenate([STAR, *(rows[n][:q["w"]] for n, q in Q.items())]))
        every = np.unique(np.concatenate([need, *all_named.values()]))
        inside, position = {k: i for i, k in enumerate(need)}, {k: i for i, k in enumerate(every)}
        V = np.empty((LAYERS, len(need), U.shape[1]), np.float16)
        close = {n: np.empty((LAYERS, len(k), len(k)), np.float32) for n, k in all_named.items()}
        for l in range(LAYERS):
            X = unit(U[every] @ J[l].astype(np.float32))
            V[l] = X[[position[k] for k in need]]
            for n, k in all_named.items():
                x = X[[position[i] for i in k]]
                close[n][l] = x @ x.T
        for n, q in Q.items():
            parts, checks = [], []
            for g in q["geo"]:
                keys = [inside[k] for k in [*rows[n][g["f"]], *STAR[g["s"]]]]
                v = V[:, keys].astype(np.float32)
                Y, far, check = graph(v, np.array(g["y"]), len(g["f"]))
                checks.append(check)
                parts += [np.round(STEP * Y).reshape(LAYERS, -1), np.round(STEP * far), np.round(FINE * v[:, :, g["b"]]).reshape(LAYERS, -1)]
            X = whole(q, close[n], np.array([x[1:4] for x in q["n"] if x[4] < 4]))
            parts.append(np.round(STEP * X).reshape(LAYERS, -1))
            A = np.concatenate(parts, 1)
            cut = float(np.mean(np.abs(A) > 127))
            np.savez_compressed(path(f"moves-{n}.npz"), A=np.clip(A, -127, 127).astype(np.int8), checks=np.array(checks).reshape(-1, 6), cut=cut, far=float(np.abs(X).max()))
        print(f"{min(a + BATCH, len(names))} of {len(names)}, {time.time() - t0:.0f} s", flush=True)
    if not NAMES and not os.path.exists(path("moves-numbers.json")):
        numbers()
    print("ready", flush=True)


if __name__ == "__main__":
    numbers() if NAMES == ["numbers"] else main()

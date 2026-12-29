"""Part 3: borders of sensory / workspace / motor layers from the saved values of run 5.12."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
out = {}
for M in ("7B", "13B"):
    z = np.load(ROOT / f"results/run 5.12/p1-run512-{M}.npz")
    K = z["K"].astype(float); Kr = z["K_random"]
    P = z["A_adjacent"].astype(float) - z["A_shuffled"].astype(float)
    N = z["N1"].astype(float)
    n = K.shape[0]
    print(M, "layers", n, "NaN", np.isnan(K).sum(), "last layer K, P, N1:", K[-1].mean(), P[-1].mean(), N[-1].mean())
    def rule(k, p, nx, use):
        sh = k[:use] - Kr[:use]; pe = p[:use]; q = nx[:use]
        a = sh > sh.max() / 2; b = pe > pe.max() / 2; c = q < q.max() / 2
        m = a & b & c
        best = (0, None); i = 0
        while i < use:
            if m[i]:
                j = i
                while j + 1 < use and m[j + 1]: j += 1
                if j - i + 1 >= 3 and j - i + 1 > best[0]: best = (j - i + 1, (i, j))
                i = j + 1
            else: i += 1
        return best[1], a, b, c, sh, pe
    res = {}
    for label, use in (("without last layer", n - 1), ("with last layer", n)):
        w, a, b, c, sh, pe = rule(K.mean(1), P.mean(1), N.mean(1), use)
        lay = lambda m: np.flatnonzero(m).tolist()
        third = (n // 3 if M == "x" else {"7B": 10, "13B": 12}[M])
        r = {"workspace": w, "sharp>half": lay(a), "persist>half": lay(b), "next<half": lay(c),
             "max sharp first third %": 100 * sh[:third + 1].max() / sh.max(),
             "max persist first third %": 100 * pe[:third + 1].max() / pe.max()}
        rng = np.random.default_rng(1)
        firsts, lasts = [], []
        for _ in range(10000):
            s = rng.integers(0, K.shape[1], K.shape[1])
            ww = rule(K[:, s].mean(1), P[:, s].mean(1), N[:, s].mean(1), use)[0]
            if ww: firsts.append(ww[0]); lasts.append(ww[1])
        r["CI first"] = np.percentile(firsts, [2.5, 97.5]).tolist()
        r["CI last"] = np.percentile(lasts, [2.5, 97.5]).tolist()
        res[label] = r
        print(label, r)
    out[M] = res
(HERE / "part3.json").write_text(json.dumps(out, indent=1))

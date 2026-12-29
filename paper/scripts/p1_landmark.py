"""
Paper 1 (27 Dec 2026, description, after the run): does an early planet ANNOUNCE the hidden word? A landmark analysis, as in survival studies.
At the landmark layer m only the prompts count in which the hidden word itself has not been shown yet. Two groups: a planet has been shown by layer m, or not. Outcome: the hidden word is shown later (up to the end of the first half; and up to the last layer).
Intervals: bootstrap over topics, difference of the two groups. Rules (left-out words, planets) as in the frozen analysis, whose function gives the list of left-out words.
Run it with:  <python> -I scripts/p1_landmark.py "<run folder>" [label]      (P1_MODEL=13B for the 13B)      Writes figures/p1-landmark-<label>.json
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
MODEL = os.environ.get("P1_MODEL", "7B"); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"
an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; dec = lambda k: memo.setdefault(k, tk.decode([k]))
z = {k: v for k, v in np.load(os.path.join(run, f"p1-run510-{MODEL}.npz")).items()}; n = int(z["n_layers"]); half = n // 2; forms = [str(f) for f in z["forms"]]; num = {f: i for i, f in enumerate(forms)}; stem = np.array([f[:4] for f in forms]); NN = z["near20"][:, :10]; row = {(str(a), int(c)): i for i, (a, c) in enumerate(zip(z["name"], z["cond"]))}; F = []
for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")):
    i = row.get((x["name"], 0))
    if i is None or z["ok"][i] != 1: continue
    a, b = z["offsets"][i], z["offsets"][i + 1]; L = z["top"][a:b, :, :10]; h = num[an.plain(x["hidden"])]; ban = np.zeros(len(forms), bool); ban[[num[v] for q in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()) for v in (q, q + "s", q.rstrip("s")) if v in num]] = True; pc = {dec(int(t)).strip().lower() for t in z["token_ids"][a:b]}; no = ban | np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]) | (stem == stem[h]); is_planet = (NN == h).any(1) & ~no; sun = pl = 99
    for l in range(n - 1):
        w = np.unique(L[:, l]); w = w[w >= 0]
        if sun == 99 and h in w: sun = l
        if pl == 99 and is_planet[w].any(): pl = l
    F.append((x["family"], sun, pl))
T = np.array([f[0] for f in F]); S, P = np.array([f[1] for f in F]), np.array([f[2] for f in F]); topics = sorted(set(T)); O = {"n": len(F)}; rng = np.random.default_rng(510); idx = {t: np.flatnonzero(T == t) for t in topics}
def rate(ix, m, end): r = S[ix] > m; g = P[ix] <= m; s = S[ix] <= end; return (s[r & g].mean() if (r & g).any() else np.nan), (s[r & ~g].mean() if (r & ~g).any() else np.nan)
for m in [round(k * n / 32) for k in (4, 5, 6, 8, 10)]:
    ix = np.arange(len(F)); r = S > m; g = P <= m
    for end, lab in ((half - 1, "by the end of the first half"), (n - 2, "by the last layer")):
        a, b = rate(ix, m, end); D = []
        for _ in range(10000):
            j = np.concatenate([idx[topics[k]] for k in rng.integers(0, len(topics), len(topics))]); u, v = rate(j, m, end); D.append(u - v)
        lo, hi = np.nanpercentile(D, [2.5, 97.5]); O[f"landmark {m}, {lab}"] = dict(planet=[100 * a, int((r & g).sum())], none=[100 * b, int((r & ~g).sum())], difference=[100 * (a - b), 100 * lo, 100 * hi]); print(f"landmark layer {m:2d}, {lab}: planet already shown {100 * a:.1f}% (n {int((r & g).sum())}), no planet yet {100 * b:.1f}% (n {int((r & ~g).sum())}), difference {100 * (a - b):+.1f} ({100 * lo:+.1f} to {100 * hi:+.1f})")
json.dump(O, open(os.path.join(P1, "figures", f"p1-landmark-{label}.json"), "w"), indent=1)

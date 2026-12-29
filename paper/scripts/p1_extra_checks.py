"""
Paper 1, two checks after reading the Anthropic articles (26 Dec 2026, description, after the run; no new model run):
  1  Are the planets only neighbors of the name? Every shown word that is among the 10 (or 20) nearest words of ANY token of the prompt on the plain word table is taken out, then planets are counted again (hidden word and control words alike).
  2  Prompts that the model answered WRONGLY: is the hidden word readable early there, too?
Run it with:  <python> -I scripts/p1_extra_checks.py "<run folder>" [label]      (P1_MODEL=13B for the 13B)       Writes figures/p1-extra-checks-<label>.json
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"; MODEL = os.environ.get("P1_MODEL", "7B"); near = {}


def nearest_7b():                                                            # the word table of the 7B is on the Mac
    s0 = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}; exec(compile(s0[:s0.index("def banned(f, k):")], "early", "exec"), g); U, W, vec, mid = (g[k] for k in ("U", "W", "vec", "mid"))
    ids = np.unique(np.load(os.path.join(run, "p1-run510-7B.npz"))["token_ids"]); wt = np.load(os.path.join(os.path.dirname(P1), "first-experiment", "results", "run 5.8", "lens", "exp5-word-table-bf16.npz")); g["wu"] = wt["wu"]; Q = vec(ids) - mid; g["wu"] = None; Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
    for a in range(0, len(ids), 500):
        C = Q[a:a + 500] @ U.T; p = np.argpartition(-C, 21, 1)[:, :21]; o = np.argsort(-np.take_along_axis(C, p, 1), 1); near.update({int(t): W[r] for t, r in zip(ids[a:a + 500], np.take_along_axis(p, o, 1))})


if MODEL == "7B": nearest_7b()
elif os.path.exists(os.path.join(run, f"p1-run510-{MODEL}-near-tokens.npz")): q_ = np.load(os.path.join(run, f"p1-run510-{MODEL}-near-tokens.npz")); near.update({int(t): r for t, r in zip(q_["token_ids"], q_["near21"])})      # calculated on Colab after the planned cells
z = {k: v for k, v in np.load(os.path.join(run, f"p1-run510-{MODEL}.npz")).items()}
src = open(os.path.join(P1, "scripts", "p1_run510_analyze.py"), encoding="utf8").read(); a = "src = w[~no[w] & on_map[w]]"; assert src.count(a) == 1; b = "z[\"ok\"][row[(x[\"name\"], OWN)]] != 1"; assert src.count(b) == 1


def module(extra, want):
    m = types.ModuleType("an"); m.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(src.replace(a, "src = w[~no[w] & on_map[w] & ~EXTRA(z, a, b, len(forms))[w]]").replace(b, b.replace("!= 1", f"!= {want}")).replace('if __name__ == "__main__":', "if False:"), "an", "exec"), m.__dict__); m.EXTRA = extra; return m


def taken_out(n):
    def f(z, a, b, size):
        x = np.zeros(size, bool)
        for t in np.unique(z["token_ids"][a:b]): x[near[int(t)][:n + 1]] = True
        return x
    return f


none = lambda z, a, b, size: np.zeros(size, bool); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; dec = lambda k: memo.setdefault(k, tk.decode([k])); O = {}; h = lambda v: f"{v[0]:.1f} ({v[1]:.1f} to {v[2]:.1f})"
for lab, ex, ok in (("as in the test", none, 1), ("without the 10 nearest words of every prompt token", taken_out(10), 1), ("without the 20 nearest words of every prompt token", taken_out(20), 1), ("prompts answered WRONGLY", none, 0)):
    if ex is not none and not near: print(lab, "- no list of nearest words yet"); continue
    an = module(ex, ok); rows = an.facts_table(z, an.load_items(os.path.join(P1, "data", "p1-run510-all.json")), dec); O[lab] = q = {"n": len(rows)}
    for part in ("third", "half"):
        v, t = an.early(rows, 0, part); c = ~np.isnan(v[:, 1, 0])
        for k, w in enumerate(("itself", "planet", "either")): q[f"{part}, {w}"] = dict(hidden=an.interval(v[:, 0, k], t, 95, draws=10000), control=an.interval(v[c, 1, k], t[c], 95, draws=10000), minus=an.interval((v[:, 0, k] - v[:, 1, k])[c], t[c], 99, draws=10000))
    print(f"{lab}: n {len(rows)}"); [print(f"   {w:14s} {h(q[w]['hidden'])}, control {h(q[w]['control'])}, minus {h(q[w]['minus'])}") for w in ("half, itself", "half, planet", "half, either", "third, either")]
json.dump(O, open(os.path.join(P1, "figures", f"p1-extra-checks-{label}.json"), "w"), indent=1)

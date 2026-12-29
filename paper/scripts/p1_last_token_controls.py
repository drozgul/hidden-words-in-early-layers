"""
Paper 1 (26 Dec 2026, description): how often are control words of the same topic shown at the LAST token (second half of the layers), in the prompt that needs the hidden word and in the one that does not?
Run it with:  <python> -I scripts/p1_last_token_controls.py "<run folder with p1-run510-7B.npz>" [label]
"""
import json, os, sys, types
import numpy as np
MODEL = os.environ.get("P1_MODEL", "7B"); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"; an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
z = np.load(os.path.join(run, f"p1-run510-{MODEL}.npz")); top, off, ok = z["top"][:, :, :10], z["offsets"], z["ok"]; num = {str(w): i for i, w in enumerate(z["forms"])}; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; n = int(z["n_layers"]); F = [x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")) if (x["name"], 0) in row and ok[row[(x["name"], 0)]] == 1]; t = np.array([x["family"] for x in F]); H = np.array([num[an.plain(x["hidden"])] for x in F]); O = {"n": len(F)}
for c, lab in ((0, "needed"), (1, "not needed"), (2, "named twin")):
    v = np.full((len(F), 2), np.nan)
    for i, x in enumerate(F):
        if (x["name"], c) not in row: continue
        s = set(np.unique(top[off[row[(x["name"], c)] + 1] - 1, n // 2:n - 1]).tolist()); ctl = H[(t == t[i]) & (H != H[i])]; v[i] = [H[i] in s, np.mean([k in s for k in ctl]) if len(ctl) else np.nan]
    q = ~np.isnan(v[:, 1]); e = ~np.isnan(v[:, 0]); O[lab] = dict(hidden=an.interval(v[e, 0], t[e], 95), control=an.interval(v[q, 1], t[q], 95)); print(f"{lab:11s} hidden word at the last token {O[lab]['hidden']}, control words {O[lab]['control']}")
json.dump(O, open(os.path.join(P1, "figures", f"p1-last-token-controls-{label}.json"), "w"), indent=1)

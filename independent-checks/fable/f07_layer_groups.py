"""Reviewer program (Fable, code review). Run 5.12: the borders of the workspace, recalculated from the saved values with the rule as the Methods section states it
(maximum over ALL layers, all layers may be marked), and compared with the rule of the program (layer 0 and the last layer are left out). Own bootstrap over the 200 texts.
Also: is the data of the prompts in line with the list of the prompts (start token, cue)?     Run:  python -I f07_layer_groups.py"""
import json, os
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); F = os.path.join(P1, "results", "run 5.12")
def longest(ok):
    best, cur = [], []
    for l, o in enumerate(ok):
        cur = cur + [l] if o else []
        if len(cur) > len(best): best = cur
    return (best[0], best[-1]) if len(best) >= 3 else None
def rule_text(k, a, n): return longest((k > k.max() / 2) & (a > a.max() / 2) & (n < n.max() / 2))
def rule_program(k, a, n):
    N = len(k); c = np.arange(1, N - 1); ok = np.zeros(N, bool); ok[c] = (k[c] > .5 * k[c].max()) & (a[c] > .5 * a[c].max()) & (n[c] < .5 * n[1:].max()); return longest(ok)
runs = lambda v: ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in zip(*(lambda x: (x[np.r_[True, np.diff(x) > 1]], x[np.r_[np.diff(x) > 1, True]]))(np.flatnonzero(v)))) if v.any() else "none"
for m in ("7B", "13B"):
    z = np.load(os.path.join(F, f"p1-run512-{m}.npz")); K, A, S, N1, KR = z["K"], z["A_adjacent"], z["A_shuffled"], z["N1"], z["K_random"]; N, T = K.shape; print(f"\n{m}: {N} layers x {T} texts; positions {z['positions'][0]} to {z['positions'][-1]} ({len(z['positions'])})")
    k, a, n = K.mean(1) - KR, (A - S).mean(1), N1.mean(1); print("  sharpness above half of max (all layers):", runs(k > k.max() / 2), "| top layer", int(k.argmax()), "| persistence above half:", runs(a > a.max() / 2), "| top", int(a.argmax()), "| next word below half:", runs(n < n.max() / 2), "| next word in the last layer: %.3f, max %.3f" % (n[-1], n.max()))
    print("  workspace, rule as in the Methods text:", rule_text(k, a, n), "| rule of the program:", rule_program(k, a, n)); print("  random baseline of the sharpness by layer (first 5, last 3):", np.round(KR[:5], 2), np.round(KR[-3:], 2), "| raw sharpness layer 0, 5, 10, 20, last:", np.round(K.mean(1)[[0, 5, 10, 20, N - 1]], 2))
    rng = np.random.default_rng(7); st = {"text": [], "program": []}
    for _ in range(10000):
        i = rng.integers(0, T, T); kk, aa, nn = K[:, i].mean(1) - KR, (A[:, i] - S[:, i]).mean(1), N1[:, i].mean(1)
        for lab, f in (("text", rule_text), ("program", rule_program)): q = f(kk, aa, nn); st[lab].append((q[0], q[1]) if q else (np.nan, np.nan))
    for lab, v in st.items(): v = np.array(v); print(f"  bootstrap ({lab} rule): start 2.5% to 97.5%: {np.nanpercentile(v[:, 0], [2.5, 97.5])}, end: {np.nanpercentile(v[:, 1], [2.5, 97.5])}, without workspace {np.isnan(v[:, 0]).mean():.4f}, start values: {dict(zip(*np.unique(v[:, 0][~np.isnan(v[:, 0])], return_counts=True)))}")
    # persistence is counted on tokens: how often is the first token at t and t+1 the same WORD but another token?
    t1 = z["top1"]; print("  top1", t1.shape, "| pred", z["pred"].shape)
# prompts of run 5.12
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); PR = json.load(open(os.path.join(P1, "data", "p1-run512-prompts.json"), encoding="utf8")); facts = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}
bad = sum(1 for p in PR if p["ids"][0] != 100257 or [k - 1 for k in p["cue"]] != facts[p["name"]]["cue_tokens"][0] or tk.decode(p["ids"][1:]).strip() != facts[p["name"]]["sentences"][0].strip()); print(f"\nprompts of run 5.12: {len(PR)}, keys {sorted(PR[0])}; not in line with the list of facts (start token, cue + 1, text): {bad}")

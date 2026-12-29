"""Reviewer program (Fable, code review). The tokens "Fact" and ":" have the same context in every prompt (start token, "Fact", ":"), so their lists should be the same in every prompt.
How much do the saved lists differ (numeric noise of the half-precision numbers, the padding and the batch)?   Run:  python -I f04_same_token_noise.py 7B|13B"""
import os, sys
import numpy as np
M = sys.argv[1]; P1 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); z = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); off = z["offsets"][:-1]; tt = z["top_token"]; rng = np.random.default_rng(1); pick = rng.choice(len(off), 300, replace=False)
for r in (0, 1):
    L = tt[off[pick] + r][:, :, :10]; ref = L[0]; same1 = (L[:, :, 0] == ref[None, :, 0]).mean(0); ov = np.array([[len(set(L[i, l]) & set(ref[l])) / 10 for l in range(L.shape[1])] for i in range(len(L))]).mean(0)
    print(M, "token", r, "| share of prompts with the same first word as prompt 1, by layer:", np.round(same1, 2).tolist()); print("   mean overlap of the first 10 tokens with prompt 1, by layer:", np.round(ov, 2).tolist())

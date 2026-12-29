"""
Paper 1 (27 Dec 2026; saved as a program of its own on 28 Dec 2026): do the lens vectors divide the layers into two blocks? From the similarity of the lens vectors between all layers (CKA, run 5.12):
  first method   the border with the largest difference between the mean similarity inside the two blocks and between them          second method   the sign change of the second eigenvector of the normalized graph Laplacian (spectral partition)
Adds the entry "cka" to figures/p1-layer-groups.json (run p1_layer_groups_summary.py first).        Run it with:  <python> -I scripts/p1_layer_blocks.py
"""
import json, os
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); p = os.path.join(P1, "figures", "p1-layer-groups.json"); G = json.load(open(p))
for m in ("7B", "13B"):
    C = np.load(os.path.join(P1, "results", "run 5.12", f"p1-run512-{m}.npz"))["cka"].astype(float); N = len(C); assert np.allclose(C, C.T, atol=1e-3); off = ~np.eye(N, dtype=bool)
    def gap(c): s = np.zeros((N, N), bool); s[:c, :c] = s[c:, c:] = True; return C[s & off].mean() - C[~s].mean()
    g = {c: gap(c) for c in range(2, N - 1)}; c1 = max(g, key=g.get); W = C * off; d = np.diag(W.sum(1) ** -.5); v = np.linalg.eigh(d @ (np.diag(W.sum(1)) - W) @ d)[1][:, 1]; flips = [i for i in range(1, N) if (v[i] > 0) != (v[i - 1] > 0)]
    T = round(N / 3); b = G[m]["workspace"]; f = lambda a, c: float(np.mean([C[i, j] for i in a for j in c if i != j])); w = range(b[0], b[1] + 1); G[m]["cka"] = dict(first_block=[0, c1 - 1], second_block=[c1, N - 1], second_method=flips, inside_first_third=round(f(range(T), range(T)), 2), first_third_and_workspace=round(f(range(T), w), 2), inside_workspace=round(f(w, w), 2), lowest_neighbors=round(float(min(C[i, i + 1] for i in range(N - 1))), 2)); print(m, G[m]["cka"])
json.dump(G, open(p, "w"), indent=1)

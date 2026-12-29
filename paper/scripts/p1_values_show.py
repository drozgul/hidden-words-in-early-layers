"""
Paper 1 (28 Dec 2026): shows the J-lens values of the example prompt (results/values of one prompt, from p1_values_one_prompt.py): for "da" and "ama" the first ten words with their values, and how far Portugal and Lisbon are from the tenth word.
Run it with:  <python> -I scripts/p1_values_show.py       Writes "results/values of one prompt/climb of Portugal and Lisbon.png"
"""
import os, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(P1, "results", "values of one prompt"); z = np.load(os.path.join(D, "vasco-da-gama-13B-layers-0-6.npz")); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); tok = [str(t).strip() for t in z["tokens"]]; W = [str(w) for w in z["words"]]; v, p, tv, tt = z["value"], z["place"], z["top_value"], z["top_token"]; ip, il = W.index("portugal"), W.index("lisbon")
for name in ("da", "ama"):
    t = len(tok) - 1 - tok[::-1].index(name); print(f"\n##### {name!r}")
    for l in range(7): print(f"layer {l}: 1st word {tv[l, t, 0]:.2f}, 10th {tv[l, t, 9]:.2f}, 40th {tv[l, t, 39]:.2f}, mean of all words {z['mean'][l, t]:.2f} (SD {z['sd'][l, t]:.2f}) | Portugal {v[l, t, ip]:.2f}, place {p[l, t, ip]:,}, below the 10th by {tv[l, t, 9] - v[l, t, ip]:.2f} | Lisbon {v[l, t, il]:.2f}, place {p[l, t, il]:,}, below the 10th by {tv[l, t, 9] - v[l, t, il]:.2f}")
    for l in (5, 6): print(f"   layer {l}, first 12:", "; ".join(f"{tk.decode([int(k)]).strip() or '?'} {x:.2f}" for k, x in zip(tt[l, t, :12], tv[l, t, :12]))); print("     other words:", "; ".join(f"{w} {v[l, t, q]:.2f} (place {p[l, t, q]:,})" for q, w in enumerate(W) if q not in (ip, il)))
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 10}); fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True)
for a, name in zip(ax, ("da", "ama")):
    t = len(tok) - 1 - tok[::-1].index(name); x = np.arange(7); ten = tv[:, t, 9]; a.fill_between(x, ten, 40, color="#f6efdc", lw=0, zorder=0); a.plot(x, ten, color="#8a8f98", lw=1.8, ls=(0, (4, 2)))
    for q, o_, c, lab in ((ip, il, "#c27f00", "Portugal"), (il, ip, "#00866c", "Lisbon")):
        a.plot(x, v[:, t, q], color=c, lw=2.4, marker="o", ms=6, zorder=3)
        for l in range(7): a.annotate(f"{p[l, t, q]:,}", (l, v[l, t, q]), xytext=(0, 9 if v[l, t, q] >= v[l, t, o_] else -16), textcoords="offset points", ha="center", fontsize=8.4, color=c, zorder=5)
        a.text(6.15, v[6, t, q] + (0 if abs(v[6, t, q] - v[6, t, o_]) > 1 else .55 if v[6, t, q] > v[6, t, o_] else -.55), lab, color=c, va="center", fontweight="bold")
    a.text(.05, ten[0] + .25, "10th word: the first ten words begin here", color="#5b6068", fontsize=8.6); a.set_title(f"“{name}” in “Vasco da Gama” (13B model)", loc="left", fontsize=11, fontweight="bold"); a.set_xlabel("Layer"); a.set_xlim(-.3, 7.2); a.set_xticks(x); [s.set_visible(False) for k, s in a.spines.items() if k in ("top", "right")]
lo = min(v[:, [len(tok) - 1 - tok[::-1].index(n) for n in ("da", "ama")]][..., [ip, il]].min(), 0) - 1; hi = max(tv[:, [len(tok) - 1 - tok[::-1].index(n) for n in ("da", "ama")], 0].max(), 1) + 1; ax[0].set_ylim(lo, hi); ax[0].set_ylabel("J-lens value"); ax[0].text(6.7, lo + .25, "small numbers: place among 100,278 words", color="#5b6068", fontsize=8.4, ha="right"); fig.tight_layout(); fig.savefig(os.path.join(D, "climb of Portugal and Lisbon.png"), dpi=200, facecolor="white"); print("\npicture saved")

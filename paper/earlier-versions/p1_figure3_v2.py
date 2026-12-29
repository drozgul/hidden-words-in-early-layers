"""
Paper 1, figure 3 of version 2: the hidden word at the name and at the last token, in a question that needs it and in one that does not.
Raw reading of run 5.9 (OLMo-2-7B-Instruct, 214 facts answered right). Band: 95% interval, bootstrap over 31 topics.
Run it with:  <python> -I scripts/p1_figure1.py        Writes: figures/Figure 3 (draft v2).png and .pdf
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E = os.path.join(os.path.dirname(HERE), "first-experiment")
z = np.load(os.path.join(E, "results", "run 5.9", "exp5-run5.9-reading.npz"))
name, kind, off, place, ok = (z[k] for k in ("name", "kind", "offsets", "hid_place", "answer_ok"))
facts = {f["name"]: f for f in json.load(open(os.path.join(E, "data", "exp5-run59-facts.json")))["items"]}
row = {(str(n), int(k)): i for i, (n, k) in enumerate(zip(name, kind))}
own = sorted(n for n in facts if ok[row[(n, 0)]] == 1)
topic = np.array([facts[n]["family"] for n in own]); rng = np.random.default_rng(1)


def lit(n, k):
    h = place[off[row[(n, k)]]:off[row[(n, k)] + 1]]
    return h[facts[n]["cue_tokens" if k == 0 else "twin_cue_tokens"]].min(0) <= 10, h[-1] <= 10


C = np.array([[lit(n, k) for k in (0, 1)] for n in own], float)             # facts x (needed, not needed) x (cue, last) x layers
T = np.unique(topic); G = np.array([C[topic == t].sum(0) for t in T]); N = np.array([(topic == t).sum() for t in T], float)
B = np.stack([G[p].sum(0) / N[p].sum() for p in rng.integers(0, len(T), (4000, len(T)))])
mean, lo, hi = 100 * C.mean(0), *(100 * np.percentile(B, q, axis=0) for q in (2.5, 97.5))

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
S = ((0, "#257de0", "The question needs the hidden word"), (1, "#f47230", "The question does not need it"))
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
x = np.arange(C.shape[-1])
for a, s, t in ((ax[0], 0, "At the name, for example “Vasco da Gama”"), (ax[1], 1, "At the last token, where the answer starts")):
    for k, c, lab in S:
        a.fill_between(x, lo[k, s], hi[k, s], color=c, alpha=.12, lw=0)
        a.plot(x, mean[k, s], color=c, lw=2, solid_capstyle="round", solid_joinstyle="round", label=lab)
    a.set_title(t, loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=8)
    a.set_xlim(0, 30); a.set_ylim(0, 100); a.set_xticks(range(0, 31, 5)); a.set_yticks(range(0, 101, 25)); a.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0, colors=SOFT); a.set_xlabel("Layer", color=SOFT)
    for sp in a.spines.values(): sp.set_visible(False)
ax[0].set_ylabel("Prompts that show the hidden word\n(J-lens top 10)", color=SOFT)
for k, c, _ in S:
    l = int(mean[k, 1].argmax()); a = ax[1]
    a.plot(l, mean[k, 1, l], "o", ms=7, color=c, mec="white", mew=1.6, zorder=5)
    a.annotate(f"{mean[k, 1, l]:.0f}%", (l, mean[k, 1, l]), xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontsize=9)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper left", bbox_to_anchor=(.085, 1.075), ncol=2, frameon=False, fontsize=9, labelcolor=INK, handlelength=1.6, columnspacing=2.2)
fig.tight_layout(w_pad=2.2)
for e in ("png", "pdf"): fig.savefig(os.path.join(HERE, "figures", f"Figure 3 (draft v2).{e}"), dpi=220, bbox_inches="tight", facecolor="white")
print("best layer at the last word:", [(int(mean[k, 1].argmax()), round(float(mean[k, 1].max()), 1)) for k in (0, 1)], "| largest gap at the cue:", round(float(np.abs(mean[0, 0] - mean[1, 0]).max()), 1))

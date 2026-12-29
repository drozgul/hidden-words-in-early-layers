"""
Paper 1, run 5.12: Figure S5, the groups of layers in both models. Three curves in percent of their maximum (as in the rule): sharpness of the readout, persistence of the first word, and first word = next word of the model. Blue area: workspace by the rule. Gray area: the first third of the layers. Dashed line: half of the maximum.
Run it with:  <python> -I scripts/p1_figure_layer_groups.py ["<results folder>" "<output without ending>"]
"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P1, "results", "run 5.12"); OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(P1, "figures", "Figure S5 (draft v2)"); R = json.load(open(os.path.join(D, "p1-run512-analysis.json"))); INK, SOFT, SHARP, PERS, NEXT, WORK = "#191919", "#666666", "#c2410c", "#008a5c", "#6d5bd0", "#e6effb"; THIRD = {"7B": 11, "13B": 13}
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42}); S = [s for s in ("7B", "13B") if s in R]; fig, ax = plt.subplots(1, len(S), figsize=(9.2, 3.5), sharey=True, gridspec_kw=dict(wspace=.08), squeeze=False); ax = ax[0]
for a, m in zip(ax, S):
    r = R[m]; N = r["blocks"]; x = np.arange(N); n = lambda k, last: 100 * np.array(r[k]) / max(r[k][1:last]); C = dict(sharpness=n("sharpness", N - 1), persistence=n("persistence", N - 1), next_word=n("next_word", N)); b = r["workspace"]; a.axvspan(-.5, THIRD[m] - .5, color="#f0f0f0", lw=0, zorder=0)
    if b: a.axvspan(b[0] - .5, b[1] + .5, color=WORK, lw=0, zorder=0)
    [a.axhline(y, color="#e2e2e2", lw=.8, zorder=1) for y in (0, 100)]; a.axhline(50, color="#9a9a9a", lw=1, ls=(0, (4, 3)), zorder=1); lim = dict(solid_capstyle="round", solid_joinstyle="round")
    a.plot(x, C["next_word"], color=NEXT, lw=2, ls=(0, (1.2, 1.4)), zorder=3, label="First word = next word of the model"); a.plot(x, C["persistence"], color=PERS, lw=2, ls=(0, (6, 2)), zorder=4, label="Persistence of the first word"); a.plot(x, C["sharpness"], color=SHARP, lw=2.2, zorder=5, label="Sharpness of the readout", **lim)
    g = [((THIRD[m] - 1) / 2, "first third")] + ([((b[0] + b[1]) / 2, f"workspace\n{b[0]} to {b[1]}")] if b else []); [a.text(c, 117, t, ha="center", va="center", fontsize=8.6, color=INK if "work" in t else SOFT, linespacing=1.25) for c, t in g]
    a.set_xlim(-.5, N - .5); a.set_ylim(-12, 128); a.set_yticks([0, 50, 100]); a.set_yticklabels(["0%", "50%", "100%"]); a.set_xticks(range(0, N, 5)); a.tick_params(length=0, colors=SOFT); [s.set_visible(False) for s in a.spines.values()]; a.set_title(f"OLMo-2-{m}, {N} layers", loc="left", fontsize=10.5, color=INK, pad=8); a.set_xlabel("Layer", color=SOFT)
ax[0].set_ylabel("Share of the maximum", color=SOFT); h, l = ax[0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="lower center", bbox_to_anchor=(.5, -.1), ncol=3, frameon=False, fontsize=9, handlelength=3, columnspacing=2.4, labelcolor=INK)
for e in ("png", "pdf"): fig.savefig(f"{OUT}.{e}", dpi=200, bbox_inches="tight", facecolor="white")
print("saved", os.path.basename(OUT))

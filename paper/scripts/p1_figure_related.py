"""
Paper 1 (27 Dec 2026, exploratory): Figure S4: number of related words (score 45 or more, mean of two judges) among ten shown words, layer by layer, at the last token of the name and at the last token of the prompt (60 prompts). Values from p1_related_0_100_analyze.py.
Run it with:  <python> -I scripts/p1_figure_related.py       Writes figures/Figure S4 (draft v1).png and .pdf
"""
import json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = json.load(open(os.path.join(P1, "figures", "p1-related-0-100.json"))); INK, SOFT, GOLD, GRAY = "#191919", "#666666", "#b87a00", "#7a808a"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42}); fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True, gridspec_kw=dict(wspace=.12))
for a, m, th in zip(ax, ("7B", "13B"), (11, 13)):
    C = {w: [v["close"] + v["medium"] for v in O[m]["by layer"][w]] for w in ("name", "last")}; n = len(C["name"]); x = range(n); a.axvspan(-.5, th - .5, color="#f1f1f1", lw=0, zorder=0); [a.axhline(y, color="#e4e4e4", lw=.8, zorder=0) for y in (0, 5, 10)]
    a.plot(x, C["last"], color=GRAY, lw=2, ls=(0, (4, 2)), zorder=3); a.plot(x, C["name"], color=GOLD, lw=2, zorder=4); k = round(n * .42); a.annotate("at the name", (k, C["name"][k]), xytext=(0, 9), textcoords="offset points", ha="center", color=GOLD, fontsize=9); j = max(range(n), key=lambda i: C["last"][i]); a.annotate("at the last token", (j, C["last"][j]), xytext=(0, 7), textcoords="offset points", ha="center", color=SOFT, fontsize=9)
    a.set_xlim(-.5, n - .5); a.set_ylim(0, 10); a.set_yticks([0, 5, 10]); a.set_xticks(range(0, n, 5 if n < 35 else 10)); a.tick_params(length=0, colors=SOFT); [s.set_visible(False) for s in a.spines.values()]; a.set_title(f"OLMo-2-{m}", loc="left", fontsize=10.5, color=INK, pad=6); a.set_xlabel("Layer", color=SOFT)
ax[0].set_ylabel("Related words among ten", color=SOFT)
for e in ("png", "pdf"): fig.savefig(os.path.join(P1, "figures", f"Figure S4 (draft v1).{e}"), dpi=200, bbox_inches="tight", facecolor="white")

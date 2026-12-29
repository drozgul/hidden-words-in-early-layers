"""
Paper 1, version 4 of the manuscript: figure 1, the example (Vasco da Gama). New against version 2: where the hidden word and the answer are shown at the same token and layer, both are drawn. Data: figures/p1-early-layers.json
Run it with:  <python> -I scripts/p1_figure1_v4.py       Writes: figures/Figure 1 (draft v4).png/.pdf
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = json.load(open(os.path.join(P1, "figures", "p1-early-layers.json"))); X = D["example"]
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"; BLUE, ORANGE, AQUA, GOLD = "#257de0", "#f47230", "#00b894", "#eda100"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})


def save(fig, name):
    for e in ("png", "pdf"): fig.savefig(os.path.join(P1, "figures", f"{name}.{e}"), dpi=220, bbox_inches="tight", facecolor="white")


# the example: which token shows what in which layer. The hidden word covers a planet at the same place; the answer is drawn on top of the hidden word
tok = [t.strip() for t in X["tokens"]]; first = 1 + tok.index("The") - 1; hid = {(a, l) for a, l, _ in X["hidden"]}; ans = {(a, l) for a, l, _ in X["answer"]}; moon = {}
for a, l, p, w in X["moon"]: moon.setdefault((a, l), []).append((p, w))
show = list(range(first, len(tok))); y = {a: len(show) - 1 - i for i, a in enumerate(show)}
fig, ax = plt.subplots(figsize=(7.0, 3.9)); ax.axvspan(-.5, 10.5, color="#f3f3f3", lw=0, zorder=0); ax.text(5, len(show) - .35, "first third of the layers", ha="center", va="bottom", color=SOFT, fontsize=8.5)
for a in show: ax.axhline(y[a], color=GRID, lw=.8, zorder=1)
for (a, l) in moon:
    if (a, l) not in hid and a in y: ax.plot(l, y[a], "o", ms=5.6, mfc="white", mec=BLUE, mew=1.7, zorder=3)
for (a, l) in ans:
    if (a, l) not in hid and a in y: ax.plot(l, y[a], "s", ms=5.2, color=AQUA, mec="white", mew=.6, zorder=3)
for (a, l) in hid:
    if a in y:
        ax.plot(l, y[a], "o", ms=8, color=GOLD, mec="white", mew=.8, zorder=4)
        if (a, l) in ans: ax.plot(l, y[a], "s", ms=3.4, color="#00866c", mec="white", mew=.4, zorder=5)
ax.set_yticks([y[a] for a in show]); ax.set_yticklabels([tok[a] for a in show]); ax.set_xticks(range(0, 31, 5)); ax.set_xlim(-.5, 30.5); ax.set_ylim(-.7, len(show) - .3); ax.set_xlabel("Layer", color=SOFT); ax.tick_params(length=0, colors=SOFT); ax.tick_params(axis="y", colors=INK)
name = [a for a in show if tok[a] in ("Vas", "co", "da", "G", "ama")]; ax.annotate("", xy=(-3.9, y[name[0]] + .35), xytext=(-3.9, y[name[-1]] - .35), annotation_clip=False, arrowprops=dict(arrowstyle="-", color=SOFT, lw=1)); ax.text(-4.2, (y[name[0]] + y[name[-1]]) / 2, "name", rotation=90, ha="right", va="center", color=SOFT, fontsize=8.5)
g = tok.index("ama"); lb = min(l for (a, l), v in moon.items() if a == g and any(w == "brazil" for _, w in v)); lp = min(l for (a, l) in hid if a == g); le = min(l for (a, l) in hid if a == len(tok) - 1)
ax.annotate("Brazil", (lb, y[g]), xytext=(lb - 2.6, y[g] + 1.55), color=INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.8, shrinkB=4)); ax.annotate("Portugal", (lp, y[g]), xytext=(lp + 2.2, y[g] - 1.45), color=INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.8, shrinkB=4)); ax.annotate("Portugal", (le, y[len(tok) - 1]), xytext=(le - 3.1, y[len(tok) - 1] + .85), color=INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.8, shrinkB=4))
for s in ax.spines.values(): s.set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=BLUE, mew=1.7), plt.Line2D([], [], marker="o", ls="", ms=7, color=GOLD), plt.Line2D([], [], marker="s", ls="", ms=5.5, color=AQUA), (plt.Line2D([], [], marker="o", ls="", ms=8, color=GOLD), plt.Line2D([], [], marker="s", ls="", ms=3.4, color="#00866c", mec="white", mew=.4))]
fig.legend(h, ["A planet: “Portugal” is one of its 10 nearest words", "The hidden word “Portugal” (Sun)", "The answer “Lisbon”", "Hidden word and answer"], loc="upper left", bbox_to_anchor=(.1, 1.055), ncol=2, frameon=False, fontsize=8.6, labelcolor=INK, handletextpad=.3, columnspacing=1.3); save(fig, "Figure 1 (draft v4)")
last = len(tok) - 1; print("last token: hidden word from layer", min(l for a, l in hid if a == last), "| answer from layer", min(l for a, l in ans if a == last), "| both in", sorted(l for a, l in hid & ans if a == last)); print("name: both in", sorted((tok[a], l) for a, l in hid & ans if a in name))

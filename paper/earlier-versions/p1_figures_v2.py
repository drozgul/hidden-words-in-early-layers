"""
Paper 1, version 2 of the manuscript: the example (Vasco da Gama) and the early layers. Data: figures/p1-early-layers.json
Run it with:  <python> -I scripts/p1_figures_v2.py       Writes: figures/Example (draft).png/.pdf, figures/Early layers (draft).png/.pdf
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = json.load(open(os.path.join(P1, "figures", "p1-early-layers.json"))); X = D["example"]
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"; BLUE, ORANGE, AQUA, GOLD = "#257de0", "#f47230", "#00b894", "#eda100"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})


def save(fig, name):
    for e in ("png", "pdf"): fig.savefig(os.path.join(P1, "figures", f"{name}.{e}"), dpi=220, bbox_inches="tight", facecolor="white")


# the example: which token shows what in which layer. One sign per place: hidden word before moon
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
    if a in y: ax.plot(l, y[a], "o", ms=7, color=GOLD, mec="white", mew=.8, zorder=4)
ax.set_yticks([y[a] for a in show]); ax.set_yticklabels([tok[a] for a in show]); ax.set_xticks(range(0, 31, 5)); ax.set_xlim(-.5, 30.5); ax.set_ylim(-.7, len(show) - .3); ax.set_xlabel("Layer", color=SOFT); ax.tick_params(length=0, colors=SOFT); ax.tick_params(axis="y", colors=INK)
name = [a for a in show if tok[a] in ("Vas", "co", "da", "G", "ama")]; ax.annotate("", xy=(-3.9, y[name[0]] + .35), xytext=(-3.9, y[name[-1]] - .35), annotation_clip=False, arrowprops=dict(arrowstyle="-", color=SOFT, lw=1)); ax.text(-4.2, (y[name[0]] + y[name[-1]]) / 2, "name", rotation=90, ha="right", va="center", color=SOFT, fontsize=8.5)
g = tok.index("ama"); lb = min(l for (a, l), v in moon.items() if a == g and any(w == "brazil" for _, w in v)); lp = min(l for (a, l) in hid if a == g); le = min(l for (a, l) in hid if a == len(tok) - 1)
ax.annotate("Brazil", (lb, y[g]), xytext=(lb - 2.6, y[g] + 1.55), color=INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.8, shrinkB=4)); ax.annotate("Portugal", (lp, y[g]), xytext=(lp + 2.2, y[g] - 1.45), color=INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.8, shrinkB=4)); ax.annotate("Portugal", (le, y[len(tok) - 1]), xytext=(le - 3.1, y[len(tok) - 1] + .85), color=INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.8, shrinkB=4))
for s in ax.spines.values(): s.set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=BLUE, mew=1.7), plt.Line2D([], [], marker="o", ls="", ms=7, color=GOLD), plt.Line2D([], [], marker="s", ls="", ms=5.5, color=AQUA)]
fig.legend(h, ["A planet: “Portugal” is one of its 10 nearest words", "The hidden word “Portugal” (Sun)", "The answer “Lisbon”"], loc="upper left", bbox_to_anchor=(.1, 1.0), ncol=3, frameon=False, fontsize=8.6, labelcolor=INK, handletextpad=.3, columnspacing=1.3); save(fig, "Figure 1 (draft v2)")
print("example: Brazil first at the last piece of the name in layer", lb, "| Portugal there in layer", lp, "| Portugal at the last token in layer", le, "| moons at the name, layers 0-15:", sorted({(l, w, p) for (a, l), v in moon.items() for p, w in v if a in name and l <= 15}))
# the early layers, counted up
B = D["by layer"]; x = range(31); fig, ax = plt.subplots(figsize=(6.2, 3.2)); ax.axvspan(0, 10, color="#f3f3f3", lw=0, zorder=0); ax.text(5, 102, "first third of the layers", ha="center", va="bottom", color=SOFT, fontsize=8.5)
for k, c, ls, lab, dy in (("either, hidden", BLUE, "-", "Hidden word itself, or one step from a planet", 0), ("itself, hidden", AQUA, "-", "Hidden word itself, at any token", 0), ("itself at the last token, hidden", ORANGE, "-", "Hidden word itself, at the last token", 0), ("either, same topic", SOFT, (0, (4, 3)), "Control words of the same topic, itself or one step", 0)):
    ax.plot(x, B[k], color=c, lw=2 if c != SOFT else 1.5, ls=ls, label=lab, solid_capstyle="round", zorder=3 if c != SOFT else 2)
for k, dy, ha in (("either, hidden", 7, "right"), ("itself, hidden", -13, "left"), ("itself at the last token, hidden", 6, "right"), ("either, same topic", 6, "right")):
    v = B[k][15]; col = {"either, hidden": BLUE, "itself, hidden": AQUA, "itself at the last token, hidden": ORANGE}.get(k, SOFT); ax.plot(15, v, "o", ms=6.5, color=col, mec="white", mew=1.4, zorder=5, clip_on=False); ax.annotate(f"{v:.1f}%", (15, v), xytext=(3 if ha == "left" else -3, dy), textcoords="offset points", ha=ha, color=INK, fontsize=8.8)
ax.set_xlim(0, 30); ax.set_ylim(0, 101); ax.set_xticks(range(0, 31, 5)); ax.set_yticks(range(0, 101, 25)); ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)]); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0, colors=SOFT); ax.set_xlabel("Layers read so far (from layer 0)", color=SOFT); ax.set_ylabel("Prompts", color=SOFT)
for s in ax.spines.values(): s.set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.09, 1.13), ncol=2, frameon=False, fontsize=8.4, labelcolor=INK, handlelength=1.8, columnspacing=1.6); save(fig, "Figure 2 (draft v2)")

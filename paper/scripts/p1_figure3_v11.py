"""Paper 1, Figure 3 of version 6.41: tokens before the cue, at the cue and after it, in the first third of the
layers (above) and in all sensory layers (below). Data: figures/p1-sensory-numbers.json.

Run it with:  <python> -I scripts/p1_figure3_v11.py      Writes figures/Figure 3 (draft v11).png and .pdf
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES = os.path.join(P1, "figures")
DATA = json.load(open(os.path.join(FIGURES, "p1-sensory-numbers.json"), encoding="utf8"))
INK, SOFT, GRID, GOLD, GRAY = "#191919", "#666666", "#e4e4e4", "#eda100", "#9aa0a6"
POSITIONS = [-8, -7, -6, -5, -4, -3, -2, -1, "cue", 1, 2, 3]
PLACES = [0, 1, 2, 3, 4, 5, 6, 7, 8.35, 9.7, 10.7, 11.7]
ROWS = (("first third", "first third of the layers"), ("sensory", "all sensory layers"))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
                     "font.size": 9, "pdf.fonttype": 42, "axes.linewidth": 0.8})


def draw(axis, model: str, key: str, label: str) -> None:
    rows = {r["position"]: r for r in DATA[model][f"{key} | positions"]}
    axis.add_patch(Rectangle((7.85, 0), 1, 106, color="#f3f3f3", lw=0, zorder=0))
    for x, position in zip(PLACES, POSITIONS):
        if position not in rows:
            continue
        for group, shift, width, color in (("hidden", -0.17, 0.46, GOLD), ("control", 0.24, 0.26, GRAY)):
            value, low, high = rows[position][group]
            axis.bar(x + shift, value, width, color=color, zorder=3)
            if high - low > 0.05:
                axis.plot([x + shift] * 2, [low, high], color=INK, lw=0.8, zorder=4)
        if position == "cue" or position > 0:
            value, _, high = rows[position]["hidden"]
            axis.annotate(f"{value:.0f}%", (x - 0.17, high), xytext=(0, 3), textcoords="offset points",
                          ha="center", fontsize=8.5, color=INK)
    before = [rows[p]["hidden"] for p in POSITIONS[:8] if p in rows]
    text = f"{int(min(v[0] for v in before) + .5)}% to {int(max(v[0] for v in before) + .5)}%"
    axis.annotate(text, (3.5, max(v[2] for v in before) + 4), ha="center", fontsize=8.5, color=INK)
    axis.set_title(f"OLMo-2-{model}, {label}", loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=8)
    axis.set_xlim(-0.6, 12.3)
    axis.set_ylim(0, 106)
    axis.set_yticks(range(0, 101, 25))
    axis.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    shown = [(x, p) for x, p in zip(PLACES, POSITIONS) if p in rows]
    axis.set_xticks([x for x, _ in shown])
    axis.set_xticklabels([p if p == "cue" else f"+{p}" if p > 0 else f"−{-p}" for _, p in shown])
    axis.tick_params(length=0, colors=SOFT)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for tick in axis.get_xticklabels():
        if tick.get_text() == "cue":
            tick.set_color(INK)
            tick.set_fontweight("bold")


def main() -> None:
    figure, axes = plt.subplots(2, 2, figsize=(7.4, 5.4), sharey=True)
    for row, (key, label) in zip(axes, ROWS):
        for axis, model in zip(row, ("7B", "13B")):
            draw(axis, model, key, label)
        row[0].set_ylabel("Prompts that show the word", color=SOFT)
    for axis in axes[1]:
        axis.set_xlabel("Token before (−) or after (+) the cue", color=SOFT)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in (GOLD, GRAY)]
    figure.legend(handles, ["Hidden word", "Control words"], loc="upper left", bbox_to_anchor=(0.06, 1.04), ncol=2,
                  frameon=False, fontsize=9, labelcolor=INK, columnspacing=1.8, handlelength=1.1, handleheight=1.0)
    figure.tight_layout(w_pad=2, h_pad=2)
    for ending in ("png", "pdf"):
        figure.savefig(os.path.join(FIGURES, f"Figure 3 (draft v11).{ending}"), dpi=300, bbox_inches="tight",
                       pad_inches=0.05)


if __name__ == "__main__":
    main()

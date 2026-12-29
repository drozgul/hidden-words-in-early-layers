"""Paper 1, run 5.14: the figures of the exchange (Portugal becomes Spain).

Figure 6    the answer after the exchange, by the strength of the exchange (dose)
Figure S8   the exchange layer by layer: in one layer only, and from every layer on

Run it with:  <python> -I scripts/p1_run514_figures.py ["<analysis file>" "<output folder>"]
Reads         figures/p1-run514-analysis.json
Writes        figures/Figure 6 (draft v12).png/.pdf and figures/Figure S8 (draft v2).png/.pdf
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P1, "figures", "p1-run514-analysis.json")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(P1, "figures")
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
VIOLET, LIGHT, PINK, GRAY = "#7a4fc4", "#b49ae0", "#d6498f", "#6f757b"
DOSES = ("0.5", "1.0", "2.0", "4.0")
BLOCKS = (("a", "sensory layers", "Exchange in all sensory layers"),
          ("b", "first third", "Exchange in the first third of the layers"))
GROUPS = {"7B": ((0, 21, "#8b95ab", "sensory layers"),), "13B": ((0, 24, "#8b95ab", "sensory layers"),)}
THIRD = {"7B": 10, "13B": 12}
plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
                     "pdf.fonttype": 42})


def dress(axis, title: str) -> None:
    """Title, scale in percent and a quiet grid."""
    axis.set_title(title, loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=8)
    axis.set_ylim(-2, 102)
    axis.set_yticks(range(0, 101, 25))
    axis.set_yticklabels([f"{v}%" for v in range(0, 101, 25)])
    axis.grid(axis="y", color=GRID, lw=.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0, colors=SOFT)
    for side in axis.spines.values():
        side.set_visible(False)


def line(axis, x, rows, color, style, label, marker="o", band=True) -> None:
    """One curve with its 95% intervals."""
    mean, low, high = zip(*rows)
    if band:
        axis.fill_between(x, low, high, color=color, alpha=.13, lw=0, zorder=2)
    axis.plot(x, mean, color=color, ls=style, lw=2, marker=marker, ms=5, mec="white", mew=.9,
              label=label, zorder=4, solid_capstyle="round")


def save(figure, name: str) -> None:
    for ending in ("png", "pdf"):
        figure.savefig(os.path.join(OUT, f"{name}.{ending}"), dpi=260, bbox_inches="tight",
                       pad_inches=.03, facecolor="white")
    plt.close(figure)


def by_dose(data: dict) -> None:
    """Figure 6."""
    figure, axes = plt.subplots(len(data), 2, figsize=(7.2, .55 + 2.55 * len(data)), sharey=True,
                                squeeze=False)
    zero = [0, 0, 0]
    x = range(5)
    for row, (model, result) in zip(axes, data.items()):
        part = result["part 3"]
        for axis, (letter, block, title) in zip(row, BLOCKS):
            table = [part[f"{block} | dose {d}"] for d in DOSES]
            dress(axis, f"{title} ({model})")
            line(axis, x, [zero] + [t["exchange"]["partner"] for t in table], VIOLET, "-",
                 "Partner’s answer after the exchange")
            line(axis, x, [zero] + [t["without"]["partner"] for t in table], LIGHT, (0, (4, 2)),
                 "The same without the directions of the answers", marker="s", band=False)
            line(axis, x, [zero] + [t["control"]["partner"] for t in table], GRAY, (0, (1, 1.4)),
                 "Partner’s answer after the control move", marker="", band=False)
            line(axis, x, [zero] + [t["exchange"]["lost_second"] for t in table], PINK, (0, (6, 2)),
                 "Answer lost although the question does not need the hidden word", marker="D")
            chosen = part[f"dose {letter}"]["chosen"]
            place = 1 + DOSES.index(str(float(chosen)))
            axis.axvspan(place - .32, place + .32, color="#f3f3f3", lw=0, zorder=0)
            axis.set_xlim(-.4, 4.4)
            axis.set_xticks(list(x))
            axis.set_xticklabels(["0", "0.5", "1", "2", "4"])
            axis.set_xlabel("Strength of the exchange (dose)", color=SOFT)
        row[0].set_ylabel("Prompts", color=SOFT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.tight_layout(w_pad=2, h_pad=1.6)
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(.05, .995), ncol=2, frameon=False,
                  fontsize=8.6, labelcolor=INK, columnspacing=1.6, handlelength=2.9)
    save(figure, "Figure 6 (draft v12)")


def by_layer(data: dict) -> None:
    """Figure S8."""
    figure, axes = plt.subplots(len(data), 2, figsize=(7.2, .55 + 2.55 * len(data)), sharey=True,
                                squeeze=False)
    views = (("one layer", "Exchange in one layer only"),
             ("from this layer on", "Exchange from this layer on"))
    for row, (model, result) in zip(axes, data.items()):
        curves = result["part 3"]["layer by layer"]
        for axis, (view, title) in zip(row, views):
            dress(axis, f"{title} ({model})")
            for dose, color, style, name in (("2.0", VIOLET, "-", "Partner’s answer, dose 2"),
                                             ("1.0", LIGHT, "-", "Partner’s answer, dose 1")):
                rows = curves[f"{view} | dose {dose}"]
                line(axis, [r["layer"] for r in rows], [r["partner"] for r in rows], color, style, name,
                     marker="")
            rows = curves[f"{view} | dose 2.0"]
            line(axis, [r["layer"] for r in rows], [r["control"] for r in rows], GRAY, (0, (1, 1.4)),
                 "Control move, dose 2", marker="", band=False)
            last = max(r["layer"] for r in curves["one layer | dose 1.0"])
            axis.add_patch(Rectangle((-.5, -2), THIRD[model] + 1, 104, color="#f3f3f3", lw=0, zorder=0))
            axis.text(THIRD[model] / 2, 97, "first third", ha="center", va="center", color=SOFT, fontsize=7.8)
            axis.set_xlim(-.6, last + .6)
            axis.set_xlabel("Layer" if view == "one layer" else "First layer of the exchange (to the end of "
                            "the sensory layers)", color=SOFT)
        row[0].set_ylabel("Prompts", color=SOFT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    figure.tight_layout(w_pad=2, h_pad=1.6)
    figure.legend(handles, labels, loc="lower left", bbox_to_anchor=(.05, .995), ncol=3, frameon=False,
                  fontsize=8.8, labelcolor=INK, columnspacing=1.8, handlelength=2.6)
    save(figure, "Figure S8 (draft v2)")


if __name__ == "__main__":
    results = json.load(open(SOURCE, encoding="utf8"))
    by_dose(results)
    by_layer(results)
    print("figures for", ", ".join(results), "in", OUT)

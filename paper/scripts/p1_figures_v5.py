"""
Paper 1, figures of manuscript version 5. New: Figure 3, where in the prompt the hidden word appears (data: figures/p1-position-curve.json). The others are the figures of version 4 with their new numbers: 1 -> 1, 2 -> 2, 3 -> 4, 4 -> 5.
Run it with:  <python> -I scripts/p1_figures_v5.py       Writes figures/Figure 1 ... 5 (draft v5).png and .pdf
"""
import json, os, shutil
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); F = lambda n, v, e: os.path.join(P1, "figures", f"Figure {n} (draft v{v}).{e}"); D = json.load(open(os.path.join(P1, "figures", "p1-position-curve.json")))
INK, SOFT, GRID, GOLD, GRAY = "#191919", "#666666", "#e4e4e4", "#eda100", "#9aa0a6"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})
S = [-8, -7, -6, -5, -4, -3, -2, -1, "name", 1, 2, 3]; XP = [0, 1, 2, 3, 4, 5, 6, 7, 8.35, 9.7, 10.7, 11.7]      # a little more room around the name
fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
for a, m in zip(ax, ("7B", "13B")):
    R = {r["position"]: r for r in D[m]["rows"]}; a.add_patch(Rectangle((7.85, 0), 1, 103, color="#f3f3f3", lw=0, zorder=0))
    for i, p in zip(XP, S):
        if p not in R: continue
        for key, dx, w, c in (("hidden", -.17, .46, GOLD), ("control", .24, .26, GRAY)):
            v, lo, hi = R[p][key]; a.bar(i + dx, v, w, color=c, zorder=3)
            if hi - lo > .05: a.plot([i + dx] * 2, [lo, hi], color=INK, lw=.8, zorder=4)
        if p == "name" or (isinstance(p, int) and p > 0): a.annotate(f"{R[p]['hidden'][0]:.0f}%", (i - .17, R[p]["hidden"][2]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    b = [R[p]["hidden"][0] for p in S[:8]]; a.annotate(f"{min(b):.0f}% to {max(b):.0f}%", (3.5, max(R[p]["hidden"][2] for p in S[:8]) + 4), ha="center", fontsize=8.5, color=INK)
    a.set_title(f"OLMo-2-{m} (n = {D[m]['n']})", loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=8); a.set_xlim(-.6, 12.3); a.set_ylim(0, 103); a.set_yticks(range(0, 101, 25)); a.set_yticklabels([f"{v}%" for v in range(0, 101, 25)]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.set_xticks([i for i, p in zip(XP, S) if p in R]); a.set_xticklabels([p if p == "name" else f"+{p}" if p > 0 else f"−{-p}" for p in S if p in R]); a.tick_params(length=0, colors=SOFT); a.set_xlabel("Token before (−) or after (+) the name", color=SOFT); [s.set_visible(False) for s in a.spines.values()]
    for t in a.get_xticklabels():
        if t.get_text() == "name": t.set_color(INK); t.set_fontweight("bold")
ax[0].set_ylabel("Prompts that show the word", color=SOFT); h = [Rectangle((0, 0), 1, 1, color=c) for c in (GOLD, GRAY)]; fig.legend(h, ["Hidden word (the Sun)", "Control words"], loc="upper left", bbox_to_anchor=(.06, 1.07), ncol=2, frameon=False, fontsize=9, labelcolor=INK, columnspacing=1.8, handlelength=1.1, handleheight=1.0); fig.tight_layout(w_pad=2)
for e in ("png", "pdf"): fig.savefig(F(3, 5, e), dpi=220, bbox_inches="tight", facecolor="white")
for new, old in ((1, 1), (2, 2), (4, 3), (5, 4)):
    for e in ("png", "pdf"): shutil.copyfile(F(old, 4, e), F(new, 5, e))
print("largest single token before the name:", {m: max(r["hidden"][0] for r in D[m]["rows"] if r["position"] != "name" and r["position"] < 0) for m in D}, "| n after the name:", {m: [r["n"] for r in D[m]["rows"] if r["position"] != "name" and r["position"] > 0] for m in D})

"""
Paper 1, figure 2 (draft): of the words that are called up at the cue, how many arrive at the last word? Hidden word, its moons, all other called-up words.
Raw reading of run 5.9 (OLMo-2-7B-Instruct), sentences in which the hidden word and at least one moon are called up. Bars with 95% intervals (bootstrap over topics).
Run it with:  <python> -I scripts/p1_figure2.py "<folder with the converted reading of run 5.9>"      Writes: figures/Figure 2 (draft).png/.pdf, figures/p1-figure2.json
"""
import importlib.util, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("an", os.path.join(HERE, "scripts", "p1_run510_analyze.py")); an = importlib.util.module_from_spec(sp); sp.loader.exec_module(an)
rows = an.facts_table(dict(np.load(os.path.join(sys.argv[1], "p1-run510-7B.npz"))), an.load_items(os.path.join(HERE, "data", "p1-run510-all.json"))); R = {}
for c, lab in ((an.OWN, "needed"), (an.TWIN, "not needed")):
    S = [d for d in rows if d[c]["up"] and any(d[c]["m_up"]) and d[c]["rivals"]]; t = [d["topic"] for d in S]
    R[lab] = dict(n=len(S), word=an.interval([d[c]["arr"] for d in S], t, 95), moons=an.interval([np.mean([a for u, a in zip(d[c]["m_up"], d[c]["m_arr"]) if u]) for d in S], t, 95), others=an.interval([np.mean(d[c]["rivals"]) for d in S], t, 95), words_per_sentence=round(float(np.mean([len(d[c]["rivals"]) for d in S])), 1))
json.dump(R, open(os.path.join(HERE, "figures", "p1-figure2.json"), "w"), indent=1); print(json.dumps(R))
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(5.2, 2.9)); K = (("word", "The hidden word"), ("moons", "Its moons"), ("others", "Other called-up words")); w = .26
for s, (lab, col, name) in enumerate((("needed", "#257de0", "The question needs the word"), ("not needed", "#f47230", "The question does not need it"))):
    for i, (k, _) in enumerate(K):
        m, lo, hi = R[lab][k]; x = i + (s - .5) * (w + .03); ax.bar(x, m, w, color=col, lw=0, label=name if i == 0 else None, zorder=2); ax.plot([x, x], [lo, hi], color=INK, lw=1, zorder=3, solid_capstyle="butt")
        ax.annotate(f"{m:.0f}%", (x, hi), xytext=(0, 4), textcoords="offset points", ha="center", color=INK, fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in K], color=INK); ax.set_ylim(0, 108); ax.set_yticks(range(0, 101, 25)); ax.set_yticklabels([f"{v}%" for v in range(0, 101, 25)]); ax.grid(axis="y", color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0, colors=SOFT); ax.tick_params(axis="x", colors=INK)
ax.set_ylabel("Called-up words that arrive\nat the last word", color=SOFT)
for p in ax.spines.values(): p.set_visible(False)
fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.13, 1.07), ncol=2, frameon=False, fontsize=9, labelcolor=INK, handlelength=1.1, columnspacing=1.8); fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(os.path.join(HERE, "figures", f"Figure 2 (draft).{e}"), dpi=220, bbox_inches="tight", facecolor="white")

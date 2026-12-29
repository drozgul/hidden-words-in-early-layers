"""
Paper 1, figures of manuscript version 6 (27 Dec 2026), after the discussion with the reviewers Fable and Sonnet. One color = one meaning: gold = the hidden word (Sun), blue = planets, green = the answer, gray = control words, violet and pink = the two questions.
  1  the example (planets at "of" and "co" now with their names)      2  first layer, cumulative      3  position in the prompt (as in version 5)
  4  influence of the question, layer by layer, with 95% CIs          5  the hidden word and its planets: what is shown first; is the word shown when a planet is shown? (new; the curves of the old Figure 4 are no longer in the main text)
Run it with:  <python> -I scripts/p1_figures_v6.py [1 2 3 4 5]       Writes figures/Figure 1 ... 5 (draft v6).png and .pdf
"""
import importlib.util, json, os, shutil, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FG = os.path.join(P1, "figures"); J = lambda n: json.load(open(os.path.join(FG, f"{n}.json"))); WANT = sys.argv[1:] or list("12345")
def load(n): s = importlib.util.spec_from_file_location(n, os.path.join(P1, "scripts", n + ".py")); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
V4 = load("p1_figures_v4"); INK, SOFT, GRID, BLUE, GOLD, GREEN, GRAY, VIOLET, PINK = "#191919", "#666666", "#e4e4e4", "#257de0", "#eda100", "#00b894", "#9aa0a6", "#7a4fc4", "#d6498f"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})
def save(fig, n):
    for e in ("png", "pdf"): fig.savefig(os.path.join(FG, f"Figure {n} (draft v6).{e}"), dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

if "1" in WANT:                                                            # the program of version 4 with two more names
    s = open(os.path.join(P1, "scripts", "p1_figure1_v4.py"), encoding="utf8").read(); a = "for s in ax.spines.values(): s.set_visible(False)"; assert s.count(a) == 1 and s.count("Figure 1 (draft v4)") >= 1
    s = s.replace(a, 'io = tok.index("of"); ic = tok.index("co"); ax.annotate("Italy", (18, y[io]), xytext=(15.6, y[io] - .95), color=INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.8, shrinkB=4)); ax.annotate("Brazil, Cristiano", (13.5, y[ic]), xytext=(9.0, y[ic] + 1.0), color=INK, fontsize=9, ha="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.8, shrinkB=4))\n' + a).replace('save(fig, "Figure 1 (draft v4)")', 'save(fig, "Figure 1 (draft v6)")'); exec(compile(s, os.path.join(P1, "scripts", "p1_figure1_v4.py"), "exec"), {"__name__": "x", "__file__": os.path.join(P1, "scripts", "p1_figure1_v4.py")})
if "2" in WANT:
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for a, m in zip(ax, ("7B", "13B")):
        n, C, last = V4.curves(m); x = np.arange(n - 1); a.axvspan(0, round(n / 3) - 1, color="#f3f3f3", lw=0, zorder=0); e = round(n / 3) - 1
        for y, c, ls, lab, up in ((C[:, 0], BLUE, "-", "Hidden word or a planet", 6), (C[:, 1], GOLD, "-", "Hidden word itself, any token", -13), (last, GOLD, (0, (1, 1.3)), "Hidden word itself, last token", 6), (C[:, 2], SOFT, (0, (4, 3)), "Control words or their planets", 6)):
            a.plot(x, y, color=c, lw=2, ls=ls, label=lab, solid_capstyle="round")
            for q in (e, n // 2 - 1):
                if c == GOLD and ls != "-" and q == e: continue
                a.plot(q, y[q], "o", ms=5.6, color=c, mec="white", mew=1.1, zorder=5); right = c == GOLD and ls != "-" and y[q] > 5; a.annotate(f"{y[q]:.0f}%", (q, y[q]), xytext=(8, -9) if right else (13, -11) if c == GOLD and q == e else (0, up), textcoords="offset points", ha="left" if right else "center", color=INK, fontsize=8.3)
        V4.dress(a, n - 2, f"OLMo-2-{m}"); a.set_xticks(range(0, n - 1, 5 if n < 35 else 10)); a.set_xlabel("Layers read so far (from layer 0)", color=SOFT)
    ax[0].set_ylabel("Prompts", color=SOFT); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.06, 1.12), ncol=2, frameon=False, fontsize=8.8, labelcolor=INK, columnspacing=1.8, handlelength=2.6); fig.tight_layout(w_pad=2); save(fig, 2)
if "3" in WANT:
    for e in ("png", "pdf"): shutil.copyfile(os.path.join(FG, f"Figure 3 (draft v5).{e}"), os.path.join(FG, f"Figure 3 (draft v6).{e}"))
if "4" in WANT:
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.3), sharey=True); store = {}
    for r, m in enumerate(("7B", "13B")):
        z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); off, P = z["offsets"], z["place"]; it = {x["name"]: x for x in V4.items}; row = {(str(a_), int(b_)): i for i, (a_, b_) in enumerate(zip(z["name"], z["cond"]))}; k = [n_ for (n_, c_), i in row.items() if c_ == 0 and z["ok"][i] == 1]; T = np.array([it[n_]["family"] for n_ in k]); U = np.unique(T); q = np.random.default_rng([510, 6]).integers(0, len(U), (10000, len(U))); Wt = np.stack([(q == j).sum(1) for j in range(len(U))], 1).astype(float); N = int(z["n_layers"])
        F = json.load(open(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}-tests.json")))["main"]["by layer"]
        for a, at, t, key in ((ax[r][0], "name", "At the name", "cue_by_layer"), (ax[r][1], "last", "At the last token", "last_by_layer")):
            a.axvspan(0, round(N / 3) - 1, color="#f3f3f3", lw=0, zorder=0)
            for c, col, lab, kk in ((0, VIOLET, "The question needs the hidden word", "needed"), (1, PINK, "The question does not need it", "not needed")):
                v = np.array([(P[off[i]:off[i + 1]][it[n_]["cue_tokens"][c]] <= 10).any(0) if at == "name" else P[off[i + 1] - 1] <= 10 for n_ in k for i in [row[(n_, c)]]], float); s_ = np.stack([v[T == u].sum(0) for u in U]); c_ = np.array([(T == u).sum() for u in U]); b = 100 * (Wt @ s_) / (Wt @ c_)[:, None]; y = 100 * v.mean(0); assert np.allclose(y, F[f"{key}, {kk}"], atol=.06); lo, hi = np.percentile(b, [2.5, 97.5], axis=0); a.fill_between(range(N - 1), lo, hi, color=col, alpha=.14, lw=0); a.plot(range(N - 1), y, color=col, lw=2, ls="-" if c == 0 else (0, (4, 1.6)), label=lab, solid_capstyle="round")
            V4.dress(a, N - 2, f"{t} (OLMo-2-{m})"); a.set_xticks(range(0, N - 1, 5 if N < 35 else 10)); a.set_xlabel("Layer", color=SOFT)
        ax[r][0].set_ylabel("Prompts that show\nthe hidden word", color=SOFT)
    fig.legend(*ax[0][0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.08, 1.035), ncol=2, frameon=False, fontsize=9, labelcolor=INK, columnspacing=2, handlelength=2.6); fig.tight_layout(w_pad=2, h_pad=1.6); save(fig, 4)
if "5" in WANT:
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1])); a = ax[0]
    for i, (m, lab) in enumerate((("7B", "7B"), ("13B", "13B"))):
        o = J(f"p1-review-checks-2-{m}"); n, d = o["n"], o["order, all tokens"]; x = 0
        for v, c, t in ((d["planet first"] + d["planet only"], BLUE, "white"), (d["same layer"], "#8f9e6e", "white"), (d["hidden word first"] + d["hidden word only"], GOLD, INK), (d["neither"], "#dcdfe2", INK)):
            w = 100 * v / n; a.barh(1 - i, w - .5, left=x + .25, height=.52, color=c, lw=0); a.text(x + w / 2, 1 - i, f"{w:.0f}%", ha="center", va="center", color=t, fontsize=9, fontweight="bold"); x += w
        a.text(0, 1 - i + .36, f"OLMo-2-{lab} (n = {n})", color=INK, fontsize=9, ha="left", va="bottom")
    a.set_xlim(0, 100); a.set_ylim(-.45, 1.75); a.set_xticks([0, 25, 50, 75, 100]); a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"]); a.set_yticks([]); a.tick_params(length=0, colors=SOFT); a.set_xlabel("Prompts", color=SOFT); [s.set_visible(False) for s in a.spines.values()]; a.set_title("A  What is shown first", loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=30)
    h = [Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, "#8f9e6e", GOLD, "#dcdfe2")]; a.legend(h, ["A planet", "Both in the same layer", "The hidden word (Sun)", "Neither"], loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2, frameon=False, fontsize=8.4, labelcolor=INK, columnspacing=1.2, handlelength=1.0, handleheight=1.0, borderpad=0)
    b = ax[1]; xs = 0; tick, lab = [], []
    for m in ("7B", "13B"):
        o = J(f"p1-review-checks-3-{m}")
        for key, l in (("planet shown when the word itself is shown", "word\nshown"), ("planet shown when the word itself is not shown", "word not\nshown")):
            for who, dx, c in (("hidden word", -.2, GOLD), ("control words", .2, GRAY)): v, lo, hi = o[who][key]; b.bar(xs + dx, v, .37, color=c, zorder=3); b.plot([xs + dx] * 2, [lo, hi], color=INK, lw=.8, zorder=4); b.annotate(f"{v:.0f}%", (xs + dx, hi), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.2, color=INK)
            tick.append(xs); lab.append(l); xs += 1
        b.text(xs - 1.5, -31, f"OLMo-2-{m}", ha="center", va="top", color=INK, fontsize=9); xs += .35
    b.set_ylim(0, 104); b.set_yticks(range(0, 101, 25)); b.set_yticklabels([f"{v}%" for v in range(0, 101, 25)]); b.grid(axis="y", color=GRID, lw=.8); b.set_axisbelow(True); b.set_xticks(tick); b.set_xticklabels(lab, fontsize=8.2); b.tick_params(length=0, colors=SOFT); [s.set_visible(False) for s in b.spines.values()]; b.set_ylabel("One of its planets is shown", color=SOFT); b.set_title("B  Is a planet shown with its word?", loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=30)
    b.legend([Rectangle((0, 0), 1, 1, color=c) for c in (GOLD, GRAY)], ["Hidden word (Sun)", "Control words"], loc="lower left", bbox_to_anchor=(-.02, 1.0), ncol=2, frameon=False, fontsize=8.4, labelcolor=INK, columnspacing=1.2, handlelength=1.0, handleheight=1.0, borderpad=0); fig.tight_layout(w_pad=2.4); save(fig, 5)
print("figures written:", " ".join(WANT))

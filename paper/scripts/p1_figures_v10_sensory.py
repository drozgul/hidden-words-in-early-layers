"""
Paper 1, figures 1 to 4 of version 6.35 (28 Dec 2026): sensory, workspace and motor layers (run 5.12) instead of "first third" (decision of the author).
  1  the example (13B model; program p1_figure1_13b.py, other background)      2  hidden word at the cue and at the last token, layers read so far (new: at the cue; without planets)
  3  tokens before the cue, at the cue and after it, sensory layers            4  influence of the question, every layer, with 95% CIs
  6  the hidden word and its planets, sensory layers (figure 5, Red Sox, stays as it is)
Data: figures/p1-sensory-numbers.json (3), run 5.10 (2, 4), figures/p1-figure1-13b.json.     Run it with:  <python> -I scripts/p1_figures_v10_sensory.py [1 2 3 4 6]       Writes figures/Figure 1 ... 6 (draft v10).png and .pdf
"""
import json, os, re, sys, types
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FG = os.path.join(P1, "figures"); WANT = sys.argv[1:] or list("12346"); J = lambda n: json.load(open(os.path.join(FG, f"{n}.json"), encoding="utf8")); LG, SN = J("p1-layer-groups"), J("p1-sensory-numbers"); INK, SOFT, GRID, GOLD, GRAY, VIOLET, PINK = "#191919", "#666666", "#e4e4e4", "#eda100", "#9aa0a6", "#7a4fc4", "#d6498f"; BAR = (("sensory", "#8b95ab", "sensory (early) layers"), ("workspace", "#1fa58c", "workspace"), ("motor", "#a06bd8", "motor")); plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42})
def save(fig, n):
    for e in ("png", "pdf"): fig.savefig(os.path.join(FG, f"Figure {n} (draft v10).{e}"), dpi=260, bbox_inches="tight", pad_inches=.03, facecolor="white")
    plt.close(fig)
def bands(a, m, last, y, h, size=7.4, names=("sensory (early) layers", "workspace", "motor")):
    """gray field for the sensory layers and three colored bars above the picture; y and h in units of the axis"""
    a.axvspan(-.5, LG[m]["sensory"][1] + .5, color="#f3f3f3", lw=0, zorder=0)
    for (g, c, _), t in zip(BAR, names): lo, hi = LG[m][g][0] - .5, min(LG[m][g][1], last) + .5; a.add_patch(Rectangle((lo + .06, y), hi - lo - .12, h, color=c, lw=0, clip_on=False, zorder=6)); a.text((lo + hi) / 2, y + h * 1.35, t, ha="center", va="bottom", color=SOFT, fontsize=size, clip_on=False)
def dress(a, n, title, pad):
    a.set_title(title, loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=pad); a.set_xlim(-.5, n - 1.5); a.set_ylim(0, 102); a.set_yticks(range(0, 101, 25)); a.set_yticklabels([f"{v}%" for v in range(0, 101, 25)]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0, colors=SOFT); a.set_xticks(range(0, n - 1, 5 if n < 35 else 10)); [s.set_visible(False) for s in a.spines.values()]
if "1" in WANT:
    s = open(os.path.join(P1, "scripts", "p1_figure1_13b.py"), encoding="utf8").read()
    for a_, b_ in (('ax.axvspan(-.5, 12.5, color="#f3f3f3", lw=0, zorder=0); ax.text(6, y[s0] + .75, "first third of the layers", ha="center", va="bottom", color=SOFT, fontsize=7.6)', 'BANDS(ax, "13B", 38, y[s0] + .72, .2, 7.6)'), ('"figures", f"Figure 1 (draft v9)', '"figures", f"Figure 1 (draft v10)'), ('ax.set_ylim(-.65, y[s0] + .7)', 'ax.set_ylim(-.65, y[s0] + .62)'), ("bbox_to_anchor=(.5, .925)", "bbox_to_anchor=(.5, .945)"), ('ha="left", bbox=dict(fc="white", ec="none", pad=.8), **T)', 'ha="left", **T)')): assert s.count(a_) == 1, (s.count(a_), a_[:60]); s = s.replace(a_, b_)
    exec(compile(s, "f1", "exec"), {"__name__": "x", "__file__": os.path.join(P1, "scripts", "p1_figure1_13b.py"), "BANDS": bands})
if "2" in WANT or "4" in WANT:
    an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); IT = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; from tokenizers import Tokenizer; tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); D = {}
    for m in ("7B", "13B"): z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); D[m] = {k: z[k] for k in ("name", "cond", "ok", "offsets", "top", "place", "token_ids", "forms", "n_layers")}
if "2" in WANT:
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True); store = {}
    for a, m in zip(ax, ("7B", "13B")):
        z = D[m]; n = int(z["n_layers"]); W = z["forms"].astype(str); num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); off = z["offsets"]; I = [i for i in np.flatnonzero((z["cond"] == 0) & (z["ok"] == 1))]; nm = z["name"].astype(str); H = np.array([num[an.plain(IT[nm[i]]["hidden"])] for i in I]); T = np.array([IT[nm[i]]["family"] for i in I]); cu, la, co = [], [], []
        for j, i in enumerate(I):
            x = IT[nm[i]]; q = off[i] + np.array(x["cue_tokens"][0]); cu.append(np.maximum.accumulate((z["place"][q] <= 10).any(0))); la.append(np.maximum.accumulate(z["place"][off[i + 1] - 1] <= 10)); low = re.findall("[a-z]+", x["sentences"][0].lower()); no = {num[v] for w in low for v in (w, w + "s", w.rstrip("s")) if v in num}; st = {w[:4] for w in (tk.decode([int(t)]).strip().lower() for t in z["token_ids"][off[i]:off[i + 1]]) if w.isalpha() and w in num}; L = z["top"][q][:, :, :10]; c = H[(T == T[j]) & (H != H[j])]
            if len(c): U = {int(k): np.zeros(n - 1) if int(k) in no or W[k][:4] in st else np.maximum.accumulate((L == k).any((0, 2))) for k in set(c.tolist())}; co.append(np.mean([U[int(k)] for k in c], 0))
        C = {k: 100 * np.mean(v, 0) for k, v in (("cue", cu), ("last", la), ("control", co))}; e1, e2 = round(n / 3) - 1, LG[m]["sensory"][1]; S = SN[m]; assert np.allclose([C["cue"][e1], C["cue"][e2], C["control"][e1], C["control"][e2], C["last"][e2]], [S["first third | cue"]["itself"]["hidden"][0], S["sensory | cue"]["itself"]["hidden"][0], S["first third | cue"]["itself"]["control"][0], S["sensory | cue"]["itself"]["control"][0], S["sensory | last token"]["itself"]["hidden"][0]], atol=.06), m; store[m] = {k: v.round(1).tolist() for k, v in C.items()}; dress(a, n, f"OLMo-2-{m} (n = {len(I)})", 21); bands(a, m, n - 2, 103.5, 2.2)
        for k, c, ls, lab in (("cue", GOLD, "-", "Hidden word at the cue"), ("last", GOLD, (0, (1, 1.3)), "Hidden word at the last token"), ("control", SOFT, (0, (4, 3)), "Control words at the cue")): a.plot(range(n - 1), C[k], color=c, lw=2.2, ls=ls, label=lab, solid_capstyle="round", zorder=3)
        for k, e, dx, dy, ha in (("cue", e1, 7, -10, "left"), ("cue", e2, 0, 6, "center"), ("last", e2, 8, -9, "left"), ("control", e2, 0, 6, "center")): c = SOFT if k == "control" else GOLD; a.plot(e, C[k][e], "o", ms=5.6, color=c, mec="white", mew=1.1, zorder=5); a.annotate(f"{C[k][e]:.0f}%", (e, C[k][e]), xytext=(dx, dy), textcoords="offset points", ha=ha, color=INK, fontsize=8.4, zorder=7)
        a.set_xlabel("Layers read so far (from layer 0)", color=SOFT)
    ax[0].set_ylabel("Prompts that show the word", color=SOFT); fig.legend(*ax[0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.06, 1.075), ncol=3, frameon=False, fontsize=8.8, labelcolor=INK, columnspacing=1.8, handlelength=2.6); fig.tight_layout(w_pad=2); save(fig, 2); json.dump(store, open(os.path.join(FG, "p1-figure2-v10.json"), "w"))
if "3" in WANT:
    S = [-8, -7, -6, -5, -4, -3, -2, -1, "cue", 1, 2, 3]; XP = [0, 1, 2, 3, 4, 5, 6, 7, 8.35, 9.7, 10.7, 11.7]; fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for a, m in zip(ax, ("7B", "13B")):
        R = {r["position"]: r for r in SN[m]["sensory | positions"]}; a.add_patch(Rectangle((7.85, 0), 1, 103, color="#f3f3f3", lw=0, zorder=0))
        for i, p in zip(XP, S):
            if p not in R: continue
            for key, dx, w, c in (("hidden", -.17, .46, GOLD), ("control", .24, .26, GRAY)):
                v, lo, hi = R[p][key]; a.bar(i + dx, v, w, color=c, zorder=3)
                if hi - lo > .05: a.plot([i + dx] * 2, [lo, hi], color=INK, lw=.8, zorder=4)
            if p == "cue" or p > 0: a.annotate(f"{R[p]['hidden'][0]:.0f}%", (i - .17, R[p]["hidden"][2]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
        b = [R[p]["hidden"][0] for p in S[:8]]; a.annotate(f"{int(min(b) + .5)}% to {int(max(b) + .5)}%", (3.5, max(R[p]["hidden"][2] for p in S[:8]) + 4), ha="center", fontsize=8.5, color=INK); a.set_title(f"OLMo-2-{m} (n = {SN[m]['n']})", loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=8); a.set_xlim(-.6, 12.3); a.set_ylim(0, 103); a.set_yticks(range(0, 101, 25)); a.set_yticklabels([f"{v}%" for v in range(0, 101, 25)]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.set_xticks([i for i, p in zip(XP, S) if p in R]); a.set_xticklabels([p if p == "cue" else f"+{p}" if p > 0 else f"−{-p}" for p in S if p in R]); a.tick_params(length=0, colors=SOFT); a.set_xlabel("Token before (−) or after (+) the cue", color=SOFT); [s.set_visible(False) for s in a.spines.values()]
        for t in a.get_xticklabels():
            if t.get_text() == "cue": t.set_color(INK); t.set_fontweight("bold")
    ax[0].set_ylabel("Prompts that show the word", color=SOFT); h = [Rectangle((0, 0), 1, 1, color=c) for c in (GOLD, GRAY)]; fig.legend(h, ["Hidden word (the Sun)", "Control words"], loc="upper left", bbox_to_anchor=(.06, 1.07), ncol=2, frameon=False, fontsize=9, labelcolor=INK, columnspacing=1.8, handlelength=1.1, handleheight=1.0); fig.tight_layout(w_pad=2); save(fig, 3)
if "4" in WANT:
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey=True)
    for r, m in enumerate(("7B", "13B")):
        z = D[m]; off, P, nm = z["offsets"], z["place"], z["name"].astype(str); row = {(a_, int(b_)): i for i, (a_, b_) in enumerate(zip(nm, z["cond"]))}; k = [n_ for (n_, c_), i in row.items() if c_ == 0 and z["ok"][i] == 1]; T = np.array([IT[n_]["family"] for n_ in k]); U = np.unique(T); q = np.random.default_rng([510, 6]).integers(0, len(U), (10000, len(U))); Wt = np.stack([(q == j).sum(1) for j in range(len(U))], 1).astype(float); N = int(z["n_layers"]); F = json.load(open(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}-tests.json")))["main"]["by layer"]
        for a, at, t, key in ((ax[r][0], "cue", "At the cue", "cue_by_layer"), (ax[r][1], "last", "At the last token", "last_by_layer")):
            dress(a, N, f"{t} (OLMo-2-{m})", 21); bands(a, m, N - 2, 103.5, 2.2)
            for c, col, lab, kk in ((0, VIOLET, "The question needs the hidden word", "needed"), (1, PINK, "The question does not need it", "not needed")): v = np.array([(P[off[i]:off[i + 1]][IT[n_]["cue_tokens"][c]] <= 10).any(0) if at == "cue" else P[off[i + 1] - 1] <= 10 for n_ in k for i in [row[(n_, c)]]], float); s_ = np.stack([v[T == u].sum(0) for u in U]); c_ = np.array([(T == u).sum() for u in U]); b = 100 * (Wt @ s_) / (Wt @ c_)[:, None]; y = 100 * v.mean(0); assert np.allclose(y, F[f"{key}, {kk}"], atol=.06); lo, hi = np.percentile(b, [2.5, 97.5], axis=0); a.fill_between(range(N - 1), lo, hi, color=col, alpha=.14, lw=0); a.plot(range(N - 1), y, color=col, lw=2, ls="-" if c == 0 else (0, (4, 1.6)), label=lab, solid_capstyle="round")
            g = J("p1-after-review")[m]["single layers, cue" if at == "cue" else "single layers, last token"]; assert np.allclose(g["hidden"], F[f"{key}, needed"], atol=.06); a.plot(range(N - 1), g["control"], color=SOFT, lw=1.5, ls=(0, (1, 1.2)), label="Control words (first question)")
            a.set_xlabel("Layer", color=SOFT)
        ax[r][0].set_ylabel("Prompts that show\nthe word", color=SOFT)
    fig.legend(*ax[0][0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.08, 1.035), ncol=3, frameon=False, fontsize=8.8, labelcolor=INK, columnspacing=1.6, handlelength=2.4); fig.tight_layout(w_pad=2, h_pad=1.8); save(fig, "4b")
if "6" in WANT:                                                            # the drawing of version 6 with the data of the sensory layers (p1_sensory_checks.py, parts b and c)
    f = os.path.join(P1, "scripts", "p1_figures_v6.py"); s = open(f, encoding="utf8").read()
    for a_, b_ in (('J(f"p1-review-checks-2-{m}")', 'J(f"p1-sensory-checks-{m}-b")["result"]'), ('J(f"p1-review-checks-3-{m}")', 'J(f"p1-sensory-checks-{m}-c")["result"]'), ('f"Figure {n} (draft v6).{e}"), dpi=220', 'f"Figure 6 (draft v10).{e}"), dpi=260'), ('b.annotate(f"{v:.0f}%", (xs + dx, hi)', 'b.annotate(f"{int(v + .5)}%", (xs + dx, hi)'), ('a.text(x + w / 2, 1 - i, f"{w:.0f}%", ha="center", va="center", color=t, fontsize=9, fontweight="bold")', 'a.text(x + w / 2 if w > 6 else x + w + 1.2, 1 - i, f"{w:.0f}%", ha="center" if w > 6 else "left", va="center", color=t, fontsize=9, fontweight="bold")')): assert s.count(a_) == 1, (s.count(a_), a_); s = s.replace(a_, b_)
    sys.argv = [f, "5"]; exec(compile(s, f, "exec"), {"__name__": "x", "__file__": f})
print("done:", WANT)

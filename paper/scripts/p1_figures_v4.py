"""
Paper 1, figures 2 to 4 of version 4: run 5.10, both models (a model without results is left out). Frozen rules of p1_run510_analyze.py.
  2  found so far, layer by layer    3  after the first planet: hidden word and the planet's other neighbors (figures/p1-planet-then-sun-run510-<model>.json)    4  name and last token, needed and not needed
Run it with:  <python> -I scripts/p1_figures_v4.py       Writes figures/Figure 2, 3 and 4 (draft v4).png and .pdf
"""
import json, os, re, types
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; dec = lambda k: memo.setdefault(k, tk.decode([k])); items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))
INK, SOFT, GRID, BLUE, ORANGE, AQUA, GOLD = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894", "#eda100"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "pdf.fonttype": 42}); MOD = [m for m in ("7B", "13B") if os.path.exists(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}-tests.json"))]


def save(fig, n):
    for e in ("png", "pdf"): fig.savefig(os.path.join(P1, "figures", f"Figure {n} (draft v4).{e}"), dpi=220, bbox_inches="tight", facecolor="white")


def dress(a, xmax, title):
    a.set_title(title, loc="left", fontsize=9.5, color=INK, fontweight="bold", pad=8); a.set_xlim(0, xmax); a.set_ylim(0, 102); a.set_yticks(range(0, 101, 25)); a.set_yticklabels([f"{v}%" for v in range(0, 101, 25)]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.tick_params(length=0, colors=SOFT); [s.set_visible(False) for s in a.spines.values()]


def curves(m):
    """every prompt is read once: first layer in which a word is shown itself, or is among the 10 nearest words of a shown word (the same rules as facts_table of the frozen analysis, own prompt only). Checked against the frozen results."""
    z = {k: v for k, v in np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")).items()}; n = int(z["n_layers"]); forms = [str(f) for f in z["forms"]]; num = {f: i for i, f in enumerate(forms)}; stem = np.array([f[:4] for f in forms]); NN = z["near20"][:, :10]; on = NN[:, 0] >= 0
    row = {(str(q), int(c)): i for i, (q, c) in enumerate(zip(z["name"], z["cond"]))}; R = [x for x in items if (x["name"], 0) in row and z["ok"][row[(x["name"], 0)]] == 1]; H = np.array([num[an.plain(x["hidden"])] for x in R]); t = np.array([x["family"] for x in R]); it, ei, ct, la = (np.full((len(R), n - 1), np.nan) for _ in range(4)); x_ = np.arange(n - 1)
    for i, x in enumerate(R):
        r = row[(x["name"], 0)]; a, b = z["offsets"][r], z["offsets"][r + 1]; L = z["top"][a:b, :, :10]; ban = np.zeros(len(forms), bool); ban[[num[v] for q in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()) for v in (q, q + "s", q.rstrip("s")) if v in num]] = True
        pc = {dec(int(k)).strip().lower() for k in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[H[i]] = False; no = ban | (stem == stem[H[i]]); ctl = [int(H[j]) for j in np.flatnonzero((t == t[i]) & (H != H[i]))]; fs, fe = {}, {}
        for l in range(n - 1):
            w = np.unique(L[:, l]); w = w[w >= 0]; near = np.unique(NN[w[~no[w] & on[w]]]); near = near[near >= 0]; S, P = set(w[~ban[w]].tolist()), set(near[~ban[near]].tolist())
            for k in {int(H[i]), *ctl}:
                if k in S: fs.setdefault(k, l)
                if k in S or k in P: fe.setdefault(k, l)
        it[i], ei[i] = x_ >= fs.get(int(H[i]), 99), x_ >= fe.get(int(H[i]), 99); la[i] = np.maximum.accumulate(z["place"][b - 1] <= 10)
        if ctl: ct[i] = np.mean([x_ >= fe.get(k, 99) for k in ctl], 0)
    C = 100 * np.stack([ei.mean(0), it.mean(0), np.nanmean(ct, 0)], 1); F = json.load(open(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}-tests.json")))["main"]
    for l, w in ((round(n / 3) - 1, "third"), (n // 2 - 1, "half")): assert np.allclose(C[l], [F[f"{w}, either"]["hidden"][0], F[f"{w}, itself"]["hidden"][0], F[f"{w}, either"]["control"][0]], atol=.051), (w, C[l])
    return n, C, 100 * la.mean(0)


if __name__ == "__main__":
    T = {m: json.load(open(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}-tests.json")))["main"] for m in MOD}; k = len(MOD)
    fig, ax = plt.subplots(1, k, figsize=(3.6 * k + (1.6 if k == 1 else 0), 3.0), sharey=True, squeeze=False); store = {}
    for a, m in zip(ax[0], MOD):
        n, C, last = curves(m); store[m] = dict(either=C[:, 0].round(1).tolist(), itself=C[:, 1].round(1).tolist(), control=C[:, 2].round(1).tolist(), last=last.round(1).tolist()); x = np.arange(n - 1); th = round(n / 3) - 1; a.axvspan(0, th, color="#f3f3f3", lw=0, zorder=0)
        for y, c, ls, lab in ((C[:, 0], BLUE, "-", "Hidden word or a planet"), (C[:, 1], AQUA, "-", "Hidden word itself, any token"), (last, ORANGE, "-", "Hidden word itself, last token"), (C[:, 2], SOFT, (0, (4, 3)), "Control words or their planets")): a.plot(x, y, color=c, lw=2, ls=ls, label=lab, solid_capstyle="round"); a.plot(n // 2 - 1, y[n // 2 - 1], "o", ms=6, color=c, mec="white", mew=1.2, zorder=5); a.annotate(f"{y[n // 2 - 1]:.0f}%", (n // 2 - 1, y[n // 2 - 1]), xytext=(0, 6 if c != AQUA else -13) if c != ORANGE or y[n // 2 - 1] < 5 else (7, -10), textcoords="offset points", ha="center" if c != ORANGE or y[n // 2 - 1] < 5 else "left", color=INK, fontsize=8.5)
        dress(a, n - 2, f"OLMo-2-{m}"); a.set_xticks(range(0, n - 1, 5 if n < 35 else 10)); a.set_xlabel("Layers read so far (from layer 0)", color=SOFT)
    ax[0][0].set_ylabel("Prompts", color=SOFT); fig.legend(*ax[0][0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.06, 1.12), ncol=2, frameon=False, fontsize=8.8, labelcolor=INK, columnspacing=1.8); fig.tight_layout(w_pad=2); save(fig, 2); json.dump(store, open(os.path.join(P1, "figures", "p1-figure2-v4.json"), "w"))
    fig, ax = plt.subplots(k, 2, figsize=(7.2, 2.7 * k), sharey=True, squeeze=False)
    for r, m in enumerate(MOD):
        L = T[m]["by layer"]
        for a, w, t in ((ax[r][0], "cue_by_layer", "At the name"), (ax[r][1], "last_by_layer", "At the last token")):
            for c, col, lab in (("needed", BLUE, "The question needs the hidden word"), ("not needed", ORANGE, "The question does not need it")): y = L[f"{w}, {c}"]; a.plot(range(len(y)), y, color=col, lw=2, label=lab, solid_capstyle="round")
            dress(a, len(y) - 1, f"{t} (OLMo-2-{m})"); a.set_xticks(range(0, len(y), 5 if len(y) < 35 else 10)); a.set_xlabel("Layer", color=SOFT)
        ax[r][0].set_ylabel("Prompts that show\nthe hidden word", color=SOFT)
    fig.legend(*ax[0][0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.08, 1.0 + .06 / k), ncol=2, frameon=False, fontsize=9, labelcolor=INK, columnspacing=2); fig.tight_layout(w_pad=2, h_pad=1.6); save(fig, 4)
    P = {m: json.load(open(os.path.join(P1, "figures", f"p1-planet-then-sun-run510-{m}.json"))) for m in MOD}; fig, ax = plt.subplots(1, k, figsize=(3.6 * k + (1.2 if k == 1 else 0), 2.8), sharey=True, squeeze=False)
    for a, m in zip(ax[0], MOD):
        c = P[m]["curve"]; x = c["layers_after"]
        for key, col, lab in (("sun", GOLD, "Hidden word (the Sun)"), ("others", BLUE, "The planet's other nearest words")): v = np.array(c[key]); a.fill_between(x, v[:, 1], v[:, 2], color=col, alpha=.15, lw=0); a.plot(x, v[:, 0], color=col, lw=2, label=lab, solid_capstyle="round")
        dress(a, max(x), f"OLMo-2-{m} (n = {P[m]['compared']})"); a.set_xticks([1] + list(range(5, max(x) + 1, 5))); a.set_xlabel("Layers after the first planet", color=SOFT)
    ax[0][0].set_ylabel("Shown so far", color=SOFT); fig.legend(*ax[0][0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.06, 1.07), ncol=2, frameon=False, fontsize=9, labelcolor=INK, columnspacing=1.8); fig.tight_layout(w_pad=2); save(fig, 3); print("models:", MOD)

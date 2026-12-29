"""
Paper 1, Figure 1 (28 Dec 2026): the example Vasco da Gama in the 13B model (proposed by the author), with the other related words at the cue in violet . In the 7B model, the hidden word was first shown in layer 11, just outside the first third of the layers; in the 13B model it is shown from layer 6 on.
Rules: a word is shown if it is among the first ten words (as in the main analysis). Planets: words with Portugal among their ten nearest words on the word map of the 13B model, without forms of the hidden word. Other related words: Brazil, sailor, maritime, India, Mumbai (chosen by hand; each is shown in at most 2.5% of the other 676 prompts in the first third of the layers; "harbour" was left out, because it is shown in 51.5% of them); they are drawn only at the cue. Where the hidden word is shown, planets are not drawn, and related words are drawn as a violet edge.
Run it with:  <python> -I scripts/p1_figure1_13b.py       Writes figures/Figure 1 (draft v9).png/.pdf and figures/p1-figure1-13b.json
"""
import json, os
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); INK, SOFT, GRID, BLUE, GOLD, GREEN, DARK, VIOLET = "#191919", "#666666", "#e4e4e4", "#257de0", "#eda100", "#00b894", "#00866c", "#7a4fc4"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8, "pdf.fonttype": 42})
x = next(q for q in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"] if q["name"] == "twostep4-portugal"); z = np.load(os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz")); i = int(np.flatnonzero((z["name"] == x["name"]) & (z["cond"] == 0))[0]); assert z["ok"][i] == 1; a, b = z["offsets"][i], z["offsets"][i + 1]; F = z["forms"].astype(str); L = list(F); top, NN = z["top"][a:b, :, :10], z["near20"][:, :10]; n = top.shape[1]
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); tok = [tk.decode([int(t)]).strip() for t in z["token_ids"][a:b]]; s0 = tok.index("The"); cue = x["cue_tokens"][0]; h, A = L.index("portugal"), L.index("lisbon"); OTHER = ["brazil", "sailor", "maritime", "india", "mumbai"]; oth = {L.index(w): w for w in OTHER}; text = x["sentences"][0].lower()
C = {}
for t in range(s0, len(tok)):
    for l in range(n):
        ks = {int(k) for k in top[t, l] if k >= 0}; c = dict(hidden=h in ks, answer=A in ks, planet=sorted(F[k] for k in ks if k not in (h, A) and h in NN[k] and F[k][:4] != "port" and F[k] not in text), other=sorted(oth[k] for k in ks if k in oth) if t in cue else [])
        if any(c.values()): C[t, l] = c
assert not any(w in OTHER for c in C.values() for w in c["planet"]); y = {t: len(tok) - 1 - t for t in range(s0, len(tok))}; fig, ax = plt.subplots(figsize=(6.45, 3.0)); ax.axvspan(-.5, 12.5, color="#f3f3f3", lw=0, zorder=0); ax.text(6, y[s0] + .75, "first third of the layers", ha="center", va="bottom", color=SOFT, fontsize=7.6)
for t in y: ax.axhline(y[t], color=GRID, lw=.7, zorder=1)
for (t, l), c in C.items():
    if c["hidden"]:
        ax.plot(l, y[t], "o", ms=6.6, color=GOLD, mec=VIOLET if c["other"] else "white", mew=1.15 if c["other"] else .6, zorder=4)
        if c["answer"]: ax.plot(l, y[t], "s", ms=2.7, color=DARK, mec="white", mew=.3, zorder=5)
    elif c["answer"]: ax.plot(l, y[t], "s", ms=4.4, color=GREEN, mec="white", mew=.5, zorder=3)
    elif c["planet"]:
        ax.plot(l, y[t], "o", ms=5.0, mfc="white", mec=BLUE, mew=1.4, zorder=3)
        if c["other"]: ax.plot(l, y[t], "o", ms=2.5, color=VIOLET, mew=0, zorder=4)
    else: ax.plot(l, y[t], "o", ms=5.2, color=VIOLET, mec="white", mew=.5, zorder=3)
R = {tok[t]: t for t in range(s0, len(tok))}; line = dict(arrowstyle="-", color=SOFT, lw=.7, shrinkA=1, shrinkB=3.4)
def label(w, cell, at, col=INK, ha="center"): ax.annotate(w, (cell[1], y[cell[0]]), xytext=at, color=col, fontsize=7.8, ha=ha, va="center", arrowprops=line, zorder=6)
first = lambda t, f: min(l for (q, l), c in C.items() if q == t and f(c)); near = lambda w, t, l, col=INK: ax.text(l - .75, y[t], w, ha="right", va="center", fontsize=7.8, color=col, zorder=6, bbox=dict(fc=(1, 1, 1, 0) if l > 13 else "#f3f3f3", ec="none", pad=.6))
for t in ("da", "ama"): ax.annotate("", (6, y[R[t]]), xytext=(5.15, y[R["G"]]), arrowprops=line)
ax.text(4.95, y[R["G"]], "Portugal,\nLisbon", ha="right", va="center", linespacing=1.0, fontsize=7.6, color=INK, zorder=6, bbox=dict(fc="#f3f3f3", ec="none", pad=.5)); near("Portugal, Lisbon", R["is"], first(R["is"], lambda c: c["hidden"])); near("Greece", R["of"], first(R["of"], lambda c: c["planet"])); near("Spain", R["country"], first(R["country"], lambda c: c["planet"]))
label("Goa, Brazil", (R["co"], 6), (3.4, y[R["where"]] + .1)); label("sailor, maritime", (R["da"], 8), (9.6, y[R["where"]] + .75)); label("India", (R["ama"], 9), (7.0, y[R["born"]] + .1)); label("Mumbai", (R["ama"], 10), (11.6, y[R["born"]] + .1))
assert "goa" in C[R["co"], 6]["planet"] and C[R["co"], 6]["other"] == ["brazil"] and C[R["da"], 8]["other"] == ["maritime", "sailor"] and C[R["ama"], 9]["other"] == ["india"] and C[R["ama"], 10]["other"] == ["india", "mumbai"]
ax.set_yticks([y[t] for t in y]); ax.set_yticklabels([tok[t] for t in y]); ax.set_xticks([0, 5, 10, 15, 20, 25, 30, 35, 38]); ax.set_xlim(-.5, 38.5); ax.set_ylim(-.65, y[s0] + .7); ax.set_xlabel("Layer", color=SOFT, labelpad=1.5); ax.tick_params(length=0, colors=SOFT, pad=2.5); ax.tick_params(axis="y", colors=INK)
ax.annotate("", xy=(-3.55, y[cue[0]] + .35), xytext=(-3.55, y[cue[-1]] - .35), annotation_clip=False, arrowprops=dict(arrowstyle="-", color=SOFT, lw=.9)); ax.text(-3.85, (y[cue[0]] + y[cue[-1]]) / 2, "cue", rotation=90, ha="right", va="center", color=SOFT, fontsize=7.6)
c1, c2 = min(l for (t, l), c in C.items() if t in cue and c["hidden"]), first(len(tok) - 1, lambda c: c["hidden"]); ya = y[R["capital"]]; assert (c1, c2) == (6, 20)          # the message of the example: first layer at the cue and at the last token
for v, t in ((c1, cue[-1]), (c2, len(tok) - 1)): ax.plot([v, v], [ya + .45, y[t]], color="#9aa0a6", lw=.8, ls=(0, (1.5, 2)), zorder=1.5)
ax.annotate("", (c1, ya), xytext=(c2, ya), arrowprops=dict(arrowstyle="<|-|>", color=INK, lw=.9, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=6); T = dict(fontsize=7.8, color=INK, va="center", zorder=7)
ax.text((c1 + c2) / 2, ya + .52, f"{c2 - c1} layers earlier", ha="center", fontweight="bold", **T); ax.text(c1 - .45, ya, "at the cue", ha="right", **T); ax.text(c2 + .5, ya, "at the last token", ha="left", bbox=dict(fc="white", ec="none", pad=.8), **T)
for s in ax.spines.values(): s.set_visible(False)
M = lambda **k: plt.Line2D([], [], ls="", **k); H = [M(marker="o", ms=6.6, color=GOLD, mec="white", mew=.6), M(marker="s", ms=4.6, color=GREEN), (M(marker="o", ms=6.6, color=GOLD, mec="white", mew=.6), M(marker="s", ms=2.7, color=DARK, mec="white", mew=.3)), M(marker="o", ms=5.0, mfc="white", mec=BLUE, mew=1.4), M(marker="o", ms=5.2, color=VIOLET), M(marker="o", ms=6.6, color=GOLD, mec=VIOLET, mew=1.15)]
fig.legend(H, ["The hidden word “Portugal” (Sun)", "The answer “Lisbon”", "Hidden word and answer", "A planet: “Portugal” is one of its 10 nearest words", "Other related words at the cue", "Hidden word and other related words"], loc="lower center", bbox_to_anchor=(.5, .925), ncol=3, frameon=False, fontsize=7.4, labelcolor=INK, handletextpad=.2, columnspacing=1.1, labelspacing=.35)
for e in ("png", "pdf"): fig.savefig(os.path.join(P1, "figures", f"Figure 1 (draft v9).{e}"), dpi=300, bbox_inches="tight", pad_inches=.03, facecolor="white")
json.dump({f"{tok[t]}|{l}": c for (t, l), c in C.items()}, open(os.path.join(P1, "figures", "p1-figure1-13b.json"), "w"), indent=0, ensure_ascii=False); G = lambda t, f: [l for l in range(n) if (t, l) in C and f(C[t, l])]
print("hidden word:", {tok[t]: G(t, lambda c: c["hidden"])[:3] for t in y if G(t, lambda c: c["hidden"])}, "| last token: hidden from", G(len(tok) - 1, lambda c: c["hidden"])[0], "answer from", G(len(tok) - 1, lambda c: c["answer"])[0], "| planets before the cue:", {(tok[t], tuple(c["planet"])) for (t, l), c in C.items() if t < cue[0] and c["planet"]})

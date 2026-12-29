"""
Paper 1 (27 Dec 2026): Figure 3, one selected prompt (Red Sox, hidden word Boston, 7B model) at the token "Sox": the words of the J-lens in layers 0 to 10, placed by their score from 0 to 100, with Sun, planets, moons and satellites. Kinds and scores from scores.json (the analysis of the paper). Center (places 1 to 10): full boxes. Periphery (places 11 to 40, scored in layers 6 to 10): small boxes. Unrelated words of the periphery and spellings with a sign are counted, not drawn.
Run it with:  <python> -I scripts/p1_figure_solar_system.py       Writes figures/Figure 3 (draft v7).png and .pdf
"""
import json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = next(r for r in json.load(open(os.path.join(P1, "results", "words at the name 0 to 100", "scores.json"), encoding="utf8")) if r["cue"] == "Red Sox"); Q = R["models"]["7B"]; INK, SOFT = "#191919", "#666666"; plt.rcParams.update({"font.family": ["Helvetica", "Arial", "DejaVu Sans"], "pdf.fonttype": 42})
ST = {"Sun": ("#eda100", "#eda100", "#191919"), "planet": ("#dbe9fb", "#257de0", "#123a68"), "moon": ("#d9f1ec", "#1f9e87", "#0c4a3f"), "satellite": ("#ece4fb", "#7a4fc4", "#3f2378"), "prompt": ("white", "#9aa0a6", "#666666"), "other": ("#f3f3f3", "#c9ccd1", "#555555")}; kind = lambda w: w[4] if w[4] in ("Sun", "planet", "moon", "prompt") else "satellite" if w[3] >= 45 else "other"
W, X0, X1 = 7.0, .62, 6.05; LANE, ROWPAD = .168, .06; fig = plt.figure(figsize=(W, 1), dpi=250); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); rnd = fig.canvas.get_renderer(); x = lambda v: X0 + v / 100 * (X1 - X0)
def width(t, size, bold): q = fig.text(0, 0, t, fontsize=size, fontweight="bold" if bold else "normal"); b = q.get_window_extent(rnd).width / fig.dpi; q.remove(); return b
rows = []
for l in range(11):
    c = [(w, False) for w in Q["name"][l] if w[3] is not None]; p = [(w, True) for w in Q["periphery"].get(str(l), []) if w[3] is not None and w[3] >= 45]; lanes, out = [], []
    for w, far in sorted(c, key=lambda z: -z[0][3]) + sorted(p, key=lambda z: -z[0][3]):
        k = kind(w); s = 6.4 if far else 7.3; b = width(w[1], s, k == "Sun") + .11; cx = min(max(x(w[3]), X0 + b / 2 + .02), X1 - b / 2 - .02); zone = lambda c_: sum((c_ - X0) / (X1 - X0) * 100 >= z for z in (14.5, 44.5, 74.5)); z0 = zone(cx); free = lambda i, c_: zone(c_) == z0 and X0 + b / 2 + .02 <= c_ <= X1 - b / 2 - .02 and all(c_ + b / 2 + .035 < u or c_ - b / 2 - .035 > v for u, v in lanes[i]); a = None
        for d in [0] + [q * e for q in (.05, .1, .15, .2, .25, .3, .35, .4) for e in (1, -1)]:                      # a box may move by at most 0.4 inches (about 7 points) inside its zone to avoid an overlap
            if a is None: a = next((i for i in range(len(lanes)) if free(i, cx + d)), None); cx = cx + d if a is not None else cx
            if a is not None: break
        if a is None: a = len(lanes); lanes.append([])
        lanes[a].append((cx - b / 2, cx + b / 2)); out.append((w[1], k, far, cx, b, s, a))
    rows.append((l, out, len(lanes), sum(w[3] is None for w in Q["name"][l])))
TOP, HEAD, LEG = .56, .38, .54; H = TOP + HEAD + sum(max(n, 1) * LANE + ROWPAD for _, _, n, _ in rows) + LEG; fig.set_size_inches(W, H); ax.set_xlim(0, W); ax.set_ylim(H, 0)
words = [("Fact: The US state with the city whose people love the", 0), ("Red", 1), ("Sox", 2), ("is", 0)]; tx = X0; y = .2
for t, m in words:
    b = width(t, 10, m == 2); ax.text(tx, y, t, fontsize=10, color=INK, va="center", fontweight="bold" if m == 2 else "normal"); m and ax.plot([tx, tx + b], [y + .11] * 2, color="#eda100", lw=1.6, solid_capstyle="butt"); m == 2 and (ax.add_patch(FancyBboxPatch((tx - .05, y - .11), b + .1, .27, boxstyle="round,pad=0,rounding_size=.05", fc="none", ec=INK, lw=.9)), ax.annotate("read at this token", (tx + b / 2, y + .17), xytext=(tx + b / 2 - .28, y + .33), fontsize=7.4, color=SOFT, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=SOFT, lw=.7))); tx += b + .075
y = TOP; Y1 = H - LEG
for a, b, n, r, f in ((0, 14.5, "unrelated", "0 to 14", "#ffffff"), (14.5, 44.5, "far", "15 to 44", "#fafafa"), (44.5, 74.5, "medium", "45 to 74", "#f3f7fd"), (74.5, 100, "close", "75 to 100", "#fdf6e3")): ax.add_patch(Rectangle((x(a), y + HEAD), x(b) - x(a), Y1 - y - HEAD, fc=f, ec="none", zorder=0)); ax.text((x(a) + x(b)) / 2, y + .13, n, ha="center", va="center", fontsize=8, fontweight="bold", color=INK); ax.text((x(a) + x(b)) / 2, y + .28, r, ha="center", va="center", fontsize=7.2, color=SOFT)
ax.text(.5, y + .2, "Layer", ha="right", va="center", fontsize=7.6, color=SOFT); ax.text(X1 + .1, y + .13, "Words without", ha="left", va="center", fontsize=7.2, color=SOFT); ax.text(X1 + .1, y + .27, "meaning", ha="left", va="center", fontsize=7.2, color=SOFT); y += HEAD
for l, out, n, none in rows:
    ax.plot([.18, W - .1], [y, y], color="#dddddd", lw=.6, zorder=1); ax.text(.5, y + ROWPAD / 2 + LANE / 2, str(l), ha="right", va="center", fontsize=8, color=INK); none and ax.text(X1 + .1, y + ROWPAD / 2 + LANE / 2, str(none), ha="left", va="center", fontsize=7.6, color=SOFT)
    for t, k, far, cx, b, s, a in out:
        fc, ec, tc = ST[k]; h = .135 if far else .155; cy = y + ROWPAD / 2 + LANE * (a + .5); ax.add_patch(FancyBboxPatch((cx - b / 2 + .03, cy - h / 2 + .03), b - .06, h - .06, boxstyle="round,pad=.03,rounding_size=.06", fc=fc if not far or k == "Sun" else "white", ec=ec, lw=.6 if far else .9, ls=(0, (2, 1.5)) if k == "prompt" else "-", zorder=3)); ax.text(cx, cy + .004, t, ha="center", va="center", fontsize=s, color=tc, fontweight="bold" if k == "Sun" else "normal", zorder=4)
    y += max(n, 1) * LANE + ROWPAD
ax.plot([.18, W - .1], [y, y], color="#dddddd", lw=.6); lx = .3; ly = y + .2
for k, t in (("Sun", "Hidden word (Sun)"), ("planet", "Planet"), ("moon", "Moon"), ("satellite", "Satellite"), ("other", "Other word"), ("prompt", "Word of the prompt")): fc, ec, _ = ST[k]; ax.add_patch(FancyBboxPatch((lx, ly - .05), .2, .1, boxstyle="round,pad=.01,rounding_size=.05", fc=fc, ec=ec, lw=.9, ls=(0, (2, 1.5)) if k == "prompt" else "-")); ax.text(lx + .28, ly, t, fontsize=7.8, va="center", color=INK); lx += .28 + width(t, 7.8, False) + .2
ax.text(.3, ly + .2, "Large boxes: places 1 to 10. Small white boxes: periphery (places 11 to 40), related words only.", fontsize=7.4, color=SOFT, va="center")
for e in ("png", "pdf"): fig.savefig(os.path.join(P1, "figures", f"Figure 3 (draft v7).{e}"), dpi=300, facecolor="white")
print(f"figure {W} x {H:.2f} inches", {k: sorted({t for _, o, _, _ in rows for t, q, *_ in o if q == k}) for k in ST})

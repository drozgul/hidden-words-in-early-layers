"""
Paper 1 (31 December 2026): Figure S6 with the layer numbers of the code of Gurnee et al. (2026): E = token embedding, then layers 0, 1, 2 ...
Uses the drawing part of p1_figure_region.py and the saved numbers in figures/p1-region-by-layer.json (made by that program on 28 December). Run it with:  <python> -W ignore -I scripts/p1_figure_s6_new_layers.py
"""
import json, os
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); G = os.path.join(P1, "figures"); W = [os.path.join(G, f) for f in ("p1-region-by-layer.json", "p1-layer-groups.json")]; OUT = os.path.join(G, "new layer numbers"); os.makedirs(OUT, exist_ok=True)
GH = os.path.join(os.path.dirname(P1), "GitHub - Paper 1", "hidden-words-in-early-layers", "paper", "figures")          # the same files in the public repository
far = lambda q: bool(os.lstat(q).st_flags & 0x40000000)                                                                 # True: the file is only in iCloud at the moment
for i, w in enumerate(W):
    if far(w): c = os.path.join(GH, os.path.basename(w)); assert not far(c) and os.path.getsize(c) == os.path.getsize(w), "the numbers are still in iCloud"; W[i] = c; print("copy used:", os.path.basename(c))
s = open(os.path.join(P1, "scripts", "p1_figure_region.py"), encoding="utf8").read(); a = s.index("INK, SOFT = "); draw = s[a:]
for o, n in (("a.set_xticks(range(0, e, 5)); a.set_xlabel(\"Layer\", color=SOFT)", "a.set_xticks([0, *range(6, e, 5)]); a.set_xticklabels([\"E\", *[k - 1 for k in range(6, e, 5)]]); a.set_xlabel(\"Layer (E: token embedding)\", color=SOFT)"), ("os.path.join(P1, \"figures\", f\"Figure S6 (draft v1).{e}\")", "os.path.join(P1, \"figures\", \"new layer numbers\", f\"Figure S6 (draft v1).{e}\")")): assert draw.count(o) == 1, (draw.count(o), o[:60]); draw = draw.replace(o, n)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O, LG = (json.load(open(w, encoding="utf8")) for w in W); exec(compile(draw, "draw", "exec"), {"P1": P1, "O": O, "LG": LG, "plt": plt, "os": os, "__name__": "x"})

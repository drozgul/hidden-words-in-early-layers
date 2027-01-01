"""
Paper 1 (31 December 2026, decision of the author): the figures with the layer numbers of the code of Gurnee et al. (2026): E = token embedding, layer 0 = after the first block. New number = old number - 1.
The figure programs are not changed. Each one runs as it is, and only when it saves a picture, the labels of the layer axes and some words are changed, and the picture goes into figures/new layer numbers/.
Run it with:  <python> -W ignore -I scripts/p1_figures_new_layers.py v10|s5|s6|s4|s8
"""
import os, re, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.figure import Figure
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(P1, "figures", "new layer numbers"); os.makedirs(OUT, exist_ok=True); WHAT = sys.argv[1]
JOB = {"v10": ("p1_figures_v10_sensory.py", ["2", "4"]), "s5": ("p1_figure_layer_groups.py", []), "s6": ("p1_figure_region.py", []), "s4": ("p1_figure_related.py", []), "s8": ("p1_run514_figures.py", []), "f1": ("p1_figures_v10_sensory.py", ["1"]), "supp": ("p1_figures_supp_sensory.py", [])}[WHAT]
WORDS = {"Layers read so far (from layer 0)": "Layers read so far (from the token embedding, E)", "Layer": "Layer (E: token embedding)", "22 to 28": "21 to 27", "25 to 32": "24 to 31"}; real = Figure.savefig; log = []
def axis(a):
    lab = a.get_xlabel(); lo, hi = a.get_xlim()
    if not re.search(r"\b[Ll]ayers?\b", lab) and not (a in SHARED and hi > 15): return
    step = 10 if hi > 35 and len(a.get_xticks()) < 6 else 5; t = [0] + [k for k in range(step + 1, int(hi) + 1, step)]; a.set_xticks(t); a.set_xticklabels(["E"] + [str(k - 1) for k in t[1:]]); log.append((lab[:40], t))
def save(self, path, *k, **q):
    global SHARED; A = self.get_axes(); SHARED = [a for a in A if not a.get_xlabel() and any(re.search(r"\b[Ll]ayer", b.get_xlabel()) and tuple(b.get_xlim()) == tuple(a.get_xlim()) for b in A)]
    if not getattr(self, "_changed", False):
        [axis(a) for a in A]
        for a in A:
            for x in [a.xaxis.label, *a.texts]:
                s = x.get_text()
                for o, n in WORDS.items():
                    if s == o or (o[0].isdigit() and o in s): s = s.replace(o, n)
                x.set_text(s)
        self._changed = True
    n = os.path.join(OUT, os.path.basename(str(path))); r = real(self, n, *k, **q); print("saved:", os.path.basename(n), flush=True); return r
Figure.savefig = save; plt.savefig = lambda *k, **q: save(plt.gcf(), *k, **q)
f = os.path.join(P1, "scripts", JOB[0]); sys.argv = [f, *JOB[1]]; exec(compile(open(f, encoding="utf8").read(), f, "exec"), {"__name__": "__main__", "__file__": f}); print("axes changed:", log)

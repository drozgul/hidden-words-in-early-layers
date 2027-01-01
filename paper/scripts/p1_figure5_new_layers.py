"""
Paper 1 (31 December 2026): Figure 5 (words at the token Sox) with the layer numbers of the code of Gurnee et al. (2026): E = token embedding, then layers 0 to 9.
Uses the program p1_figure_solar_system.py; only the labels of the rows and the output folder are changed. Run it with:  <python> -W ignore -I scripts/p1_figure5_new_layers.py
"""
import os, sys
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); f = os.path.join(P1, "scripts", "p1_figure_solar_system.py"); s = open(f, encoding="utf8").read(); OUT = os.path.join(P1, "figures", "new layer numbers"); os.makedirs(OUT, exist_ok=True)
for a, b in (('y + ROWPAD / 2 + LANE / 2, str(l), ha="right"', 'y + ROWPAD / 2 + LANE / 2, "E" if l == 0 else str(l - 1), ha="right"'), ('os.path.join(P1, "figures", f"Figure 3 (draft v7).{e}")', 'os.path.join(P1, "figures", "new layer numbers", f"Figure 5 (draft v9).{e}")')): assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
sys.argv = [f]; exec(compile(s, f, "exec"), {"__name__": "__main__", "__file__": f}); print("Figure 5 saved")

"""
Paper 1 (28 Dec 2026): Figures S1, S2 and S4 with the end of the sensory layers instead of the first third (decision of the author). Nothing else is changed: the programs of version 2 are used, and only the border and the file names are replaced.
Run it with:  <python> -I scripts/p1_figures_supp_sensory.py       Writes figures/Figure S1, S2, S4 (draft v3).png and .pdf
"""
import json, os, sys
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LG = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); END = {m: int(LG[m]["sensory"][1]) for m in ("7B", "13B")}
def run(script, pairs, argv=()):
    f = os.path.join(P1, "scripts", script); s = open(f, encoding="utf8").read()
    for a, b, n in pairs: assert s.count(a) == n, (script, s.count(a), a); s = s.replace(a, b)
    old = sys.argv; sys.argv = [f, *argv]; exec(compile(s, f, "exec"), {"__name__": "__main__", "__file__": f}); sys.argv = old
for m in ("7B", "13B"): run("p1_figure_location.py", [('"At the name (its last token)"', '"At the cue (its last token)"', 1), ("(draft v1)", "(draft v3)", 2), ("third = round((L + 1) / 3) - 1", f"third = {END[m]}", 1)], [m, "paper"])
run("p1_figure_related.py", [('a.annotate("at the name"', 'a.annotate("at the cue"', 1), ('f"Figure S4 (draft v1).{e}"', 'f"Figure S4 (draft v3).{e}"', 1), ("(11, 13)", f"({END['7B'] + 1}, {END['13B'] + 1})", 1)])

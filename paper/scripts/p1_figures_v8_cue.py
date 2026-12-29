"""
Paper 1 (28 Dec 2026): the figures with the word "cue" instead of "name" (decision of the author), and with the numbers of the new order of the Results. Nothing else is changed: the programs of the older versions are used, only the labels and the file names are replaced.
  main text (draft v8): 1 example, 2 first third, 3 tokens before and after the cue, 4 influence of the question, 5 Red Sox, 6 hidden word and planets        supplement (draft v2 with "cue"): S1, S2 place in the list, S4 related words
Run it with:  <python> -I scripts/p1_figures_v8_cue.py [1 3 4 copy S1 S2 S4]
"""
import os, shutil, sys
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); FG = os.path.join(P1, "figures"); WANT = sys.argv[1:] or ["1", "3", "4", "copy", "S1", "S2", "S4"]
def run(script, pairs, argv=()):
    f = os.path.join(P1, "scripts", script); s = open(f, encoding="utf8").read()
    for a, b, n in pairs: assert s.count(a) == n, (script, s.count(a), a); s = s.replace(a, b)
    old = sys.argv; sys.argv = [f, *argv]; exec(compile(s, f, "exec"), {"__name__": "__main__", "__file__": f}); sys.argv = old
for w in ("1", "4"):
    if w in WANT: run("p1_figures_v6.py", [("""'save(fig, "Figure 1 (draft v6)")')""", """'save(fig, "Figure 1 (draft v8)")').replace('"name", rotation=90', '"cue", rotation=90')""", 1), ('f"Figure {n} (draft v6).{e}"), dpi', 'f"Figure {n} (draft v8).{e}"), dpi', 1), ('"At the name", "cue_by_layer"', '"At the cue", "cue_by_layer"', 1)], [w])
if "3" in WANT: run("p1_figures_v5.py", [('[p if p == "name" else', '["cue" if p == "name" else', 1), ("after (+) the name", "after (+) the cue", 1), ('if t.get_text() == "name"', 'if t.get_text() == "cue"', 1), ("F(3, 5, e)", "F(3, 8, e)", 1), ("for new, old in ((1, 1), (2, 2), (4, 3), (5, 4)):", "for new, old in ():", 1)])
if "copy" in WANT:
    for new, old in (("2 (draft v8)", "2 (draft v6)"), ("5 (draft v8)", "3 (draft v7)"), ("6 (draft v8)", "5 (draft v6)")):
        for e in ("png", "pdf"): shutil.copyfile(os.path.join(FG, f"Figure {old}.{e}"), os.path.join(FG, f"Figure {new}.{e}"))
for w, m in (("S1", "7B"), ("S2", "13B")):
    if w in WANT: run("p1_figure_location.py", [('"At the name (its last token)"', '"At the cue (its last token)"', 1), ("(draft v1)", "(draft v2)", 2)], [m, "paper"])
if "S4" in WANT: run("p1_figure_related.py", [('a.annotate("at the name"', 'a.annotate("at the cue"', 1), ('f"Figure S4 (draft v1).{e}"', 'f"Figure S4 (draft v2).{e}"', 1)])

"""
Paper 1 (28 Dec 2026): Table S1 (complete list of the prompts) with the sensory layers instead of the first third (decision of the author). The programs of the older version are used; only the range of the layers, the words of the legend and the file names are replaced. Old files stay.
  1  p1_supp_table1_data.py -> figures/p1-supp-table1-rows-sensory.json     2  p1_table_s1_word.py -> Tables/Table S1 - complete list of prompts v6.docx     3  p1_supp_table1_excel.py -> Tables/Table S1 - complete list of prompts (searchable) v3.xlsx
Run it with:  <python> -I scripts/p1_supp_table1_sensory.py 1|2|3      (3 needs openpyxl)
"""
import json, os, sys
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LG = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); E7, E13 = (int(LG[m]["sensory"][1]) for m in ("7B", "13B"))
def run(script, pairs):
    f = os.path.join(P1, "scripts", script); s = open(f, encoding="utf8").read()
    for a, b, n in pairs: assert s.count(a) == n, (script, s.count(a), a); s = s.replace(a, b)
    exec(compile(s, f, "exec"), {"__name__": "__main__", "__file__": f})
if "1" in sys.argv: run("p1_supp_table1_data.py", [("third = 11 if int(z[\"n_layers\"]) == 32 else 13", f"third = {E7 + 1} if int(z[\"n_layers\"]) == 32 else {E13 + 1}", 1), ('"p1-supp-table1-rows.json"), "w"', '"p1-supp-table1-rows-sensory.json"), "w"', 1), ("hidden word itself, first third, right prompts", "hidden word itself, SENSORY layers, right prompts", 1), ("(paper 75.9% =\", round(.759 * 220)", "(paper 96.8% =\", round(.968 * 220)", 1), ("(paper 70.2% =\", round(.702 * 433)", "(paper 97.2% =\", round(.972 * 433)", 1)])
if "2" in sys.argv: run("p1_table_s1_word.py", [('"p1-supp-table1-rows.json"', '"p1-supp-table1-rows-sensory.json"', 1), ("complete list of prompts v5.docx", "complete list of prompts v6.docx", 1), ("in the first third of the layers; P, it showed only a planet;", f"in the sensory layers (0 to {E7} in the 7B model, 0 to {E13} in the 13B model; every token); P, it showed only a planet;", 1)])
if "3" in sys.argv: run("p1_supp_table1_excel.py", [('"p1-supp-table1-rows.json"), encoding', '"p1-supp-table1-rows-sensory.json"), encoding', 1), ("(searchable) v2.xlsx", "(searchable) v3.xlsx", 1), ("in the first third of the layers (7B: layers 0 to 10; 13B: layers 0 to 12)", f"in the sensory layers (7B: layers 0 to {E7}; 13B: layers 0 to {E13})", 1), ("the J-lens showed a planet in the first third of the layers.", "the J-lens showed a planet in the sensory layers.", 1)])

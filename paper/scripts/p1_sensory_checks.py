"""
Paper 1, for version 6.35 (28 Dec 2026): the further checks of the paper, repeated for the sensory layers (0 to 21 in the 7B model, 0 to 24 in the 13B model). The old programs are used without a change of their rules; only "first half" is replaced by "sensory layers" while they run (the files stay as they are, and nothing old is overwritten).
  a  p1_review_checks.py     every hidden word as its own control, control words in the prompt, best place               b  p1_review_checks_2.py   order, two layers in a row, length of the cue, topics left out, answer in the second prompt
  c  p1_review_checks_3.py   word and its planets (2 x 2 table), two layers in a row with control words                   d  p1_three_rings.py       moons, size of the region
  e  p1_empty_lists_all_layers.py   lists without a meaningful word, by group of layers                                       f  p1_reader_checks.py     planets in prompts without the hidden word, number of different words
  g  p1_compare_public_code.py      countries, US states and other topics (only our own facts; both models at once)      h  p1_first_three_layers.py   hidden word and planet together (both models at once)      "first" instead of the model: first experiment, 7B
Before the change, every program must give its old values (first half), as a check that nothing else differs.      Run it with:  <python> -I scripts/p1_sensory_checks.py 7B|13B a|b|c|d|e|f|g|h       Writes figures/p1-sensory-checks-<model>-<part>.json
"""
import contextlib, io, json, os, sys
M, PART = sys.argv[1], sys.argv[2]; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LG = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json")))[{"first": "7B"}.get(M, M)]; END = int(LG["sensory"][1]) + 1; W0, W1, M0 = int(LG["workspace"][0]), int(LG["workspace"][1]) + 1, int(LG["motor"][0])
F = {"a": ("p1_review_checks.py", "p1-review-checks-{M}.json", [("HALF, THIRD = n // 2, round(n / 3)", f"HALF, THIRD = {END}, round(n / 3)")]), "b": ("p1_review_checks_2.py", "p1-review-checks-2-{M}.json", [("HALF, THIRD, LM = n // 2, round(n / 3)", f"HALF, THIRD, LM = {END}, round(n / 3)")]), "c": ("p1_review_checks_3.py", "p1-review-checks-3-{M}.json", [("HALF, THIRD = n // 2, round(n / 3)", f"HALF, THIRD = {END}, round(n / 3)")]),
     "d": ("p1_three_rings.py", "p1-three-rings-{M}.json", [('("first half", N // 2)', f'("first half", {END})'), ("    if FZ:\n", '    if FZ and lab == "first third":\n')]), "e": ("p1_empty_lists_all_layers.py", "p1-empty-lists-all-layers-{M}.json", [('PART = {"first third": range(third), "middle third": range(third, 2 * third), "last third": range(2 * third, L)}', f'PART = {{"first third": range(third), "sensory": range({END}), "workspace": range({W0}, {W1}), "motor": range({M0}, L)}}')]), "f": ("p1_reader_checks.py", "p1-reader-checks-run510-{M}.json", [("half, third = n // 2, round(n / 3)", f"half, third = {END}, round(n / 3)"), ('for k in ("half, itself", "half, planet", "half, either", "third, itself", "third, either")); print("\\nall tokens', 'for k in ("third, itself", "third, either")); print("\\nall tokens')]), "g": ("p1_compare_public_code.py", "p1-kind-of-hidden-word.json", [("k = round(N / 3); facts", "k = SENS[M]; facts")]), "h": ("p1_first_three_layers.py", "p1-first-three-layers.json", [('third = round(int(q["n_layers"]) / 3); P = []', "third = SENS[M]; P = []")])}[PART]
src = open(os.path.join(P1, "scripts", F[0]), encoding="utf8").read(); real = json.dump; box = []; ARGS = [F[0], M] + ([os.path.join(P1, "results", "run 5.10", M)] if PART == "f" else [])
ONE = "SENS = " + repr({m: int(v["sensory"][1]) + 1 for m, v in json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))).items() if m in ("7B", "13B")}) + "\n"
if PART == "h": src = src.replace("import json, os, re, types\n", "import json, os, re, types\n" + ONE, 1)
if PART == "g": a_, b_ = src.index('print("QUISPE'), src.index("items = an.load_items"); src = src[:a_] + "SENS = " + repr({m: int(v["sensory"][1]) + 1 for m, v in json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))).items() if m in ("7B", "13B")}) + "\n" + src[b_:]
def run(s):
    """runs a program in memory; json.dump only keeps the result (no file is written)"""
    box.clear(); json.dump = lambda o, f, **k: (f.close() if hasattr(f, "close") else None, box.append(o)); argv = sys.argv; sys.argv = ARGS; op = open
    def safe(p, mode="r", *a, **k): return io.StringIO() if "w" in mode else op(p, mode, *a, **k)
    try:
        with contextlib.redirect_stdout(io.StringIO()): exec(compile(s, F[0], "exec"), {"__name__": "__main__", "__file__": os.path.join(P1, "scripts", F[0]), "open": safe})
    finally: json.dump, sys.argv = real, argv
    return json.loads(json.dumps(box[-1], default=lambda v: v.item() if hasattr(v, "item") else str(v)))
old = json.load(open(os.path.join(P1, "figures", F[1].format(M=M)))); now = run(src); same = json.dumps(now, sort_keys=True) == json.dumps(old, sort_keys=True); s = src
for a, b in F[2]: assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
new = run(s); real(dict(check_old_values_equal=same, sensory_layers=[0, END - 1], result=new), open(os.path.join(P1, "figures", f"p1-sensory-checks-{M}-{PART}.json"), "w"), indent=1); print(f"{M} {PART} {F[0]}: old values reproduced: {same}")

"""Builds the Markdown report. My values come from the JSON files; the paper values are typed in from the manuscript."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent
L = lambda n: json.loads((H / n).read_text())
A = {m: L(f"part12-{m}.json") for m in ("7B", "13B")}
B = {m: L(f"part12-{m}-author-rule.json") for m in ("7B", "13B")}
NA = None
rows = []   # section, label, key (cond|pos|range, measure, 0 hidden / 1 control), paper 7B, paper 13B
def add(sec, label, key, meas, p7, p13):
    """p7/p13: (hidden, control) as printed; None = not in the paper"""
    rows.append((sec, label, key, meas, p7, p13))
S1 = "Part 1a: the hidden word itself, first prompt (hidden / control)"
add(S1, "sensory, cue", "c0|cue|sens", "itself", (87.3, 4.9), (87.1, 7.7))
add(S1, "sensory, every token", "c0|all|sens", "itself", (90.0, 12.0), (91.7, 24.7))
add(S1, "sensory, last token", "c0|last|sens", "itself", (50.5, 0.8), (58.4, 3.0))
add(S1, "sensory, before the cue", "c0|before|sens", "itself", (17.7, 7.6), (32.3, 19.0))
add(S1, "first third, cue", "c0|cue|third", "itself", (63.6, 2.2), (57.5, 2.3))
add(S1, "first third, every token", "c0|all|third", "itself", (65.0, 3.1), (59.1, 3.8))
add(S1, "first third, last token", "c0|last|third", "itself", (0.0, NA), (0.2, NA))
add(S1, "first third, before the cue", "c0|before|third", "itself", (5.0, 1.0), (6.7, 1.6))
add(S1, "first half, cue", "c0|cue|half", "itself", (76.4, NA), (82.2, NA))
add(S1, "first half, every token", "c0|all|half", "itself", (77.3, 6.3), (85.0, 18.6))
add(S1, "first half, last token", "c0|last|half", "itself", NA, NA)
add(S1, "first half, before the cue", "c0|before|half", "itself", NA, NA)
S2 = "Part 1b: hidden word OR a planet, every token (hidden / control)"
add(S2, "sensory", "c0|all|sens", "either", (96.8, 41.8), (97.2, 62.9))
add(S2, "first third (test 3)", "c0|all|third", "either", (75.9, 17.1), (70.2, 20.3))
add(S2, "first half", "c0|all|half", "either", (89.1, 25.3), (92.4, 54.8))
S3 = "Part 1c: second prompt, and last token"
add(S3, "2nd prompt, cue, sensory", "c1|cue|sens", "itself", (84.5, NA), (81.5, NA))
add(S3, "2nd prompt, cue, first third", "c1|cue|third", "itself", (63.6, NA), (56.4, NA))
add(S3, "2nd prompt, cue, first half", "c1|cue|half", "itself", (71.8, NA), (75.5, NA))
add(S3, "1st prompt, last token, second half", "c0|last|second", "itself", (93.6, NA), (89.6, NA))
add(S3, "2nd prompt, last token, second half", "c1|last|second", "itself", (44.5, NA), (39.5, NA))
add(S3, "1st prompt, last token, workspace", "c0|last|work", "itself", (92.3, 2.5), (86.1, 2.2))
add(S3, "2nd prompt, last token, workspace", "c1|last|work", "itself", (40.9, NA), (35.3, NA))

def cell(mine, paper):
    if paper is None: return f"{mine:.1f} | not given | "
    d = mine - paper
    s = f"{mine:.1f} | {paper:.1f} | {d:+.1f}"
    return s.replace(f"{d:+.1f}", f"**{d:+.1f}**") if abs(d) > 0.5 else s
out = []
cur = None
for sec, label, key, meas, p7, p13 in rows:
    if sec != cur:
        cur = sec
        out += ["", f"### {sec}", "", "| Row | 7B mine | 7B paper | diff | 13B mine | 13B paper | diff |", "|---|---|---|---|---|---|---|"]
    for k, who in ((0, "hidden"), (1, "control")):
        a, b = A["7B"]["share"][key][meas][k], A["13B"]["share"][key][meas][k]
        out.append(f"| {label}, {who} | {cell(a, None if p7 is None else p7[k])} | {cell(b, None if p13 is None else p13[k])} |")

out += ["", "### Control-word planet values: the three readings", "",
        "| Every token, control words | 7B text reading | 7B author's rule | 7B paper | 13B text reading | 13B author's rule | 13B paper |", "|---|---|---|---|---|---|---|"]
for lab, rg, meas, p7, p13 in (("sensory, planet", "sens", "planet", 39.2, 60.2), ("sensory, either", "sens", "either", 41.8, 62.9),
                             ("first third, planet", "third", "planet", 16.1, 19.1), ("first third, either (test 3)", "third", "either", 17.1, 20.3),
                             ("first half, planet (test 2)", "half", "planet", 24.2, 52.0), ("first half, either", "half", "either", 25.3, 54.8)):
    k = f"c0|all|{rg}"
    out.append("| " + " | ".join([lab] + [f"{x:.1f}" for m, p in (("7B", p7), ("13B", p13)) for x in (A[m]['share'][k][meas][1], B[m]['share'][k][meas][1], p)]) + " |")

out += ["", "### Part 2a: 95% intervals, bootstrap over topics (hidden word, sensory layers)", "",
        "| Row | 7B mine | 7B paper | 13B mine | 13B paper |", "|---|---|---|---|---|"]
for lab, k, p7, p13 in (("1st prompt, cue", "c0|cue|sens", "82.1 to 92.4", "81.2 to 91.9"), ("2nd prompt, cue", "c1|cue|sens", "78.3 to 90.5", "74.9 to 87.2"),
                        ("1st prompt, cue, first third", "c0|cue|third", "53.2 to 73.3", "45.0 to 67.8"), ("1st prompt, last token, sensory", "c0|last|sens", "39.5 to 60.8", "49.5 to 65.6")):
    out.append(f"| {lab} | {A['7B']['ci'][k][0]:.1f} to {A['7B']['ci'][k][1]:.1f} | {p7} | {A['13B']['ci'][k][0]:.1f} to {A['13B']['ci'][k][1]:.1f} | {p13} |")
for lab, k, p7, p13 in (("needed minus not needed, cue, sensory", "diff|cue|sens", "2.7 (-1.3 to 6.4)", "5.5 (2.3 to 8.9)"),):
    f = lambda m: "{:.1f} ({:.1f} to {:.1f})".format(*A[m]["ci"][k])
    out.append(f"| {lab} | {f('7B')} | {p7} | {f('13B')} | {p13} |")

out += ["", "### Part 2b: order of the hidden word and its planets (sensory layers, every token, number of prompts)", "",
        "| Order | 7B mine | 7B paper | 13B mine | 13B paper |", "|---|---|---|---|---|"]
for lab, k, p7, p13 in (("both, planet first", "both, planet first", 63, 143), ("only a planet", "only planet", 15, 24), ("same layer", "same layer", 36, 79),
                        ("both, hidden word first", "both, hidden first", 69, 150), ("only the hidden word", "only hidden", 30, 25), ("neither", "neither", 7, 12)):
    out.append(f"| {lab} | {A['7B']['order']['all'][k]} | {p7} | {A['13B']['order']['all'][k]} | {p13} |")

P = L("part3.json")
out += ["", "### Part 3: groups of layers (run 5.12)", "",
        "| Value | 7B, last layer left out everywhere | 7B, last layer in the maximum | 7B paper | 13B, left out | 13B, in the maximum | 13B paper |", "|---|---|---|---|---|---|---|"]
def g(m, v, kind):
    w = P[m][v]["workspace"]; n = 32 if m == "7B" else 40
    return {"s": f"0 to {w[0]-1}", "w": f"{w[0]} to {w[1]}", "m": f"{w[1]+1} to {n-1}",
            "f": "{:.0f} to {:.0f}".format(*P[m][v]["CI first"]), "l": "{:.0f} to {:.0f}".format(*P[m][v]["CI last"])}[kind]
for lab, k, p7, p13 in (("sensory", "s", "0 to 21", "0 to 24"), ("workspace", "w", "22 to 28", "25 to 32"), ("motor", "m", "29 to 31", "33 to 39"),
                        ("95% CI first workspace layer", "f", "22 to 22", "23 to 25"), ("95% CI last workspace layer", "l", "28 to 28", "30 to 33")):
    out.append(f"| {lab} | {g('7B','without last layer',k)} | {g('7B','with last layer',k)} | {p7} | {g('13B','without last layer',k)} | {g('13B','with last layer',k)} | {p13} |")
(H / "tables.md").write_text("\n".join(out) + "\n")

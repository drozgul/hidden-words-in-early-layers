"""
Paper 1, run 5.10: puts the corrections of both independent readers (data/p1-run510-check-A.tsv, -B.tsv) into the facts. Input: the 359 facts of the first round (kept in data/Previous versions/p1-run510-facts (before the checks).json).
Writes scripts/p1_run510_facts_corrected.txt: the same 9 columns as the first files, then the old name and the flags. p1_run510_make_sentences.py reads this file and checks every rule again.
Answers: "New OWN answer: x" replaces the old one. A: the other words in the "more answers" column belong to the NEW sentence. B: they belong to the ORIGINAL sentence, so they are used only when the answer did not change.
Flags stay only when the sentence was kept.       Run it with:  <python> -I scripts/p1_run510_apply_checks.py
"""
import csv, json, os, re, shutil

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(P1, "data"); os.makedirs(os.path.join(D, "Previous versions"), exist_ok=True); first = os.path.join(D, "Previous versions", "p1-run510-facts (before the checks).json")
if not os.path.exists(first): shutil.copy2(os.path.join(D, "p1-run510-facts.json"), first)
I = json.load(open(first, encoding="utf8"))["items"]; C = {}
for n in "AB":
    for r in csv.DictReader(open(os.path.join(D, f"p1-run510-check-{n}.tsv"), encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE): C[r["name"]] = dict(r, reader=n)
assert len(I) == 359 and all(x["name"] in C for x in I), [x["name"] for x in I if x["name"] not in C][:5]
lst = lambda t: [a.strip() for a in (t or "").split(",") if a.strip()]
HAND = json.load(open(os.path.join(P1, "scripts", "p1_run510_hand_corrections.json"), encoding="utf8")) if os.path.exists(os.path.join(P1, "scripts", "p1_run510_hand_corrections.json")) else {}


def main_also(t):
    m = re.match(r"\s*(.+?)\s*\((?:also|or|accept)?\s*(.+?)\)\s*$", t); return (m.group(1), [q.strip() for q in re.split(r",| or ", m.group(2)) if q.strip()]) if m else (t.strip(), [])


out, fam, n = ["# made by p1_run510_apply_checks.py; do not change by hand (hand corrections: p1_run510_hand_corrections.json)", "# hidden word | kind | cue | own | answer | also | twin | answer | also | old name | flags"], None, dict(keep=0, fix=0, drop=0, new_own=0, new_twin=0, hand=0); show = []
for x in I:
    r = C[x["name"]]; h = HAND.get(x["name"], {}); v = h.get("verdict", r["verdict"]); n[v] += 1
    if v == "drop": continue
    s = {"OWN": [x["own"][6:].strip(), x["own_answer"], list(x["own_also"])], "TWIN": [x["twin"][6:].strip(), x["twin_answer"], list(x["twin_also"])]}; fixed = {}
    if r["verdict"] == "fix":
        for p in re.split(r"\s*\|\|?\s*(?=(?:OWN|TWIN):)", r["fix"]): k, t = p.split(":", 1); fixed[k.strip()] = t.strip().rstrip("|").strip(); s[k.strip()][0] = fixed[k.strip()]
    new = {}
    for m in re.finditer(r"New (OWN |TWIN )?answers?: (.+?)(?=\. New |\.?\s*$)", r["reason"]):
        if m.group(1): new[m.group(1).strip()] = main_also(m.group(2))
        elif ";" in m.group(2): a, b = m.group(2).split(";", 1); new["OWN"], new["TWIN"] = main_also(a), main_also(b)
        else: new["OWN" if "OWN" in fixed or not fixed else "TWIN"] = main_also(m.group(2))
    for k, col in (("OWN", "more_own_answers"), ("TWIN", "more_twin_answers")):
        extra = lst(r[col])
        if k in new: a, al = new[k]; s[k][1:] = [a, [q for q in dict.fromkeys(al + (extra if r["reader"] == "A" else [])) if q.lower() != a.lower()]]; n["new_own" if k == "OWN" else "new_twin"] += 1
        else: s[k][2] = [q for q in dict.fromkeys(s[k][2] + extra) if q.lower() != s[k][1].lower()]
    if h:
        n["hand"] += 1
        for k in ("OWN", "TWIN"):
            if k in h: s[k] = [h[k].get("text", s[k][0]), h[k].get("answer", s[k][1]), h[k].get("also", s[k][2])]
    flags = [q for q in lst(r["flags"]) if q in ("direct", "pointer", "twin_needs", "ambiguous", "sensitive")] if r["verdict"] == "keep" else []; flags = h.get("flags", flags)
    if x["family"] != fam: fam = x["family"]; out.append(f"== {fam}")
    out.append(" | ".join([x["hidden"], x["kind"], x["cue"], s["OWN"][0], s["OWN"][1], ", ".join(s["OWN"][2]), s["TWIN"][0], s["TWIN"][1], ", ".join(s["TWIN"][2]), x["name"], ", ".join(flags)]))
    if r["verdict"] == "fix" or h: show.append(f"{x['name'][5:]:20s} {'+'.join(fixed) or 'hand':8s} [{x['hidden']}] {s['OWN'][0]} -> {s['OWN'][1]}" + (f" ({', '.join(s['OWN'][2])})" if s["OWN"][2] else "") + (f"  ||  {s['TWIN'][0]} -> {s['TWIN'][1]}" + (f" ({', '.join(s['TWIN'][2])})" if s["TWIN"][2] else "") if "TWIN" in fixed or "TWIN" in h else ""))
open(os.path.join(P1, "scripts", "p1_run510_facts_corrected.txt"), "w", encoding="utf8").write("\n".join(out) + "\n"); open(os.path.join(D, "p1-run510-corrected-sentences.txt"), "w", encoding="utf8").write("\n".join(show) + "\n"); print(n, "| corrected sentences in data/p1-run510-corrected-sentences.txt:", len(show))

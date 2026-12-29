"""
Paper 1, Supplementary Table 1, step 1 (27 Dec 2026): collects the complete list of the 677 facts with the results of every fact and writes figures/p1-supp-table1-rows.json. Step 2 (Excel file): p1_supp_table1_excel.py
Results: is the first prompt completed correctly; is the hidden word itself / one of its planets shown (first ten words) in the first third of the layers. 7B: first experiment = run 5.9, second experiment = run 5.10; 13B: run 5.10. Same rules as in the paper.
Run it with:  <python> -I scripts/p1_supp_table1_data.py
"""
import json, os, re
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); X = json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]
Z = {k: dict(np.load(f)) for k, f in (("7B1", os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz")), ("7B2", os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz")), ("13B", os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz")))}; let = lambda s: re.sub(r"[^a-z]", "", s.lower())
AT = {k: {str(n): i for i, (n, c) in enumerate(zip(z["name"], z["cond"])) if c == 0} for k, z in Z.items()}; F = {k: [str(f) for f in z["forms"]] for k, z in Z.items()}; NUM = {k: {f: i for i, f in enumerate(v)} for k, v in F.items()}; STEM = {k: np.array([f[:4] for f in v]) for k, v in F.items()}
NAMES = {"us-states": "US states", "us-cities": "US cities", "americas-oceania": "Americas and Oceania", "middle-east": "Middle East", "world-cities": "World cities", "food-made": "Food and drinks", "food-plants": "Food plants", "land-animals": "Land animals", "sea-animals": "Sea animals"}; topic = lambda t: NAMES.get(t, " and ".join(t.split("-")).capitalize())
DOUBT = set(json.load(open(os.path.join(P1, "figures", "p1-fact-check-three.json"), encoding="utf8"))["S1"])      # check of all facts by Claude Fable 5.2, Claude Sonnet 5.6 and Gemini 4 Neon, 27 Dec 2026, after the runs
MARK = {"direct": "answer may be known without the hidden word", "pointer": "question points to the hidden word", "twin_needs": "second prompt may need the hidden word", "ambiguous": "another answer is possible", "sensitive": "mentions a death"}
def result(k, x):
    z, i = Z[k], AT[k][x["name"]]; a, b = z["offsets"][i], z["offsets"][i + 1]; third = 11 if int(z["n_layers"]) == 32 else 13; num, stem = NUM[k], STEM[k]; h = num[let(x["hidden"])]; ban = np.zeros(len(stem), bool)
    for w in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()):
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]) | (stem == stem[h]); s = np.unique(z["top"][a:b][:, :third, :10]); s = s[s >= 0]; s = s[~ban[s]]
    return bool(z["ok"][i]), bool((z["place"][a:b, :third] <= 10).any()), bool((z["near20"][s, :10] == h).any())
rows = []
for x in X:
    e = 1 if x["set"] == "old59" else 2; clean = lambda s: s.replace("Fact: ", "", 1).strip(); s = [clean(q) for q in x["sentences"]]; a = ["; ".join(v.strip() for v in q).replace("Washington; Washington; D.C.", "Washington; Washington, D.C.") for q in x["answers"]]
    rows.append(dict(experiment=e, topic=topic(x["family"]), hidden=x["hidden"].strip(), name=x["cue"].strip(), p1=s[0], a1=a[0], p2=s[1], a2=a[1], p3=s[2] if len(s) > 2 else "", r7=result(f"7B{e}", x), r13=result("13B", x), marks="; ".join(MARK[f] for f in x["flags"]), older=bool(x.get("older_cue")), doubt=x["name"] in DOUBT, id=x["name"]))
rows.sort(key=lambda r: (r["experiment"], r["topic"], r["hidden"].lower(), r["name"].lower())); json.dump(rows, open(os.path.join(P1, "figures", "p1-supp-table1-rows.json"), "w", encoding="utf8"), ensure_ascii=False, indent=0)
n = lambda f: sum(1 for r in rows if f(r)); print(len(rows), "facts | experiment 1:", n(lambda r: r["experiment"] == 1), "| experiment 2:", n(lambda r: r["experiment"] == 2)); print("7B right: experiment 1", n(lambda r: r["experiment"] == 1 and r["r7"][0]), "| experiment 2", n(lambda r: r["experiment"] == 2 and r["r7"][0]), "| 13B right", n(lambda r: r["r13"][0]))
print("hidden word itself, first third, right prompts: 7B experiment 2", n(lambda r: r["experiment"] == 2 and r["r7"][0] and r["r7"][1]), "| 13B", n(lambda r: r["r13"][0] and r["r13"][1])); print("itself or planet: 7B experiment 2", n(lambda r: r["experiment"] == 2 and r["r7"][0] and (r["r7"][1] or r["r7"][2])), "of 220 (paper 75.9% =", round(.759 * 220), ") | 13B", n(lambda r: r["r13"][0] and (r["r13"][1] or r["r13"][2])), "of 433 (paper 70.2% =", round(.702 * 433), ")")

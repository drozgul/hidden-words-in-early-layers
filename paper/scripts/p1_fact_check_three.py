"""
Paper 1, check of all 677 facts, step 3 (rules: amendments 1 to 3 of "Fact check by Fable and Sonnet - plan.md"): adds Gemini 4 Neon (thinking level High, nine parts) to the verdicts of Claude Fable 5.2 and Claude Sonnet 5.6 and runs the frozen analysis again without the doubted facts.
Reads "results/fact check December 27/gemini - list <k> part <j>.txt" (the answers of the app, unchanged). Items that Gemini did not write down count as ok, if the number in the line READ is right.
Run it with:  <python> -I scripts/p1_fact_check_three.py      Writes figures/p1-fact-check-three.json
"""
import json, os, re, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.environ.get("P1_VERDICTS") or os.path.join(P1, "results", "fact check December 27"); FIG = os.path.join(P1, "figures"); OUT = os.environ.get("P1_OUT") or os.path.join(FIG, "p1-fact-check-three.json"); key = json.load(open(os.path.join(P1, "results", "cache", "fc-key", "key.json"), encoding="utf8")); R = json.load(open(os.path.join(FIG, "p1-supp-table1-rows.json"), encoding="utf8")); two = json.load(open(os.path.join(FIG, "p1-fact-check.json"), encoding="utf8")); G, reads = {}, []
for k in (1, 2, 3):
    for j in (1, 2, 3):
        ids = re.findall(r"^ID (\d+) ", open(os.path.join(P1, "results", "fact check December 27", f"list {k} part {j}.txt"), encoding="utf8").read(), re.M); L = [l.strip() for l in open(os.path.join(D, f"gemini - list {k} part {j}.txt"), encoding="utf8") if l.strip()]; last = [x.strip() for x in L[-1].split("|")]; assert last[0] == "READ", L[-1]; reads.append((f"{k}.{j}", int(last[1]), len(ids), last[2:] == [ids[0], ids[-1]])); G.update({i: ("ok", "ok", "") for i in ids})
        for l in L[:-1]: q = [x.strip() for x in l.split("|", 3)]; assert q[0] in ids and q[1] in ("ok", "doubtful", "wrong") and q[2] in ("ok", "doubtful", "wrong"), l; G[q[0]] = tuple(q[1:])
assert set(G) == set(key); pl = [i for i in key if key[i]["planted"]]; real = [i for i in key if not key[i]["planted"]]; print("items read (part, said, right, first and last ID right):", reads); print("hidden wrong facts found by Gemini:", {t: f"{sum(G[i][0] == 'wrong' for i in pl if key[i]['planted'] == t)} of 15" for t in ("answer", "hidden")})
F = {}
for i in real:
    if G[i][:2] != ("ok", "ok"): r = R[key[i]["row"]]; F[r["id"]] = dict(no=key[i]["row"] + 1, experiment=r["experiment"], name=r["name"], hidden=r["hidden"], p1=f"{r['p1']} [{r['a1']}]", p2=f"{r['p2']} [{r['a2']}]", gemini=G[i])
S1 = sorted(set(two["S1"]) | set(F)); S2 = sorted(set(two["S2"]) | {n for n, f in F.items() if "wrong" in f["gemini"][:2]}); out = dict(reads=reads, control={t: sum(G[i][0] == "wrong" for i in pl if key[i]["planted"] == t) for t in ("answer", "hidden")}, facts=F, S1=S1, S2=S2, all_three=sorted(set(F) & set(two["both models"])), analysis={}); print(f"Gemini doubted {len(F)} of 677 | at least one of three models: {len(S1)} ({100 * len(S1) / 677:.1f}%) | at least one 'wrong': {len(S2)} | all three: {len(out['all_three'])}")
for n, f in sorted(F.items(), key=lambda q: q[1]["no"]): print(f"  no. {f['no']} {f['name']} -> {f['hidden']} | gemini {f['gemini'][0]}/{f['gemini'][1]}: {f['gemini'][2][:170]} | Claude models: {'doubted, too' if n in two['S1'] else 'ok'}")
f = os.path.join(P1, "scripts", "p1_run510_analyze.py"); an = types.ModuleType("an"); an.__file__ = f; exec(compile(open(f, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); from tokenizers import Tokenizer
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))
for w, run in (("first", os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz")), ("7B", os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz")), ("13B", os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz"))):
    z = dict(np.load(run)); rows = an.facts_table(z, items, lambda t: tk.decode([int(t)]), ""); out["analysis"][w] = {}
    for lab, bad in (("all", ()), ("S1", S1), ("S2", S2)): r = an.analyse([d for d in rows if d["name"] not in set(bad)], lambda s: None); out["analysis"][w][lab] = {k: r[k] for k in ("n", "topics", "third, itself", "third, either", "half, itself", "half, either", "tests", "pass")}; g = lambda k: f"{r[k]['hidden'][0]:.1f} / {r[k]['control'][0]:.1f}"; print(f"{w} {lab}: n {r['n']} | first third: hidden word / control words {g('third, itself')}, with planets {g('third, either')} | tests passed {r['pass']}", flush=True)
json.dump(out, open(OUT, "w", encoding="utf8"), ensure_ascii=False, indent=1)

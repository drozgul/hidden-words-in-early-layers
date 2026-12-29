"""
Paper 1, check of all 677 facts by Claude Fable 5.2 and Claude Sonnet 5.6, step 2 (rules: "Fact check by Fable and Sonnet - plan.md", fixed 27 Dec 2026, 15:44:46, before the check).
  verdicts   merges the six result files with the key, counts the verdicts, how many of the 30 wrong facts were found, and lists every real fact with a doubt.   -> figures/p1-fact-check.json
  <set>      runs the frozen analysis (p1_run510_analyze.py) again: all facts, S1 (without every fact with a "doubtful" or "wrong" of at least one model), S2 (without every fact with a "wrong").   <set> = first | 7B | 13B   -> figures/p1-fact-check-<set>.json
Run it with:  <python> -I scripts/p1_fact_check_analyze.py verdicts      and then      ... first|7B|13B
"""
import collections, glob, json, os, sys, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = sys.argv[1]; D = os.environ.get("P1_VERDICTS") or os.path.join(P1, "results", "fact check December 27"); FIG = os.environ.get("P1_OUTDIR") or os.path.join(P1, "figures"); MM = ("fable", "sonnet"); V = ("ok", "doubtful", "wrong")
if W == "verdicts":
    key = json.load(open(os.path.join(P1, "results", "cache", "fc-key", "key.json"), encoding="utf8")); R = json.load(open(os.path.join(P1, "figures", "p1-supp-table1-rows.json"), encoding="utf8")); got = {m: {} for m in MM}
    for m in MM:
        for k in (1, 2, 3):
            L = [l.rstrip("\n").split("\t") for l in open(os.path.join(D, f"{m} - list {k}.tsv"), encoding="utf8") if l.strip()]; assert L[0][:3] == ["id", "fact1", "fact2"], L[0]
            for r in L[1:]: assert r[0] in key and key[r[0]]["list"] == k and r[1] in V and r[2] in V and r[0] not in got[m], r; got[m][r[0]] = (r[1], r[2], r[3] if len(r) > 3 else "")
        assert set(got[m]) == set(key), m
    out = dict(control={}, counts={}, facts={}); pl = [i for i, d in key.items() if d["planted"]]; real = [i for i, d in key.items() if not d["planted"]]; assert len(pl) == 30 and len(real) == 677
    for m in MM: out["control"][m] = {k: sum(got[m][i][0] == "wrong" for i in pl if key[i]["planted"] == k) for k in ("answer", "hidden")}; out["counts"][m] = {f"prompt {j + 1}": dict(collections.Counter(got[m][i][j] for i in real)) for j in (0, 1)}
    for i in real:
        f = {m: got[m][i] for m in MM}
        if any(v != "ok" for m in MM for v in f[m][:2]): r = R[key[i]["row"]]; out["facts"][r["id"]] = dict(no=key[i]["row"] + 1, experiment=r["experiment"], name=r["name"], hidden=r["hidden"], p1=f"{r['p1']} [{r['a1']}]", p2=f"{r['p2']} [{r['a2']}]", **f)
    F = out["facts"]; out["S1"] = sorted(F); out["S2"] = sorted(n for n, f in F.items() if any("wrong" in f[m][:2] for m in MM)); out["both models"] = sorted(n for n, f in F.items() if all(any(v != "ok" for v in f[m][:2]) for m in MM)); json.dump(out, open(os.path.join(FIG, "p1-fact-check.json"), "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print("wrong facts found (of 15 with a wrong answer, 15 with a wrong hidden word):", out["control"]); print("verdicts on the 677 real facts:", out["counts"]); print("S1 leaves out", len(out["S1"]), "| S2 leaves out", len(out["S2"]), "| doubted by both models", len(out["both models"]))
    for n, f in sorted(F.items(), key=lambda q: q[1]["no"]): print(f"  no. {f['no']} {f['name']} -> {f['hidden']} | " + " | ".join(f"{m}: {f[m][0]}/{f[m][1]} {f[m][2][:150]}" for m in MM if f[m][:2] != ("ok", "ok")))
else:
    f = os.path.join(P1, "scripts", "p1_run510_analyze.py"); an = types.ModuleType("an"); an.__file__ = f; exec(compile(open(f, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); run = {"first": os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz"), "7B": os.path.join(P1, "results", "run 5.10", "7B", "p1-run510-7B.npz"), "13B": os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz")}[W]
    z = dict(np.load(run)); items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); rows = an.facts_table(z, items, lambda t: tk.decode([int(t)]), ""); C = json.load(open(os.path.join(FIG, "p1-fact-check.json"), encoding="utf8")); keep = {"all": rows, "S1": [d for d in rows if d["name"] not in set(C["S1"])], "S2": [d for d in rows if d["name"] not in set(C["S2"])]}; out = {}
    for lab, q in keep.items():
        r = an.analyse(q, lambda s: None); out[lab] = {k: r[k] for k in ("n", "topics", "third, itself", "third, either", "half, itself", "half, either", "tests", "pass")}; g = lambda k: f"{r[k]['hidden'][0]:.1f} / {r[k]['control'][0]:.1f}"; print(f"{W} {lab}: n {r['n']} | first third: hidden word / control words {g('third, itself')}, with planets {g('third, either')} | first half {g('half, itself')}, with planets {g('half, either')} | tests 1 to 6 passed: {r['pass']}", flush=True)
    json.dump(out, open(os.path.join(FIG, f"p1-fact-check-{W}.json"), "w"), indent=1)

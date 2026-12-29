"""
Paper 1, check of all 677 facts by Claude Fable 5.2 and Claude Sonnet 5.6 (27 Dec 2026), step 1: writes three lists (the same for both models) with new random numbers, without results, marks or experiment, plus 30 wrong facts as a positive control:
  15 x wrong answer (hidden word right, answer of another fact with the same question), 15 x wrong hidden word (hidden word AND answer of another fact with the same question). A wrong copy never stands in the same list as its original.
Lists: results/fact check December 27/list 1..3.txt; key (which number is which fact): outside the project, so that the checkers cannot meet it.      Run it with:  <python> -I scripts/p1_fact_check_lists.py
"""
import json, os, random, re, sys
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = json.load(open(os.path.join(P1, "figures", "p1-supp-table1-rows.json"), encoding="utf8")); OUT = os.path.join(P1, "results", "fact check December 27"); KEY = os.path.expanduser("~/Library/Caches/my-studies-tmp/p1/fc-key"); rnd = random.Random(20261227); N = len(R); assert N == 677 and not os.path.exists(os.path.join(OUT, "list 1.txt"))
low = lambda s: re.sub(r"[^a-z0-9]", "", s.lower()); ans = lambda r: {low(a) for a in r["a1"].split(";")}; q = lambda r: (r["topic"], " ".join(r["p1"].split()[:6])); order = list(range(N)); rnd.shuffle(order); part = {i: k % 3 for k, i in enumerate(order)}; items = [(part[i], dict(row=i, planted="", hidden=r["hidden"], name=r["name"], topic=r["topic"], p1=r["p1"], a1=r["a1"], p2=r["p2"], a2=r["a2"])) for i, r in enumerate(R)]
cand = order[:]; rnd.shuffle(cand); used, n = set(), {"answer": 0, "hidden": 0}
for i in cand:
    kind = "answer" if n["answer"] <= n["hidden"] else "hidden"
    if sum(n.values()) == 30: break
    r = R[i]; other = [s for s in R if q(s) == q(r) and low(s["hidden"]) != low(r["hidden"]) and not ans(s) & ans(r)]
    if not other or r["topic"] in used and rnd.random() < .5: continue
    s = rnd.choice(other); n[kind] += 1; used.add(r["topic"]); items.append(((part[i] + 1 + rnd.randrange(2)) % 3, dict(row=i, planted=kind, hidden=s["hidden"] if kind == "hidden" else r["hidden"], name=r["name"], topic=r["topic"], p1=r["p1"], a1=s["a1"], p2=r["p2"], a2=r["a2"])))
assert n == {"answer": 15, "hidden": 15}; ids = rnd.sample(range(1000, 9999), len(items)); os.makedirs(OUT, exist_ok=True); os.makedirs(KEY, exist_ok=True); key = {}
for k in range(3):
    L = [(ids[j], d) for j, (p, d) in enumerate(items) if p == k]; rnd.shuffle(L); key.update({str(i): dict(list=k + 1, **d) for i, d in L})
    open(os.path.join(OUT, f"list {k + 1}.txt"), "w", encoding="utf8").write("".join(f"ID {i} | topic: {d['topic']} | name: {d['name']} | hidden word: {d['hidden']}\n  1: {d['p1']} -> {d['a1']}\n  2: {d['p2']} -> {d['a2']}\n\n" for i, d in L)); print(f"list {k + 1}: {len(L)} items, planted {sum(bool(d['planted']) for _, d in L)}, both copies of a fact in one list: {len(L) - len({d['row'] for _, d in L})}")
json.dump(key, open(os.path.join(KEY, "key.json"), "w", encoding="utf8"), ensure_ascii=False, indent=0); print("examples of wrong facts:", [(d["name"], d["hidden"], d["a1"][:30]) for d in key.values() if d["planted"]][:6])

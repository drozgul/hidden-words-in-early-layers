"""
Paper 1, interactive HTML version of Table S1, step 1 (27 Dec 2026): for every fact and both models, what the J-lens shows in every layer. Writes figures/p1-table-s1-page.json (one record per line). Step 2: p1_table_s1_page.py
Record: n number, e experiment, t topic, h hidden word, k kind, c name, p prompts, a accepted answers, x marks, A the 7B model, B the 13B model.
Per model: ok = first prompt completed correctly; w = what the model wrote; v = one digit per layer, every token of the first prompt: 2 the hidden word itself is among the first ten words, 1 only a planet, 0 neither; l = the same for the last token alone; c = the same at the cue; v2, l2, c2 = the same for the second prompt, which does not need the hidden word (28 Dec 2026, wish of the second review); s = the planets shown in the first third of the layers with the first layer.
Same rules as in the paper: words and pieces of the prompt and words with the same first four letters as the hidden word are left out as planets.       Run it with:  <python> -I scripts/p1_table_s1_page_data.py
"""
import json, os, re, sys, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); f = os.path.join(P1, "scripts", "p1_name_page_data.py"); pg = types.ModuleType("pg"); pg.__file__ = f; exec(compile(open(f, encoding="utf8").read().split('if __name__ == "__main__" and "text" in sys.argv:')[0], f, "exec"), pg.__dict__)      # load() and dec() of the earlier page
X = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; R = json.load(open(os.path.join(P1, "figures", "p1-supp-table1-rows.json"), encoding="utf8")); let = lambda s: re.sub(r"[^a-z]", "", s.lower())
MARK = (("answer may be known without the hidden word", "a"), ("question points to the hidden word", "b"), ("second prompt may need the hidden word", "c"), ("another answer is possible", "d"), ("mentions a death", "e")); bad = []
def strips(m, x, old, c):
    """one digit per layer for prompt c (0 first, 1 second): every token, last token, cue; the rules are the same as in look()"""
    z = pg.load(m, old); num, stem = z["num"], z["stem"]; i = z["row"][(x["name"], c)]; a, b = int(z["offsets"][i]), int(z["offsets"][i + 1]); n = int(z["n_layers"]) - 1; h = num[let(x["hidden"])]; ban = np.zeros(len(stem), bool)
    for w in re.findall(r"[A-Za-z]+", x["sentences"][c].lower()):
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {pg.dec(t).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]) | (stem == stem[h]); planet = (z["near20"][:, :10] == h).any(1) & ~ban; top = z["top"][a:b][:, :n, :10]; pl = np.where(top >= 0, planet[np.where(top >= 0, top, 0)], False).any(2); sun = z["place"][a:b, :n] <= 10; cue = x["cue_tokens"][c]
    return ["".join("2" if u else "1" if v else "0" for u, v in zip(s, p)) for s, p in ((sun.any(0), pl.any(0)), (sun[-1], pl[-1]), (sun[cue].any(0), pl[cue].any(0)))]
def look(m, x, old):
    z = pg.load(m, old); num, F, stem = z["num"], z["forms"], z["stem"]; i = z["row"][(x["name"], 0)]; a, b = int(z["offsets"][i]), int(z["offsets"][i + 1]); n = int(z["n_layers"]) - 1; third = 11 if n == 31 else 13; h = num[let(x["hidden"])]; ban = np.zeros(len(stem), bool)
    for w in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()):
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {pg.dec(t).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]) | (stem == stem[h]); planet = (z["near20"][:, :10] == h).any(1) & ~ban; top = z["top"][a:b][:, :n, :10]; tt = z["top_token"][a:b][:, :n, :10]; pl = np.where(top >= 0, planet[np.where(top >= 0, top, 0)], False); sun = z["place"][a:b, :n] <= 10
    code = lambda s, p: "".join("2" if u else "1" if v else "0" for u, v in zip(s, p)); first = {}
    for l in range(third):
        for w, t in zip(top[:, l][pl[:, l]], tt[:, l][pl[:, l]]): first.setdefault(int(w), (l, pg.dec(t).strip()))
    ans = str(z["answer"][i]).strip().split("\n")[0]; ans = ans if len(ans) <= 44 else ans[:44].rsplit(" ", 1)[0] + " …"
    if pg.BAD.search(ans): bad.append((m, x["name"], ans))
    v1, l1, c1 = strips(m, x, old, 0); v2, l2, c2 = strips(m, x, old, 1); assert (v1, l1) == (code(sun.any(0), pl.any((0, 2))), code(sun[-1], pl[-1].any(1)))
    return dict(ok=int(z["ok"][i]), w=ans, v=v1, l=l1, c=c1, v2=v2, l2=l2, c2=c2, s=[[w, l] for l, w in sorted(first.values(), key=lambda q: (q[0], q[1].lower())) if len(w) > 2])
out = []
for n, r in enumerate(R, 1): x = X[r["id"]]; out.append(dict(n=n, e=r["experiment"], t=r["topic"], h=r["hidden"], k=x["kind"], c=r["name"], p=[r["p1"], r["p2"]], a=[r["a1"], r["a2"]], x="".join(a for t, a in MARK if t in r["marks"]) + ("f" if r["older"] else "") + ("g" if r["doubt"] else ""), A=look("7B", x, r["experiment"] == 1), B=look("13B", x, False)))
p = os.path.join(P1, "figures", "p1-table-s1-page.json"); open(p, "w", encoding="utf8").write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in out) + "\n]\n")
T = lambda m, e: [r for r in out if r[m]["ok"] and (e == 0 or r["e"] == e)]; pct = lambda q, f: round(100 * sum(map(f, q)) / len(q), 1)
for m, k, e, lab in (("A", 11, 2, "7B, second experiment"), ("A", 11, 1, "7B, first experiment"), ("B", 13, 0, "13B, all")): q = T(m, e); print(f"{lab}: n {len(q)} | Sun {pct(q, lambda r: '2' in r[m]['v'][:k])} | Sun or planet {pct(q, lambda r: r[m]['v'][:k].strip('0') != '')} | last token {pct(q, lambda r: '2' in r[m]['l'][:k])}")
x = next(r for r in out if "Vasco" in r["c"]); print("size", round(os.path.getsize(p) / 1e3), "KB\nexample:", json.dumps(x, ensure_ascii=False)[:1100]); print("answers to look at:", bad); print("most planets in one fact:", max(len(r[m]["s"]) for r in out for m in "AB"))

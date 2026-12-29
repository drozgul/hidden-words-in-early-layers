"""
Paper 1, version 6: second calculation of the new results of 27 Dec 2026, with plain loops and own rules, without the functions of the first programs.
  a  hidden word at the name in the first third: needed / not needed      b  what is shown first (planet, same layer, hidden word)      c  planet shown when the word is shown / not shown (hidden word)      d  J-lens and logit lens, first third (first experiment)
Run it with:  <python> -I scripts/p1_review_checks_second.py
"""
import json, os, re
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ST = os.path.dirname(P1); E = os.path.join(ST, "first-experiment"); tk = Tokenizer.from_file(os.path.join(ST, "OLMo-2-7B tokenizer", "tokenizer.json")); X = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; let = lambda s: "".join(c for c in s.lower() if "a" <= c <= "z"); good = []
def check(lab, mine, saved): e = max(abs(a - b) for a, b in zip(mine, saved)); good.append(e < .06); print(f"  {lab}: {[round(v, 1) for v in mine]} | first program {[round(v, 1) for v in saved]} | {'equal' if e < .06 else 'DIFFERENT'}")
for m in ("7B", "13B"):
    z = dict(np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz"))); form = [str(f) for f in z["forms"]]; N = int(z["n_layers"]); half, third = N // 2, 11 if N == 32 else 13; where = {}
    for i in range(len(z["name"])): where[str(z["name"][i]), int(z["cond"][i])] = i
    need, twin, first, box = [], [], {"planet": 0, "same": 0, "word": 0, "none": 0}, [[0, 0], [0, 0]]
    for name, x in X.items():
        i = where.get((name, 0))
        if i is None or z["ok"][i] != 1: continue
        for c, out in ((0, need), (1, twin)):
            j = where[name, c]; a = z["offsets"][j]; hit = False
            for t in x["cue_tokens"][c]:
                for l in range(third): hit |= z["place"][a + t, l] <= 10
            out.append(hit)
        a, b = z["offsets"][i], z["offsets"][i + 1]; sun = let(x["hidden"]); text = re.findall("[a-z]+", x["sentences"][0].lower()); no = set()
        for w in text: no |= {w, w + "s", w.rstrip("s")}
        begin = {p[:4] for p in (tk.decode([int(t)]).strip().lower() for t in z["token_ids"][a:b]) if p.isalpha() and p in set(form)}; begin.add(sun[:4]); s1 = p1 = None
        for l in range(half):
            for t in range(a, b):
                for w in z["top"][t, l, :10]:
                    if w < 0: continue
                    f = form[w]
                    if f == sun: s1 = l if s1 is None else s1
                    elif p1 is None and f not in no and f[:4] not in begin and any(k >= 0 and form[k] == sun for k in z["near20"][w, :10]): p1 = l
        first["none" if s1 is None and p1 is None else "planet" if s1 is None or (p1 is not None and p1 < s1) else "word" if p1 is None or s1 < p1 else "same"] += 1; box[s1 is not None][p1 is not None] += 1
    A, B = json.load(open(os.path.join(P1, "figures", f"p1-review-checks-2-{m}.json"))), json.load(open(os.path.join(P1, "figures", f"p1-review-checks-3-{m}.json"))); o = A["order, all tokens"]; q = A["name, first third: needed, not needed, difference"]; print(f"{m}: {len(need)} prompts")
    check("a  needed, not needed", [100 * np.mean(need), 100 * np.mean(twin)], [q[0][0], q[1][0]]); check("b  planet first, same layer, hidden word first, neither (numbers)", list(first.values()), [o["planet first"] + o["planet only"], o["same layer"], o["hidden word first"] + o["hidden word only"], o["neither"]])
    check("c  planet shown when the hidden word is shown, not shown", [100 * box[1][1] / sum(box[1]), 100 * box[0][1] / sum(box[0])], [B["hidden word"]["planet shown when the word itself is shown"][0], B["hidden word"]["planet shown when the word itself is not shown"][0]])
W = np.load(os.path.join(E, "data", "exp5-run59-words.npz")); lut = W["lut"]; form = [str(f) for f in W["forms"]]; r = np.load(os.path.join(E, "results", "run 5.9", "exp5-run5.9-reading.npz")); nm, kd, ok, off, TJ, TL = r["name"], r["kind"], r["answer_ok"], r["offsets"], r["top_lens"], r["top_logit"]; J, L = [], []
for i in range(len(nm)):
    x = X.get(str(nm[i]))
    if x is None or x["set"] != "old59" or kd[i] != 0 or not ok[i]: continue
    sun = let(x["hidden"]); same = {t for t, k in enumerate(lut) if k >= 0 and form[k] == sun} if not J else None; f = lambda T: any(lut[t] >= 0 and form[lut[t]] == sun for t in T[off[i]:off[i + 1], :11, :10].ravel()); J.append(f(TJ)); L.append(f(TL))
S = json.load(open(os.path.join(P1, "figures", "p1-logit-lens-baseline.json"))); print(f"first experiment: {len(J)} prompts"); check("d  J-lens, logit lens", [100 * np.mean(J), 100 * np.mean(L)], [S["J-lens, first third, itself"]["hidden"][0], S["logit lens, first third, itself"]["hidden"][0]]); print("ALL EQUAL" if all(good) else "NOT EQUAL")

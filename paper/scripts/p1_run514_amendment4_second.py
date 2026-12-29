"""Paper 1, run 5.14: second calculation of test 26 (amendment 4) with separate code: plain loops for the data, one
regression with a column for every layer, and other random numbers. Compares with figures/p1-run514-amendment4.json.

Run it with:  <python> -I scripts/p1_run514_amendment4_second.py
"""
import json
import math
import os
import random
import re

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
TOK = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
FIRST = json.load(open(os.path.join(P1, "figures", "p1-run514-amendment4.json"), encoding="utf8"))
LAST = {"7B": 21, "13B": 24}


def split(text):
    return re.sub("[^0-9a-z\u00c0-\uffff]+", " ", text.lower()).split()


def position(text, answers):
    words, found = split(text), []
    for a in map(split, answers):
        found += [i for i in range(len(words)) if a and words[i:i + len(a)] == a]
    return min(found) if found else None


bad = 0
for model, first in FIRST.items():
    z = {k: v for k, v in np.load(os.path.join(P1, "results", "run 5.14", f"p1-run514-{model}-exchange-first.npz")).items()}
    c = {k: v for k, v in np.load(os.path.join(P1, "results", "run 5.14", f"p1-run514-{model}-cue.npz")).items()}
    words, measured = [str(w) for w in c["words"]], [int(k) for k in z["measured"]]
    number = {str(f): i for i, (f, p) in enumerate(zip(c["fact"], c["prompt"])) if str(p) == "first"}
    cue = {p["fact"]: set(p["cue"]) for p in IN["prompts"] if p["prompt"] == "first"}
    single = {}
    for i in range(len(z["kind"])):
        if str(z["kind"][i]) == "full" and z["first"][i] == z["last"][i] and abs(z["dose"][i] - 2) < 1e-6 and str(z["where"][i]) == "cue":
            single[int(z["first"][i])] = i
    rows = []                                                # (topic, layer, shown, log2 of the length, partner's answer)
    for k, (fact, partner) in enumerate(zip(map(str, z["fact"]), map(str, z["partner"]))):
        own, other = IN["facts"][fact]["answers"][0], IN["facts"][partner]["answers"][0]
        text = lambda i: TOK.decode([int(t) for t in z["tokens"][k, i]], skip_special_tokens=False)
        if IN["facts"][fact]["set"] != "second" or position(text(0), own) is None:
            continue
        for layer in range(LAST[model] + 1):
            seen = 0
            for r in range(c["first_row"][number[fact]], c["first_row"][number[fact] + 1]):
                if int(c["token"][r]) in cue[fact]:
                    a, b = np.searchsorted(c["pair_row"], [r, r + 1])
                    seen |= any(words[c["pair_word"][q]] == IN["facts"][fact]["hidden"] and c["place"][layer, q] <= 10
                                for q in range(a, b))
            t = text(single[layer])
            a, b = position(t, own), position(t, other)
            length = float(z["moved"][k, measured.index(single[layer]), layer])
            rows.append((IN["facts"][fact]["topic"], layer, int(seen), math.log2(length), int(b is not None and (a is None or b < a))))
    topics = sorted({r[0] for r in rows})
    layers = LAST[model] + 1
    X = np.zeros((len(rows), layers + 2))
    for n, r in enumerate(rows):
        X[n, r[1]], X[n, layers], X[n, layers + 1] = 1, r[2], r[3]
    y = np.array([r[4] for r in rows], float)
    group = {t: [n for n, r in enumerate(rows) if r[0] == t] for t in topics}
    A = {t: X[g].T @ X[g] for t, g in group.items()}
    B = {t: X[g].T @ y[g] for t, g in group.items()}
    solve = lambda names: float(np.linalg.solve(sum(A[t] for t in names), sum(B[t] for t in names))[layers]) * 100
    generator = random.Random(77)
    draws = sorted(solve([generator.choice(topics) for _ in topics]) for _ in range(6000))
    mine = [solve(topics), draws[30], draws[5969]]
    passed = mine[0] >= 15 and mine[1] > 0
    fine = abs(mine[0] - first["value"][0]) < .06 and max(abs(p - q) for p, q in zip(mine[1:], first["value"][1:])) < 2.5
    fine = fine and passed == first["passed"] and len(rows) == first["n"] * layers
    bad += not fine
    print(model, "equal" if fine else "DIFFERENT", [round(v, 1) for v in mine], first["value"], passed)
print("ALL VALUES EQUAL" if not bad else f"{bad} DIFFERENCES")

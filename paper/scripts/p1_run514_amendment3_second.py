"""Paper 1, run 5.14: second calculation of the tests 20 to 25 (amendment 3) with separate code (plain loops, no
module of core/). Compares its values with figures/p1-run514-amendment3.json.

Run it with:  <python> -I scripts/p1_run514_amendment3_second.py
"""
import json
import os
import random
import re

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
TOK = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
FIRST = json.load(open(os.path.join(P1, "figures", "p1-run514-amendment3.json"), encoding="utf8"))
SENSORY = {"7B": 21, "13B": 24}
LEAST = {"20": 20, "21": 10, "22": 20, "23": 10, "24": 20, "25": 10}


def words_only(text):
    return " ".join(re.sub("[^0-9a-z\u00c0-\uffff]+", " ", text.lower()).split())


def position(text, answers):
    """Number of the first word of the first accepted answer, or None."""
    words, found = words_only(text).split(), []
    for answer in answers:
        a = words_only(answer).split()
        found += [i for i in range(len(words) - len(a) + 1) if a and words[i:i + len(a)] == a]
    return min(found) if found else None


def before(text, own, other):
    """1 if an answer of `other` is written and no answer of `own` stands before it."""
    a, b = position(text, own), position(text, other)
    return int(b is not None and (a is None or b < a))


def resample(rows):
    """rows = list of (topic, difference): mean and 99% limits in percent, topics drawn with replacement."""
    groups = {}
    for topic, value in rows:
        groups.setdefault(topic, []).append(value)
    names, generator, means = sorted(groups), random.Random(5), []
    sums = {n: (sum(v), len(v)) for n, v in groups.items()}
    for _ in range(8000):
        drawn = [sums[names[int(generator.random() * len(names))]] for _ in names]
        means.append(sum(s for s, _ in drawn) / sum(c for _, c in drawn))
    means.sort()
    return [100 * sum(v for _, v in rows) / len(rows), 100 * means[40], 100 * means[7959]]


bad = 0
for model in FIRST:
    last = SENSORY[model]
    data = {}
    for prompt in ("first", "second"):
        file = f"p1-run514-{model}-exchange-{prompt}.npz"
        data[prompt] = {k: v for k, v in np.load(os.path.join(P1, "results", "run 5.14", file)).items()}

    def condition(prompt, kind, dose, first=0, end=last):
        """Number of a condition; controls are found through the exchange that they belong to."""
        z, full = data[prompt], None
        for i in range(len(z["kind"])):
            if (str(z["kind"][i]), int(z["first"][i]), int(z["last"][i]), str(z["where"][i])) == ("full", first, end, "cue") \
                    and abs(float(z["dose"][i]) - dose) < 1e-6:
                full = i
        if kind == "full":
            return full
        return [i for i in range(len(z["kind"])) if str(z["kind"][i]) == kind and int(z["like"][i]) == full][0]

    def text(prompt, k, i):
        return TOK.decode([int(t) for t in data[prompt]["tokens"][k, i]], skip_special_tokens=False)

    def answers(name, column):
        return IN["facts"][name]["answers"][column]

    use = {}
    for column, prompt in enumerate(("first", "second")):
        use[prompt] = [(k, str(f), str(p)) for k, (f, p) in enumerate(zip(data[prompt]["fact"], data[prompt]["partner"]))
                       if IN["facts"][str(f)]["set"] == "second"
                       and position(text(prompt, k, 0), answers(str(f), column)) is not None]
    topic = lambda f: IN["facts"][f]["topic"]
    rows = {}
    for test, one, two in (("20", "full", "control"), ("21", "without", "control"), ("24", "full", "logit")):
        i, j = condition("first", one, 1.0), condition("first", two, 1.0)
        rows[test] = [(topic(f), before(text("first", k, i), answers(f, 0), answers(p, 0))
                       - before(text("first", k, j), answers(f, 0), answers(p, 0))) for k, f, p in use["first"]]
    # test 22: the answer that belongs to the second control word
    question, bank = {}, {}
    for m in IN["pairs"]:
        for q in IN["pairs"][m]:
            for name in (q["fact"], q["partner"]):
                bank.setdefault((q["question"], IN["facts"][name]["hidden"].lower()), set()).update(answers(name, 0))
    mine = {q["fact"]: (q["question"], q["control"][1].lower()) for q in IN["pairs"][model]}
    i, j = condition("first", "control", 2.0), condition("first", "random", 2.0)
    rows["22"] = [(topic(f), before(text("first", k, i), answers(f, 0), bank[mine[f]])
                   - before(text("first", k, j), answers(f, 0), bank[mine[f]])) for k, f, p in use["first"] if mine[f] in bank]
    # test 23: one layer only
    z = {k: v for k, v in np.load(os.path.join(P1, "results", "run 5.14", f"p1-run514-{model}-cue.npz")).items()}
    words = [str(w) for w in z["words"]]
    number = {str(f): i for i, (f, p) in enumerate(zip(z["fact"], z["prompt"])) if str(p) == "first"}
    cue = {p["fact"]: set(p["cue"]) for p in IN["prompts"] if p["prompt"] == "first"}
    single = [condition("first", "full", 2.0, layer, layer) for layer in range(last + 1)]
    rows["23"] = []
    for k, f, p in use["first"]:
        yes, no = [], []
        for layer in range(last + 1):
            seen = False
            for r in range(z["first_row"][number[f]], z["first_row"][number[f] + 1]):
                if int(z["token"][r]) in cue[f]:
                    a, b = np.searchsorted(z["pair_row"], [r, r + 1])
                    seen |= any(words[z["pair_word"][q]] == IN["facts"][f]["hidden"] and z["place"][layer, q] <= 10
                                for q in range(a, b))
            (yes if seen else no).append(before(text("first", k, single[layer]), answers(f, 0), answers(p, 0)))
        if yes and no:
            rows["23"].append((topic(f), sum(yes) / len(yes) - sum(no) / len(no)))
    i, j = condition("second", "full", 2.0), condition("second", "random", 2.0)
    rows["25"] = [(topic(f), int(position(text("second", k, i), answers(f, 1)) is None)
                   - int(position(text("second", k, j), answers(f, 1)) is None)) for k, f, p in use["second"]]
    print(model)
    for test in sorted(rows):
        r, name = resample(rows[test]), next(n for n in FIRST[model] if n.startswith(test))
        t = FIRST[model][name]
        passed = r[0] >= LEAST[test] and r[1] > 0
        fine = abs(r[0] - t["value"][0]) < .06 and max(abs(a - b) for a, b in zip(r[1:], t["value"][1:])) < 2.5
        fine = fine and passed == t["passed"] and len(rows[test]) == t["n"]
        bad += not fine
        print("  ", "equal    " if fine else "DIFFERENT", name[:70], [round(v, 1) for v in r], t["value"], passed)
print("ALL VALUES EQUAL" if not bad else f"{bad} DIFFERENCES")

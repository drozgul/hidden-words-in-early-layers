"""Paper 1, run 5.14: second calculation of the tests 14 to 19 with separate code (plain loops, no module
of core/). Written before the run. Compares its values with figures/p1-run514-analysis.json.

Run it with:  <python> -I scripts/p1_run514_second.py ["<folder with the results>"]
"""
import json
import os
import random
import re
import sys

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P1, "results", "run 5.14")
RESULT = os.path.join(FOLDER if len(sys.argv) > 1 else os.path.join(P1, "figures"), "p1-run514-analysis.json")
IN = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
TOK = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
FIRST = json.load(open(RESULT))
END = {"7B": (10, 21), "13B": (12, 24)}                     # last layer of the first third, of the sensory layers
bad = 0


def compare(name, mine, theirs, passed_mine, passed_theirs):
    """The mean must be equal; the limits come from other random numbers and may differ a little."""
    global bad
    fine = abs(mine[0] - theirs[0]) < 0.06 and max(abs(a - b) for a, b in zip(mine[1:], theirs[1:])) < 2.5
    fine = fine and passed_mine == passed_theirs
    bad += not fine
    print("  ", "equal    " if fine else "DIFFERENT", name, [round(x, 1) for x in mine], theirs, passed_mine)


def resample(rows, level):
    """rows = list of (group, value). Mean and limits in percent, groups drawn with replacement."""
    groups = {}
    for group, value in rows:
        groups.setdefault(group, []).append(value)
    names, generator, means = sorted(groups), random.Random(99), []
    for _ in range(6000):
        total = count = 0
        for _ in names:
            values = groups[names[int(generator.random() * len(names))]]
            total += sum(values)
            count += len(values)
        means.append(total / count)
    means.sort()
    tail = (100 - level) / 200
    values = [v for _, v in rows]
    return [100 * sum(values) / len(values), 100 * means[int(tail * 6000)], 100 * means[int((1 - tail) * 6000) - 1]]


def words_only(text):
    return " ".join(re.sub("[^0-9a-z\u00c0-\uffff]+", " ", text.lower()).split())


def position(text, answers):
    """Number of the first word of the first accepted answer, or None."""
    words, found = words_only(text).split(), []
    for answer in answers:
        a = words_only(answer).split()
        found += [i for i in range(len(words) - len(a) + 1) if a and words[i:i + len(a)] == a]
    return min(found) if found else None


def shown_at(z, words, prompt, wanted, tokens, last_layer):
    """Is the word among the first ten at one of these tokens in the layers 0 ... last_layer?"""
    r0, r1 = z["first_row"][prompt], z["first_row"][prompt + 1]
    for r in range(r0, r1):
        if int(z["token"][r]) in tokens:
            a, b = np.searchsorted(z["pair_row"], [r, r + 1])
            for k in range(a, b):
                if words[z["pair_word"][k]] in wanted and (z["place"][:last_layer + 1, k] <= 10).any():
                    return 1
    return 0


for model in FIRST:
    print(model)
    third, sensory = END[model]
    old = np.load(os.path.join(P1, "results", "run 5.10", model, f"p1-run510-{model}.npz"))
    main = [str(n) for n, c, ok in zip(old["name"], old["cond"], old["ok"]) if c == 0 and ok == 1]
    z = {k: v for k, v in np.load(os.path.join(FOLDER, f"p1-run514-{model}-cue.npz")).items()}
    words = [str(w) for w in z["words"]]
    number = {(str(f), str(p)): i for i, (f, p) in enumerate(zip(z["fact"], z["prompt"]))}
    cue = {(p["fact"], p["prompt"]): set(p["cue"]) for p in IN["prompts"]}
    value = {}
    for n in main:
        for kind in ("first", "cue alone", "first, long opening"):
            value[n, kind] = shown_at(z, words, number[n, kind], {IN["facts"][n]["hidden"]}, cue[n, kind], third)
    for test, kind in ((14, "cue alone"), (15, "first, long opening")):
        rows = [(IN["facts"][n]["topic"], value[n, kind] - value[n, "first"]) for n in main]
        r = resample(rows, 95)
        t = FIRST[model]["part 1"][f"test {test}"]
        compare(f"test {test}", r, t["value"], r[1] > -10 and r[2] < 10, t["passed"])
    z = {k: v for k, v in np.load(os.path.join(FOLDER, f"p1-run514-{model}-anthropic.npz")).items()}
    words, items, rows, against = [str(w) for w in z["words"]], {x["name"]: x for x in IN["anthropic"]}, [], []
    for i, name in enumerate(z["name"]):
        x = items[str(name)]
        if x["usable"]:
            a, b = x["cue"]
            at_cue = shown_at(z, words, i, set(x["words"]), set(range(a, b + 1)), third)
            at_end = shown_at(z, words, i, set(x["words"]), {len(x["ids"]) - 1}, third)
            rows.append((x["words"][0], at_cue - at_end))
            sentence = " " + words_only(TOK.decode(x["ids"], skip_special_tokens=False)) + " "
            others = [w for w in words if w not in x["words"] and f" {w} " not in sentence]
            share = sum(shown_at(z, words, i, {w}, set(range(a, b + 1)), third) for w in others) / len(others)
            against.append((x["words"][0], at_cue - share))
    r, q, t = resample(rows, 99), resample(against, 99), FIRST[model]["part 2"]["test 16"]
    both = r[0] >= 20 and r[1] > 0 and q[0] >= 20 and q[1] > 0
    compare("test 16", r, t["value"], both, t["passed"])
    compare("test 16, control words", q, t["minus_control_words"], both, t["passed"])

    # part 3: completions as text, one dictionary per condition
    arms = {}
    for column, prompt in enumerate(("first", "second")):
        z = {k: v for k, v in np.load(os.path.join(FOLDER, f"p1-run514-{model}-exchange-{prompt}.npz")).items()}
        for i in range(len(z["kind"])):
            like = int(z["like"][i])
            dose = float(z["dose"][like if like else i])
            key = (prompt, str(z["kind"][i]), int(z["first"][i]), int(z["last"][i]), dose, str(z["where"][i]))
            if key[2] != 0 or key[5] != "cue" or key[3] not in (-1, third, sensory):
                continue
            for k, (fact, partner) in enumerate(zip(z["fact"], z["partner"])):
                text = TOK.decode([int(t) for t in z["tokens"][k, i]], skip_special_tokens=False)
                own = position(text, IN["facts"][str(fact)]["answers"][column])
                other = position(text, IN["facts"][str(partner)]["answers"][column])
                arms[key + (str(fact),)] = (own is None, other is not None and (own is None or other < own))
    facts = sorted({k[-1] for k in arms})
    for letter, last in (("a", sensory), ("b", third)):
        def rows_of(prompt, kind, dose, what, new):
            out = []
            for f in facts:
                if arms[(prompt, "clean", 0, -1, 0.0, "cue", f)][0]:
                    continue                                 # the untouched run is wrong
                if (IN["facts"][f]["set"] == "second") == new:
                    a = arms[(prompt, kind, 0, last, dose, "cue", f)][what]
                    b = arms[(prompt, "control", 0, last, dose, "cue", f)][what]
                    out.append((IN["facts"][f]["topic"], int(a) - int(b)))
            return out

        def mean(rows):
            return 100 * sum(v for _, v in rows) / len(rows)

        def lost_share(prompt, dose, new):
            """Share of the prompts that lose their own answer under the exchange, in percent."""
            use = [f for f in facts if not arms[(prompt, "clean", 0, -1, 0.0, "cue", f)][0]
                   and (IN["facts"][f]["set"] == "second") == new]
            return 100 * sum(arms[(prompt, "full", 0, last, dose, "cue", f)][0] for f in use) / len(use)

        best, chosen = -1e9, None
        for dose in (0.5, 1.0, 2.0, 4.0):
            wanted, unwanted = mean(rows_of("first", "full", dose, 1, False)), lost_share("second", dose, False)
            if unwanted <= 10 and wanted > best + 1e-9:
                best, chosen = wanted, dose
        chosen = chosen or 1.0
        t = FIRST[model]["part 3"]
        print("   dose", letter, chosen, "equal" if chosen == t[f"dose {letter}"]["chosen"] else "DIFFERENT")
        bad += chosen != t[f"dose {letter}"]["chosen"]
        for test, prompt, kind, what, level, mark in ((17, "first", "full", 1, 99, 20),
                                                      (18, "first", "without", 1, 99, 10),
                                                      (19, "second", "full", 0, 95, None)):
            r = resample(rows_of(prompt, kind, chosen, what, True), level)
            passed = r[0] >= mark and r[1] > 0 if mark else r[2] < 10 and lost_share(prompt, chosen, True) <= 10
            compare(f"test {test}{letter}", r, t[f"test {test}{letter}"]["value"], passed,
                    t[f"test {test}{letter}"]["passed"])
print("ALL VALUES EQUAL" if not bad else f"{bad} DIFFERENCES")

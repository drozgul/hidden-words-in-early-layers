"""Paper 1, run 5.14: further values of the exchange, calculated after the review of version 6.43 (29 December 2026).

Promised in the plan: results by kind of question, and how far the state was moved. Proposed by the review: the three possible
outcomes, the first prompts that lost their own answer, the later sensory layers alone, and the same facts in test 14.
All values are exploratory.

Run it with:  <python> -I scripts/p1_run514_after_review.py
Writes        figures/p1-run514-after-review.json
"""
import json
import os
import sys

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
from core.analyse514 import SENSORY, SHOWN, THIRD, Reading, first_position  # noqa: E402

FOLDER = os.path.join(P1, "results", "run 5.14")
load = lambda *n: json.load(open(os.path.join(P1, *n), encoding="utf8"))
INPUTS, RESULT, MORE = load("data", "run 5.14", "run514-inputs.json"), load("figures", "p1-run514-analysis.json"), load("figures", "p1-run514-more.json")
FOURTH, FACTS = load("figures", "p1-run514-amendment4.json"), INPUTS["facts"]
TOKENIZER = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
PROMPTS = {(p["fact"], p["prompt"]): p for p in INPUTS["prompts"]}
decode = lambda ids: TOKENIZER.decode([int(t) for t in ids], skip_special_tokens=False)
percent = lambda marks: round(100 * float(np.mean(marks)), 1)
median = lambda values: round(100 * float(np.median(values)), 1)
out = {}
for model in ("7B", "13B"):
    z = dict(np.load(os.path.join(FOLDER, f"p1-run514-{model}-exchange-first.npz")))
    second = dict(np.load(os.path.join(FOLDER, f"p1-run514-{model}-exchange-second.npz")))
    last, third = SENSORY[model] - 1, THIRD[model] - 1
    question = {p["fact"]: p["question"] for p in INPUTS["pairs"][model]}

    def condition(kind, dose, end=last, first=0) -> int:
        full = int(np.flatnonzero((z["kind"] == "full") & (z["first"] == first) & (z["last"] == end) & (np.abs(z["dose"] - dose) < 1e-6)
                                  & (z["where"] == "cue"))[0])
        return full if kind == "full" else int(np.flatnonzero((z["kind"] == kind) & (z["like"] == full))[0])

    facts, partners = [str(f) for f in z["fact"]], [str(p) for p in z["partner"]]
    own = [first_position(decode(z["tokens"][n, 0]), FACTS[f]["answers"][0]) >= 0 for n, f in enumerate(facts)]
    use = [n for n, f in enumerate(facts) if own[n] and FACTS[f]["set"] == "second"]
    kept = [n for n, f in enumerate(facts) if FACTS[f]["set"] == "second"
            and first_position(decode(second["tokens"][n, 0]), FACTS[f]["answers"][1]) >= 0]

    def outcome(n, i) -> str:
        """partner, own or neither: the rule of the plan"""
        text = decode(z["tokens"][n, i])
        a, b = first_position(text, FACTS[facts[n]]["answers"][0]), first_position(text, FACTS[partners[n]]["answers"][0])
        return "partner" if b >= 0 and (a < 0 or b < a) else "own" if a >= 0 else "neither"

    entry = dict(n=len(use), topics=len({FACTS[facts[n]]["topic"] for n in use}), topics_second=len({FACTS[facts[n]]["topic"] for n in kept}))
    for dose in (1.0, 2.0):
        marks = [outcome(n, condition("full", dose)) for n in use]
        entry[f"outcomes, dose {dose:g}"] = {k: percent([m == k for m in marks]) for k in ("partner", "own", "neither")}
        table = RESULT[model]["part 3"][f"sensory layers | dose {dose}"]
        entry[f"own answer lost, dose {dose:g}"] = {k: table[k]["lost"][0] for k in ("exchange", "control", "random")}
        entry[f"control word, dose {dose:g}"] = {k: MORE[model]["control words"][f"sensory layers | dose {dose}"][v][0] for k, v in (
            ("exchange", "exchange, partner's answer"), ("control", "control move, answer of the second control word"))}
    # by kind of question (promised in the plan)
    groups = {"capital of a country": [n for n in use if question[facts[n]] == "capital of the country"],
              "capital of a US state": [n for n in use if "capital of the US state" in question[facts[n]] or question[facts[n]] == "capital of the state"]}
    groups["other questions"] = [n for n in use if not any(n in g for g in groups.values())]
    entry["questions"] = {}
    for name, g in groups.items():
        entry["questions"][name] = dict(n=len(g), **{f"{kind}, dose {dose:g}": percent([outcome(n, condition(kind, dose)) == "partner" for n in g])
                                                     for kind in ("full", "without") for dose in (1.0, 2.0)})
    # how far was the state moved at the last token of the cue? (length: planned move and length of the state)
    size = z["length"][use][:, :last + 1]
    share = np.median(size[:, :, 0] / size[:, :, 1], axis=0)
    line = {int(i): k for k, i in enumerate(z["measured"])}
    moved = lambda kind, dose: z["moved"][use][:, line[condition(kind, dose)], :last + 1]
    whole = [i for i in range(len(z["kind"])) if z["kind"][i] == "whole" and int(z["last"][i]) == last][0]
    apart = z["moved"][use][:, line[whole], :last + 1]
    apart = np.where(apart > 0, apart, np.nan)              # the last tokens of the two cues can be the same (layer 0)
    real = np.median(moved("full", 1.0) / size[:, :, 1], axis=0)                    # distance to the untouched state / length of this state
    entry["move"] = dict(real_first_layer=round(100 * float(real[0]), 1), real_last_layer=round(100 * float(real[-1]), 1),
                         real_at_dose_2=round(100 * float(np.median(moved("full", 2.0) / size[:, :, 1], axis=0)[-1]), 1), first_layer=round(100 * float(share[0]), 1), last_layer=round(100 * float(share[-1]), 1),
                         smallest=round(100 * float(share.min()), 1), largest=round(100 * float(share.max()), 1),
                         of_two_cues=[round(100 * float(v), 1) for v in np.nanmedian(moved("full", 1.0) / apart, axis=0)[[0, -1]]],
                         without_answers=median(moved("without", 1.0) / moved("full", 1.0)))
    # exchange in one layer; the later sensory layers alone
    curves = RESULT[model]["part 3"]["layer by layer"]
    entry["one layer, dose 1, largest"] = max(r["partner"][0] for r in curves["one layer | dose 1.0"])
    entry["only after the first third"] = {f"dose {d:g}": curves[f"from this layer on | dose {d}"][third + 1]["partner"][0] for d in (1.0, 2.0)}
    end = {"7B": 18, "13B": 20}[model]
    rows = [r for r in FOURTH[model]["by_layer"] if r["layer"] >= end]
    entry["last sensory layers"] = dict(layers=[end, last], shown=percent([v for r in rows for v in [1] * r["n_shown"] + [0] * (r["n"] - r["n_shown"])]),
                                        works_if_shown=round(sum(r["shown"] * r["n_shown"] for r in rows) / sum(r["n_shown"] for r in rows), 1))
    # test 14: the same facts?
    names = np.load(os.path.join(FOLDER, f"p1-run514-{model}-cue.npz"))
    reading, at = Reading(os.path.join(FOLDER, f"p1-run514-{model}-cue.npz")), {(str(f), str(k)): i for i, (f, k) in enumerate(zip(names["fact"], names["prompt"]))}
    run = np.load(os.path.join(P1, "results", "run 5.10", model, f"p1-run510-{model}.npz"))
    first = run["cond"] == 0
    main = sorted(str(n) for n, ok in zip(run["name"][first], run["ok"][first]) if ok and str(n) in FACTS and (model == "13B" or FACTS[str(n)]["set"] == "second"))

    def shown(fact, kind, stop) -> bool:
        tokens, words, place = reading.of(at[fact, kind])
        cue = np.isin(tokens, PROMPTS[fact, kind]["cue"])
        return bool((place[:stop, cue, words.index(FACTS[fact]["hidden"])] <= SHOWN).any())

    pairs = [(shown(f, "first", third + 1), shown(f, "cue alone", third + 1)) for f in main]
    entry["test 14, same result"] = percent([a == b for a, b in pairs])
    out[model] = entry
json.dump(out, open(os.path.join(P1, "figures", "p1-run514-after-review.json"), "w", encoding="utf8"), indent=1)
print(json.dumps(out, indent=1))

"""Paper 1, run 5.14: exploratory analyses that were written AFTER the results of the 7B model were known.

1  The control move writes two other words into the cue (for example Vietnam and Russia). How often does the model then
   give the answer that belongs to the second word (Moscow)? The answer is known when this word is the hidden word of
   another fact with the same kind of question.
2  Exchange in one layer only: is it stronger when the J-lens shows the hidden word at the cue in this layer?
3  What did the model write in the second prompts that lost their answer? (list)

Run it with:  <python> -I scripts/p1_run514_more.py
Writes        figures/p1-run514-more.json and results/run 5.14/p1-run514-second-prompts.tsv
"""
import collections
import json
import os
import sys

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
from core.analyse514 import SENSORY, THIRD, Arms, Study, first_position  # noqa: E402
from core.stats import interval  # noqa: E402

FOLDER = os.path.join(P1, "results", "run 5.14")
INPUTS = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
FACTS = INPUTS["facts"]
TOKENIZER = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
DOSES = (0.5, 1.0, 2.0, 4.0)


def decode(ids) -> str:
    return TOKENIZER.decode([int(t) for t in ids], skip_special_tokens=False)


def known_answers() -> dict:
    """(kind of question, hidden word) -> all accepted answers of the first prompts."""
    bank = collections.defaultdict(set)
    for rows in INPUTS["pairs"].values():
        for p in rows:
            for name in (p["fact"], p["partner"]):
                bank[p["question"], FACTS[name]["hidden"].lower()] |= set(FACTS[name]["answers"][0])
    return bank


def written(text: str, own: list[str], other) -> bool:
    """The other answer is written, and no own answer stands before it (the rule of the plan)."""
    a, b = first_position(text, own), first_position(text, sorted(other))
    return b >= 0 and (a < 0 or b < a)


def control_words(model: str, one: Arms, pairs: dict, bank: dict) -> dict:
    """Part 1."""
    result = {}
    use = [n for n, f in enumerate(one.facts) if one.right[n] and one.new[n]
           and (pairs[f]["question"], pairs[f]["control"][1].lower()) in bank]
    topics = one.topic[use]
    result["n"] = len(use)
    for block, last in (("sensory layers", SENSORY[model] - 1), ("first third", THIRD[model] - 1)):
        for d in DOSES:
            full = one.find("full", last, d)
            rows = {"control move": one.like("control", full), "random direction": one.like("random", full)}
            entry = {"exchange, partner's answer": interval(one.partner_written[use, full], topics)}
            for name, i in rows.items():
                marks = [written(decode(one.z["tokens"][n, i]), FACTS[one.facts[n]]["answers"][0],
                                 bank[pairs[one.facts[n]]["question"], pairs[one.facts[n]]["control"][1].lower()])
                         for n in use]
                entry[f"{name}, answer of the second control word"] = interval(np.array(marks, float), topics)
            result[f"{block} | dose {d}"] = entry
    return result


def readable_layers(model: str, study: Study, one: Arms) -> dict:
    """Part 2: the effect of an exchange in one layer, by what the J-lens shows at the cue in this layer."""
    path = os.path.join(FOLDER, f"p1-run514-{model}-cue.npz")
    from core.analyse514 import Reading
    z, names = Reading(path), np.load(path)
    at = {str(n): i for i, (n, k) in enumerate(zip(names["fact"], names["prompt"])) if str(k) == "first"}
    use = [n for n in range(len(one.facts)) if one.right[n] and one.new[n]]
    shown = []
    for n in use:
        fact = one.facts[n]
        tokens, words, place = z.of(at[fact])
        cue = np.isin(tokens, study.ids[fact, "first"]["cue"])
        shown.append((place[:, cue, words.index(FACTS[fact]["hidden"])] <= 10).any(1))
    shown = np.array(shown)                                 # [facts, layers]
    topics, result = one.topic[use], {}
    for d in (1.0, 2.0):
        effect = np.array([one.partner_written[use, one.find("full", layer, d, first=layer)]
                           for layer in range(SENSORY[model])], float).T
        s = shown[:, :SENSORY[model]]
        for name, mask in (("shown in this layer", s), ("not shown in this layer", ~s)):
            for part, stop in (("sensory layers", SENSORY[model]), ("first third", THIRD[model])):
                m = mask[:, :stop]
                keep = m.any(1)
                mean = np.array([effect[k, :stop][m[k]].mean() for k in np.flatnonzero(keep)])
                result[f"dose {d} | {part} | {name}"] = [*interval(mean, topics[keep]), int(keep.sum()), int(m.sum())]
        both = s.any(1) & (~s).any(1)
        gap = np.array([effect[k][s[k]].mean() - effect[k][~s[k]].mean() for k in np.flatnonzero(both)])
        result[f"dose {d} | shown minus not shown, same prompts"] = [*interval(gap, topics[both]), int(both.sum())]
    return result


def second_prompts(model: str, two: Arms) -> list[list[str]]:
    """Part 3: every second prompt whose answer was lost at dose 1 or 2 (exchange in all sensory layers)."""
    rows = []
    for d in (1.0, 2.0):
        i = two.find("full", SENSORY[model] - 1, d)
        c, r = two.like("control", i), two.like("random", i)
        for n, fact in enumerate(two.facts):
            if two.right[n] and two.new[n] and two.lost[n, i]:
                prompt = next(p for p in INPUTS["prompts"] if p["fact"] == fact and p["prompt"] == "second")
                partner = str(two.z["partner"][n])
                rows.append([model, f"{d:g}", decode(prompt["ids"]), FACTS[fact]["hidden"], FACTS[partner]["hidden"],
                             *[decode(two.z["tokens"][n, k]).replace("\n", " ").strip() for k in (0, i, c, r)]])
    return rows


def main() -> None:
    bank, out, lost = known_answers(), {}, []
    study = Study(INPUTS, decode, {})
    for model in ("7B", "13B"):
        path = os.path.join(FOLDER, f"p1-run514-{model}-exchange-")
        if not os.path.exists(path + "first.npz"):
            continue
        one, two = Arms(study, path + "first.npz", 0), Arms(study, path + "second.npz", 1)
        pairs = {p["fact"]: p for p in INPUTS["pairs"][model]}
        out[model] = {"control words": control_words(model, one, pairs, bank),
                      "one layer": readable_layers(model, study, one)}
        lost += second_prompts(model, two)
    json.dump(out, open(os.path.join(P1, "figures", "p1-run514-more.json"), "w", encoding="utf8"), indent=1)
    head = ["model", "dose", "second prompt", "hidden word", "partner's hidden word", "untouched", "after the exchange",
            "after the control move", "after a random move"]
    with open(os.path.join(FOLDER, "p1-run514-second-prompts.tsv"), "w", encoding="utf8") as file:
        file.write("\n".join("\t".join(r) for r in [head, *lost]) + "\n")
    print(json.dumps(out, indent=0)[:4200], "\n", len(lost), "second prompts in the list")


if __name__ == "__main__":
    main()

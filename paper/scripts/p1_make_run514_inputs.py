"""Paper 1, run 5.14: makes the inputs of the three experiments (all prompts as token numbers).

Part 1  the cue alone, and both prompts after a long neutral opening (677 facts)
Part 2  Anthropic's 93 two-step prompts, with the cue marked by three raters (majority)
Part 3  pairs of facts with the same question for the exchange of the hidden word

Run it with:  <python> -I scripts/p1_make_run514_inputs.py
Writes        data/run 5.14/run514-inputs.json, run514-partners.tsv, run514-anthropic-cues.tsv
"""
import collections
import json
import os
import re

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(P1, "data", "run 5.14")
TOK = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
VOCABULARY = 100278
SEED = 514

# three neutral openings of different length; none of them hints at a kind of thing
OPENINGS = ["Fact: The next topic is",
            "Fact: The next topic on this short list is",
            "Fact: The next topic on this short list of things to read about is"]
PARAGRAPH = ("This is a short list of facts. Each fact is written in one sentence, and the sentences do "
             "not belong together. Their order has no meaning. Please read every sentence slowly and "
             "carefully before you go on to the next one.\n\n")

# the same question = the same step from the hidden word to the answer; everything else is left out
SAME_QUESTION = [
    ("capital of the country", r"The capital( city)? of the (country|island)\b"),
    ("capital of the US state", r"The capital( city)? of the (US )?state\b"),
    ("country with this capital", r"The country whose capital is the city"),
    ("country of the city", r"The country (of the city|that controls the city)"),
    ("currency of the country", r"The currency of the country"),
    ("US state of the city", r"The US state (of|with) the city"),
    ("language of the country", r"The language .*\bcountry\b"),
    ("river of the city", r"The river (that flows )?through the city"),
    ("birth country of the person", r"The country where .* was born is"),
    ("birth state of the person", r"The US state where .* was born is"),
    ("US state of the company", r"The US state of the company"),
    ("country of the company", r"The country (of the company|that is the home of the company)"),
    ("country that grows most of it", r"The country that grows"),
    ("continent of the wild animal", r"The continent that is (the wild )?home"),
    ("sound of the animal", r"The sound that is made by"),
    ("chemical symbol", r"The chemical symbol of the (metal|gas)"),
    ("first name of the person", r"The first name of the (president|leader|man) "),
    ("first name of the founder", r"The first name of the (famous )?founder of the company"),
    ("month of the holiday", r"The month of the holiday"),
    ("holy building of the religion", r"The holy building of the religion"),
    ("day of prayer in the building", r"The day of the week on which most people"),
    ("place of the planet", r"The place, counted from the sun, of the planet"),
    ("color of the fruit", r"The color of the fruit"),
    ("number of legs of the animal", r"The number of legs of the animal"),
    ("food of the animal", r"The food that is (most )?loved"),
    ("sense of the organ", r"The sense (of|that belongs to) the organ"),
]
# words whose token names two places or a place and a person: they are not used as a partner
TWO_MEANINGS = {"dakota", "carolina", "congo", "korea", "washington", "georgia"}


def encode(text: str) -> list[int]:
    return TOK.encode(text, add_special_tokens=False).ids


def letters(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


def forms_of_all_tokens() -> dict[str, list[int]]:
    """Word (small letters) -> all tokens that are this word, with or without a space or capitals."""
    forms = collections.defaultdict(list)
    for token in range(VOCABULARY):
        text = TOK.decode([token], skip_special_tokens=False)
        word = text.strip().lower()
        if word and (re.fullmatch(r"[a-z]+", word) or re.fullmatch(r"[0-9]+", word)):
            forms[word].append(token)
    return forms


def one_token(word: str) -> int:
    """The token of a hidden word: with a space in front, as written, else with other capitals."""
    for text in (word, word.capitalize(), word.lower(), word.upper()):
        ids = encode(" " + text)
        if len(ids) == 1:
            return ids[0]
    raise ValueError(word)


def question(sentence: str) -> str | None:
    text = sentence.removeprefix("Fact: ").strip()
    return next((name for name, rule in SAME_QUESTION if re.match(rule, text)), None)


def correct_facts() -> dict[str, dict[str, bool]]:
    """Model -> fact -> did the model complete the first prompt correctly (runs 5.9 and 5.10)?"""
    result = {"7B": {}, "13B": {}}
    folder = os.path.join(P1, "results")
    files = [("7B", "run 5.9 with the program of run 5.10/p1-run510-7B.npz"),
             ("7B", "run 5.10/7B/p1-run510-7B.npz"), ("13B", "run 5.10/13B/p1-run510-13B.npz")]
    for model, name in files:
        z = np.load(os.path.join(folder, name))
        for fact, prompt, ok in zip(z["name"], z["cond"], z["ok"]):
            if prompt == 0:
                result[model][str(fact)] = bool(ok)
    return result


def make_prompts(facts: list[dict]) -> list[dict]:
    """The five prompts of every fact as token numbers, with the positions of the cue."""
    paragraph, rows, left_out = encode(PARAGRAPH), [], []
    for x in facts:
        first, second = (encode(s.rstrip(" ")) for s in x["sentences"][:2])
        cue = x["cue_tokens"][0]
        assert len(first) == x["n"][0] and cue == list(range(cue[0], cue[-1] + 1)), x["name"]
        rows.append(dict(fact=x["name"], prompt="first", ids=first, cue=cue))
        rows.append(dict(fact=x["name"], prompt="second", ids=second, cue=x["cue_tokens"][1]))
        for name, ids, place in (("first, long opening", first, cue),
                                 ("second, long opening", second, x["cue_tokens"][1])):
            text = PARAGRAPH + x["sentences"][0 if name[0] == "f" else 1].rstrip(" ")
            assert encode(text) == paragraph + ids, x["name"]
            rows.append(dict(fact=x["name"], prompt=name, ids=paragraph + ids,
                             cue=[k + len(paragraph) for k in place]))
        cue_ids = [first[k] for k in cue]
        cue_text = TOK.decode(cue_ids, skip_special_tokens=False)
        best = min(OPENINGS, key=lambda o: (abs(len(encode(o)) - cue[0]), len(o)))
        alone = encode(best + (cue_text if cue_text.startswith(" ") else " " + cue_text))
        if alone[-len(cue_ids):] != cue_ids:
            left_out.append(x["name"])
            continue
        start = len(alone) - len(cue_ids)
        rows.append(dict(fact=x["name"], prompt="cue alone", ids=alone,
                         cue=list(range(start, len(alone)))))
    print("cue alone: left out because of other tokens:", len(left_out), left_out[:8])
    return rows


def make_pairs(facts: list[dict], correct: dict, forms: dict) -> dict[str, list[dict]]:
    """For every model: facts with a partner (same question, other hidden word, other answer)."""
    pairs = {}
    for model in ("7B", "13B"):
        rng = np.random.default_rng([SEED, len(model)])
        usable = [x for x in facts if correct[model].get(x["name"]) and question(x["sentences"][0])]
        pairs[model] = []
        for x in usable:
            own = {letters(a) for a in x["answers"][0]}
            second = {letters(a) for a in x["answers"][1]}

            def fits(y, taken=()):
                other = {letters(a) for a in y["answers"][0]}
                if letters(y["hidden"]) in TWO_MEANINGS or second & (other | {letters(y["hidden"])}):
                    return False
                return (y["set"] == x["set"] and y["hidden"] != x["hidden"] and not own & other
                        and question(y["sentences"][0]) == question(x["sentences"][0])
                        and y["hidden"] not in taken)

            partners = [y for y in usable if fits(y)]
            if not partners:
                continue
            partner = partners[rng.integers(len(partners))]
            given = {letters(a) for a in partner["answers"][0]}
            others = [y for y in facts if y["hidden"] not in (x["hidden"], partner["hidden"])
                      and question(y["sentences"][0]) == question(x["sentences"][0])
                      and not (given | own) & {letters(a) for a in y["answers"][0]}]
            words = sorted({y["hidden"] for y in others})
            if len(words) < 2:
                words = sorted({y["hidden"] for y in facts if y["family"] == x["family"]}
                               - {x["hidden"], partner["hidden"]})
            if len(words) < 2:
                continue
            control = [words[k] for k in rng.permutation(len(words))[:2]]
            pairs[model].append(dict(fact=x["name"], partner=partner["name"], control=control,
                                     question=question(x["sentences"][0])))
    return pairs


def make_anthropic(forms: dict) -> list[dict]:
    """The 93 prompts with the cue of the majority of the three raters.

    Usable: the hidden word is one token in OLMo-2 and does not stand in the prompt.
    """
    items = json.load(open(os.path.join(OUT, "lens-eval-multihop.json"), encoding="utf8"))
    items = items if isinstance(items, list) else next(v for v in items.values() if isinstance(v, list))
    folder = os.path.join(OUT, "cue lists")
    raters = []
    for name in ("rater 1 - Opus 5.6.tsv", "rater 2 - Fable 5.2.tsv", "rater 3 - Sonnet 5.6.tsv"):
        lines = open(os.path.join(folder, name), encoding="utf8").read().splitlines()
        raters.append({q[0]: (q[1], q[2]) for q in (line.split("\t") for line in lines if line)})
    rows, table = [], ["name\tcue\tkind\traters with this end\traters with this kind"]
    for x in items:
        prompt = x["prompt"].rstrip(" ")
        votes = [r[x["name"]] for r in raters]
        ends = [prompt.index(cue) + len(cue) for cue, _ in votes]
        end = collections.Counter(ends).most_common(1)[0]
        kind = collections.Counter(k for _, k in votes).most_common(1)[0]
        if end[1] == 1:                                    # three different ends: the middle one
            end = (sorted(ends)[1], 1)
        cues = collections.Counter(c for (c, _), e in zip(votes, ends) if e == end[0])
        cue = min(cues, key=lambda c: (-cues[c], len(c)))  # the most common cue, then the shortest
        code = TOK.encode(prompt, add_special_tokens=False)
        last = max(k for k, (a, b) in enumerate(code.offsets) if a < end[0])
        first = min(k for k, (a, b) in enumerate(code.offsets) if b > end[0] - len(cue))
        words = [w.lower() for w in x["intermediates"] if w.lower() in forms
                 and (len(encode(" " + w)) == 1 or not w.isalpha())]
        in_prompt = any(re.search(rf"\b{re.escape(w)}\b", prompt, re.I) for w in x["intermediates"])
        usable = any(len(encode(" " + w)) == 1 for w in x["intermediates"]) and not in_prompt
        assert last < len(code.ids) - 1, x["name"]
        rows.append(dict(name=x["name"], ids=code.ids, cue=[first, last], kind=kind[0], usable=usable,
                         words=words, target=x["target"]))
        table.append(f"{x['name']}\t{cue}\t{kind[0]}\t{end[1]}\t{kind[1]}")
    open(os.path.join(OUT, "run514-anthropic-cues.tsv"), "w", encoding="utf8").write("\n".join(table) + "\n")
    good = [r for r in rows if r["usable"]]
    print("Anthropic's prompts:", len(rows), "| usable:", len(good),
          "| names or keywords:", sum(r["kind"] == "K" for r in good),
          "| descriptions:", sum(r["kind"] == "C" for r in good))
    return rows


def main() -> None:
    data = json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]
    forms = forms_of_all_tokens()
    correct = correct_facts()
    prompts = make_prompts(data)
    pairs = make_pairs(data, correct, forms)
    facts = {}
    for x in data:
        single = [a for a in x["answers"][0] if letters(a) in forms and re.fullmatch(r"[A-Za-z]+", a)]
        facts[x["name"]] = dict(
            set="second" if x["set"] == "new" else "first", topic=x["family"],
            hidden=letters(x["hidden"]), hidden_token=one_token(x["hidden"]),
            answers=[x["answers"][0], x["answers"][1]], answer_words=[letters(a) for a in single],
            answer_tokens=[sorted({encode(" " + a)[0] for a in x["answers"][c]}) for c in (0, 1)])
        if len(encode(" " + x["hidden"])) > 1:
            print("other form of the hidden word:", x["name"], repr(TOK.decode([one_token(x["hidden"])])))
    topics = collections.defaultdict(set)
    for f in facts.values():
        topics[f["topic"]] |= {f["hidden"], *f["answer_words"]}
    anthropic = make_anthropic(forms)
    words = sorted(set().union(*topics.values()) | {w for r in anthropic for w in r["words"]})
    inputs = dict(prompts=prompts, facts=facts, pairs=pairs, anthropic=anthropic,
                  topics={t: sorted(v) for t, v in topics.items()},
                  words={w: forms[w] for w in words}, paragraph_tokens=len(encode(PARAGRAPH)),
                  openings=[len(encode(o)) for o in OPENINGS])
    json.dump(inputs, open(os.path.join(OUT, "run514-inputs.json"), "w", encoding="utf8"),
              ensure_ascii=False, separators=(",", ":"))
    lines = ["model\texperiment\tquestion\tfact\thidden word\tpartner\tits hidden word\tanswer\t"
             "answer of the partner\tcontrol words"]
    for model, rows in pairs.items():
        for r in rows:
            a, b = facts[r["fact"]], facts[r["partner"]]
            lines.append("\t".join([model, a["set"], r["question"], r["fact"], a["hidden"], r["partner"],
                                    b["hidden"], a["answers"][0][0], b["answers"][0][0],
                                    ", ".join(r["control"])]))
        new = [r for r in rows if facts[r["fact"]]["set"] == "second"]
        print(model, "pairs:", len(rows), "| first experiment (to choose the dose):", len(rows) - len(new),
              "| second experiment (tests):", len(new), "| topics in the tests:",
              len({facts[r["fact"]]["topic"] for r in new}))
        print("   ", collections.Counter(r["question"] for r in new).most_common(8))
    open(os.path.join(OUT, "run514-partners.tsv"), "w", encoding="utf8").write("\n".join(lines) + "\n")
    count = collections.Counter(p["prompt"] for p in prompts)
    print("prompts:", dict(count), "| paragraph:", inputs["paragraph_tokens"], "tokens | openings:",
          inputs["openings"], "| words:", len(words), "| file:",
          round(os.path.getsize(os.path.join(OUT, "run514-inputs.json")) / 1e6, 2), "MB")


if __name__ == "__main__":
    main()

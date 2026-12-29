"""Paper 1: data of the interactive page "Change the hidden word" (third experiment, run 5.14).

For every pair of facts (pairs whose first prompt the untouched model did not complete correctly are marked with w = 1; the
page does not offer them, but their second prompts belong to Tables S39 and S40):
  what the model wrote after the exchange, the control move and the random move (all strengths, both ranges of layers),
  what it wrote after an exchange in one layer only (strength 2), and
  in which layers the J-lens showed the hidden word at the cue in five prompts.
Also the 80 usable two-step prompts by Anthropic, and averages over all prompts.

Run it with:  <python> -I scripts/p1_exchange_page_data.py
Writes        figures/p1-exchange-page.json
"""
import json
import os
import re
import sys

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
from core.analyse514 import SENSORY, SHOWN, THIRD, Reading, first_position  # noqa: E402

FOLDER = os.path.join(P1, "results", "run 5.14")
INPUTS = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
RESULT = json.load(open(os.path.join(P1, "figures", "p1-run514-analysis.json"), encoding="utf8"))
FACTS, TOPICS = INPUTS["facts"], INPUTS["topics"]
TOKENIZER = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
PROMPTS = {(p["fact"], p["prompt"]): p for p in INPUTS["prompts"]}
KINDS = ("first", "second", "cue alone", "first, long opening", "second, long opening")
DOSES = (0.5, 1.0, 2.0, 4.0)
FULL = {"Zealand": "New Zealand", "Saudi": "Saudi Arabia", "Francisco": "San Francisco", "Jersey": "New Jersey", "Vegas": "Las Vegas",
        "Orleans": "New Orleans", "Rio": "Rio de Janeiro"}          # names of two words, of which the model reads one token


def decode(ids) -> str:
    return TOKENIZER.decode([int(t) for t in ids], skip_special_tokens=False)


def pieces(ids) -> list[str]:
    return [decode([t]) for t in ids]


def shown_word(fact: str) -> str:
    """The hidden word as it is written in the vocabulary: Italy, owl."""
    word = decode([FACTS[fact]["hidden_token"]]).strip()
    return FULL.get(word, word)


def bank() -> dict:
    """(kind of question, hidden word) -> all accepted answers (as in p1_run514_more.py)."""
    known = {}
    for rows in INPUTS["pairs"].values():
        for p in rows:
            for name in (p["fact"], p["partner"]):
                known.setdefault((p["question"], FACTS[name]["hidden"].lower()), []).extend(
                    a for a in FACTS[name]["answers"][0] if a not in known.get((p["question"], FACTS[name]["hidden"].lower()), []))
    return known


def short(text: str, answers: list[str]) -> str:
    """The first sentence of what the model wrote; all eight tokens, if the answer stands behind the first sentence."""
    text = text.split("<|endoftext|>")[0]
    cut = re.split(r"(?<!St)\.(?=\s|$)|\n", text.strip())[0].strip()
    if first_position(text, answers) >= 0 and first_position(cut, answers) < 0:
        cut = " ".join(text.split())
    return cut or " ".join(text.split())


def mask(layers) -> int:
    """True/False for every layer -> one number (bit 0 = layer 0)."""
    return int(sum(1 << i for i, on in enumerate(layers) if on))


def one_model(model: str, known: dict) -> tuple[dict, set]:
    pairs = {p["fact"]: p for p in INPUTS["pairs"][model]}
    files = [dict(np.load(os.path.join(FOLDER, f"p1-run514-{model}-exchange-{k}.npz"))) for k in ("first", "second")]
    reading = Reading(os.path.join(FOLDER, f"p1-run514-{model}-cue.npz"))
    names = np.load(os.path.join(FOLDER, f"p1-run514-{model}-cue.npz"))
    at = {(str(f), str(k)): i for i, (f, k) in enumerate(zip(names["fact"], names["prompt"]))}

    def condition(z, kind, last, dose, first=0) -> int:
        """Number of a condition; control and random moves belong to an exchange (like)."""
        full = int(np.flatnonzero((z["kind"] == "full") & (z["first"] == first) & (z["last"] == last)
                                  & (np.abs(z["dose"] - dose) < 1e-6) & (z["where"] == "cue"))[0])
        return full if kind == "full" else int(np.flatnonzero((z["kind"] == kind) & (z["like"] == full))[0])

    def seen(fact: str, kind: str) -> np.ndarray:
        """In which layers does the J-lens show the hidden word at the cue?"""
        tokens, words, place = reading.of(at[fact, kind])
        cue = np.isin(tokens, PROMPTS[fact, kind]["cue"])
        return (place[:, cue, words.index(FACTS[fact]["hidden"])] <= SHOWN).any(1)

    depth = reading.place.shape[0]
    line = [{int(i): k for k, i in enumerate(z["measured"])} for z in files]

    def at_the_end(z, n, i, where) -> list | None:
        """Layers in which the J-lens shows the own and the new hidden word at the last token (measured for exchange and control)."""
        if i not in where:
            return None
        return [mask(z["place"][n, where[i], :, 1, w] <= SHOWN) for w in (0, 1)]

    grid = [(kind, last, d) for last in (SENSORY[model] - 1, THIRD[model] - 1) for kind in ("full", "control", "random") for d in DOSES]
    columns = [[condition(z, *g) for g in grid] for z in files]
    single = [condition(files[0], "full", layer, 2.0, first=layer) for layer in range(depth)]
    rows, used = [], set()
    for n, fact in enumerate(map(str, files[0]["fact"])):
        partner = str(files[0]["partner"][n])
        assert str(files[1]["fact"][n]) == fact and pairs[fact]["partner"] == partner
        own, other = FACTS[fact]["answers"], FACTS[partner]["answers"][0]
        wrong = first_position(decode(files[0]["tokens"][n, 0]), own[0]) < 0
        control = pairs[fact]["control"]
        third = known.get((pairs[fact]["question"], control[1].lower()), [])
        texts: list[str] = []

        def entry(tokens, answers, more, is_first) -> list[int]:
            """[number of the text, outcome]: 0 own answer, 1 partner's answer, 2 another text, 3 answer of the control word"""
            text = decode(tokens)
            a = first_position(text, answers)
            outcome = 0 if a >= 0 else 2
            if is_first:
                b = first_position(text, other)
                if b >= 0 and (a < 0 or b < a):
                    outcome = 1
                elif more:
                    c = first_position(text, third) if third else -1
                    if c >= 0 and (a < 0 or c < a):
                        outcome = 3
            t = short(text, {0: answers, 1: other, 3: third}.get(outcome, []))
            if t not in texts:
                texts.append(t)
            return [texts.index(t), outcome]

        first = [entry(files[0]["tokens"][n, 0], own[0], False, True)]
        first += [entry(files[0]["tokens"][n, c], own[0], g[0] == "control", True) for c, g in zip(columns[0], grid)]
        layers = [entry(files[0]["tokens"][n, c], own[0], False, True) for c in single]
        second = [entry(files[1]["tokens"][n, 0], own[1], False, False)]
        second += [entry(files[1]["tokens"][n, c], own[1], False, False) for c in columns[1]]
        ends = [[at_the_end(z, n, i, where) for i in [0, *cols]] for z, where, cols in zip(files, line, columns)]
        rows.append(dict(l=ends, f=fact, p=partner, k=[FULL.get(c, c) for c in control], q=third[0] if third else "", x=texts, r=first,
                         s=second, y=layers, g=[mask(seen(fact, k)) for k in KINDS], **({"w": 1} if wrong else {})))
        used |= {fact, partner}
    # averages over the prompts of the paper (220 and 433 facts): percentage for every layer
    right = {str(f) for f in main_facts(model)}
    average = {k: [round(100 * float(v), 1) for v in np.mean([seen(f, k) for f in sorted(right)], axis=0)] for k in KINDS}
    part = RESULT[model]["part 1"]
    totals = {k: [part[f"{k} | {b}"]["hidden"][0] for b in ("first third", "sensory layers")] for k in KINDS}
    assert part["n"] == len(right)
    return dict(depth=depth, sensory=SENSORY[model], third=THIRD[model], pairs=rows, average=average, totals=totals, n=len(right)), used


def main_facts(model: str) -> set:
    """The facts of the main analysis (first prompt completed correctly in run 5.10)."""
    z = np.load(os.path.join(P1, "results", "run 5.10", model, f"p1-run510-{model}.npz"))
    first = z["cond"] == 0
    names = {str(n) for n, ok in zip(z["name"][first], z["ok"][first]) if ok}
    return {n for n in names if n in FACTS and (model == "13B" or FACTS[n]["set"] == "second")}


def by_anthropic() -> tuple[list, dict]:
    """The 80 usable two-step prompts: layers in which the hidden word is shown at the cue and at the last token."""
    rows, summary = [], {}
    readings = {}
    for model in ("7B", "13B"):
        path = os.path.join(FOLDER, f"p1-run514-{model}-anthropic.npz")
        readings[model] = (Reading(path), {str(n): i for i, n in enumerate(np.load(path)["name"])})
    for p in INPUTS["anthropic"]:
        if not p["usable"]:
            continue
        row = dict(t=pieces(p["ids"]), c=p["cue"], k=p["kind"], h=p["words"], a=p["target"], m={})
        for model, (z, at) in readings.items():
            i = at[p["name"]]
            tokens, words, place = z.of(i)
            columns = [words.index(w) for w in p["words"]]
            seen = (place[:, :, columns] <= SHOWN).any(2)   # [layers, tokens]
            inside = (tokens >= p["cue"][0]) & (tokens <= p["cue"][1])
            last = tokens == len(p["ids"]) - 1
            row["m"][model] = [mask(seen[:, inside].any(1)), mask(seen[:, last].any(1)),
                               int(first_position(decode(z.answer[i]), [p["target"]]) >= 0)]
        rows.append(row)
    for model in ("7B", "13B"):
        summary[model] = {k: [RESULT[model]["part 2"][k][f"{place} | {b}"][0] for place in ("cue", "last token")
                              for b in ("first third", "sensory layers")] for k in ("all", "names", "descriptions")}
    return rows, summary


def main() -> None:
    known, out, used = bank(), {"models": {}}, set()
    for model in ("7B", "13B"):
        out["models"][model], more = one_model(model, known)
        used |= more
    out["facts"] = {}
    for f in sorted(used):
        a, b = PROMPTS[f, "first"], PROMPTS[f, "second"]
        out["facts"][f] = dict(t=pieces(a["ids"]), c=[a["cue"][0], a["cue"][-1]], u=pieces(b["ids"]), d=[b["cue"][0], b["cue"][-1]],
                               h=shown_word(f), a=FACTS[f]["answers"][0][0], e=2 if FACTS[f]["set"] == "second" else 1,
                               o=decode(PROMPTS[f, "cue alone"]["ids"]))
    out["anthropic"], out["anthropic_summary"] = by_anthropic()
    first = next(iter(out["facts"]))
    long = PROMPTS[first, "first, long opening"]["ids"]
    out["paragraph"] = decode(long[:INPUTS["paragraph_tokens"]]).strip()
    target = os.path.join(P1, "figures", "p1-exchange-page.json")
    json.dump(out, open(target, "w", encoding="utf8"), ensure_ascii=False, separators=(",", ":"))
    print(os.path.getsize(target), "bytes;", {m: len(out["models"][m]["pairs"]) for m in out["models"]}, "pairs;", len(out["facts"]),
          "facts;", len(out["anthropic"]), "prompts by Anthropic")


if __name__ == "__main__":
    main()

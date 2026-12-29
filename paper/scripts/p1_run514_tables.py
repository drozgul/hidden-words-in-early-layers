"""Paper 1, run 5.14 ("third experiment"): the tables of the paper, made from figures/p1-run514-analysis.json.

Every function returns (title, head, rows, widths). No number is typed by hand.

Run it with:  <python> -I scripts/p1_run514_tables.py ["<analysis file>"]      prints all tables as text
"""
import json
import os
import sys

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILE = os.path.join(P1, "figures", "p1-run514-analysis.json")
DOSES = ("0.5", "1.0", "2.0", "4.0")
BLOCKS = (("a", "sensory layers", "all sensory layers"), ("b", "first third", "first third"))
KINDS = (("exchange", "Exchange of the hidden word"),
         ("without", "Without the directions of the answers"),
         ("only", "Only the directions of the answers"),
         ("control", "Control move between two other words"),
         ("random", "Random direction"),
         ("logit", "Directions of the logit lens"),
         ("place", "The same move before the cue"))


def one(value: float) -> str:
    """One digit after the point, with a true minus sign."""
    return f"{value:.1f}".replace("-0.0", "0.0").replace("-", "−")


def ci(value) -> str:
    """Mean and interval."""
    return f"{one(value[0])} ({one(value[1])} to {one(value[2])})"


def pair(entry: dict) -> str:
    """Hidden word with its interval / control words."""
    return f"{ci(entry['hidden'])} / {one(entry['control'][0])}"


def strength(dose: float) -> str:
    """1.0 -> 1, 0.5 -> 0.5"""
    return f"{dose:g}"


def planned_tests(data: dict):
    """Main text: tests 14 to 19."""
    models = list(data)
    rows = []

    def row(number, text, mark, cells, passed):
        rows.append([number, text, mark, *[c for pair_ in cells for c in pair_], "; ".join(passed)])

    def passed(name, part="part 3"):
        return ["yes" if data[m][part][name]["passed"] else "no" for m in models]

    for number, text, a in ((14, "At the cue, first third: cue alone minus first prompt (equality)", "cue alone"),
                            (15, "At the cue, first third: after a paragraph minus first prompt (equality)",
                             "first, long opening")):
        cells = [(f"{one(data[m]['part 1'][f'{a} | first third']['hidden'][0])} / "
                  f"{one(data[m]['part 1']['first | first third']['hidden'][0])}",
                  ci(data[m]["part 1"][f"test {number}"]["value"])) for m in models]
        row(str(number), text, "CI within ±10", cells, passed(f"test {number}", "part 1"))
    for text, key, b in (("Prompts by Anthropic, first third: at the cue minus at the last token", "value",
                          "last token | first third"),
                         ("Prompts by Anthropic, first third: at the cue, hidden word minus control words",
                          "minus_control_words", "cue | first third | control")):
        cells = [(f"{one(data[m]['part 2']['all']['cue | first third'][0])} / "
                  f"{one(data[m]['part 2']['all'][b][0])}", ci(data[m]["part 2"]["test 16"][key])) for m in models]
        row("16", text, "≥ 20", cells, passed("test 16", "part 2"))
    for number, text, mark, kind, column in (
            (17, "Partner’s answer: exchange minus control move", "≥ 20", "exchange", "partner"),
            (18, "The same, exchange without the directions of the answers", "≥ 10", "without", "partner"),
            (19, "Answer of the second prompt lost: exchange minus control move", "CI below 10", "exchange",
             "lost_second")):
        for letter, block, name in BLOCKS:
            cells, doses = [], []
            for m in models:
                part = data[m]["part 3"]
                dose = part[f"dose {letter}"]["chosen"]
                table = part[f"{block} | dose {float(dose)}"]
                doses.append(strength(dose))
                cells.append((f"{one(table[kind][column][0])} / {one(table['control'][column][0])}",
                              ci(part[f"test {number}{letter}"]["value"])))
            text_dose = f"dose {doses[0]}" if len(set(doses)) == 1 else f"doses {' and '.join(doses)}"
            row(f"{number}{letter}", f"{text}; {name}, {text_dose}", mark, cells, passed(f"test {number}{letter}"))
    head = ["", "Test", "Pass mark"] + [f"{m}: {x}" for m in models for x in ("values", "difference")]
    head.append(f"Passed ({'; '.join(models)})")
    counts = lambda k: "; ".join(str(data[m]["part 3"]["n of the tests"][k]) for m in models)
    title = ("The planned tests of the third experiment. Values: the two percentages that are compared. Difference: "
             "percentage points with 99% CIs (95% CIs in tests 14, 15 and 19). In test 19, at most 10% of the answers "
             f"could be lost under the exchange. Number of prompts ({'; '.join(models)}): "
             + "; ".join(str(data[m]["part 1"]["n"]) for m in models) + " in tests 14 and 15, "
             + "; ".join(str(data[m]["part 2"]["all"]["n"]) for m in models) + " in test 16, "
             + f"{counts(0)} in tests 17 and 18, and {counts(1)} in test 19.")
    return title, head, rows, None


def without_a_question(data: dict):
    """Supplement: the cue alone and after a paragraph."""
    names = (("first", "First prompt (needs the hidden word)"), ("second", "Second prompt (does not need it)"),
             ("cue alone", "Cue alone, no question"),
             ("first, long opening", "First prompt after a paragraph of 46 tokens"),
             ("second, long opening", "Second prompt after this paragraph"))
    rows = [[text] + [pair(data[m]["part 1"][f"{key} | {part}"]) for m in data
                      for part in ("first third", "sensory layers")] for key, text in names]
    for key, text in (("cue alone minus first prompt", "Difference: cue alone minus first prompt"),
                      ("long opening minus first prompt", "Difference: first prompt with minus without the paragraph"),
                      ("long opening minus second prompt",
                       "Difference: second prompt with the paragraph minus without")):
        rows.append([text] + [ci(data[m]["part 1"][f"{key} | {part}"]) for m in data
                              for part in ("first third", "sensory layers")])
    for key, text in (("next word likely", "First prompt, hidden word is a likely next word"),
                      ("next word not likely", "First prompt, hidden word is no likely next word")):
        rows.append([text] + ["{}, n = {}".format(ci(v[:3]), v[3]) for m in data for part in
                              ("first third", "sensory layers") for v in [data[m]["part 1"][f"{key} | {part}"]]])
    head = ["Prompt"] + [f"{m}: {part}" for m in data for part in ("first third", "sensory layers")]
    title = ("The hidden word at the cue without a question and later in a text ("
             + "; ".join(f"{m} model: {data[m]['part 1']['n']} facts" for m in data)
             + "). Percentages of the prompts with 95% CIs / control words. Differences: percentage points.")
    return title, head, rows, None


def prompts_by_anthropic(data: dict):
    """Supplement: test 16 in detail."""
    rows = []
    ranges = ("first third", "sensory layers", "all layers")
    for key, text in (("all", "All usable prompts"), ("completed correctly", "Completed correctly"),
                      ("names", "Cue is a name or a keyword"), ("descriptions", "Cue is a description")):
        counts = "; ".join(str(data[m]["part 2"][key]["n"]) for m in data)
        rows.append([f"{text} (n = {counts})"] + [""] * (len(ranges) * len(data)))
        for spot, name in (("cue", "At the cue"), ("end of the cue", "At the last token of the cue"),
                           ("last token", "At the last token of the prompt")):
            rows.append([name] + [f"{ci(data[m]['part 2'][key][f'{spot} | {part}'])} / "
                                  f"{one(data[m]['part 2'][key][f'{spot} | {part} | control'][0])}"
                                  for m in data for part in ranges])
    head = ["Prompts and place"] + [f"{m}: {part}" for m in data for part in ranges]
    title = ("The hidden word in the two-step prompts by Anthropic. Percentages of the prompts in which it was among "
             "the first ten words (95% CI) / control words. n: number of prompts"
             + (f" ({'; '.join(data)})." if len(data) > 1 else "."))
    return title, head, rows, None


def all_conditions(data: dict, model: str):
    """Supplement: every condition of the exchange for one model."""
    part, rows = data[model]["part 3"], []
    for _, block, name in BLOCKS:
        rows.append([f"Exchange in {'the ' if block == 'first third' else ''}{name}"
                     f"{' of the layers' if block == 'first third' else ''}"] + [""] * 8)
        for kind, text in KINDS:
            tables = [part[f"{block} | dose {d}"][kind] for d in DOSES]
            rows.append([text] + [one(t["partner"][0]) for t in tables]
                        + [one(t["lost_second"][0]) if "lost_second" in t else "–" for t in tables])
        whole = part[f"{block} | whole state"]
        rows.append(["Complete state of the partner’s cue", "–", one(whole["partner"][0]), "–", "–",
                     "–", one(whole["lost_second"][0]), "–", "–"])
    head = ["Condition"] + [f"Partner, dose {strength(float(d))}" for d in DOSES]
    head += [f"Lost, dose {strength(float(d))}" for d in DOSES]
    n = part["n of the tests"]
    title = (f"All conditions of the exchange at the cue ({model} model, facts of the second experiment). Partner: "
             f"percentage of the first prompts (n = {n[0]}) in which the model wrote the answer of the partner. "
             f"Lost: percentage of the second prompts (n = {n[1]}) in which the model no longer wrote a "
             "correct answer. –: not measured.")
    return title, head, rows, None


def other_places(data: dict):
    """Supplement: every token, and the workspace layers."""
    rows = []
    for where, text in (("every token | workspace layers", "Every token, workspace layers"),
                        ("cue | workspace layers", "Cue, workspace layers"),
                        ("every token | sensory layers", "Every token, sensory layers"),
                        ("every token | all lens layers", "Every token, all layers of the lens")):
        for d in ("1.0", "2.0"):
            entries = [data[m]["part 3"][f"{where} | dose {d}"] for m in data]
            rows.append([f"{text}, dose {strength(float(d))}"]
                        + [ci(e[k]) for e in entries for k in ("partner", "lost_second")])
    head = ["Tokens and layers"] + [f"{m}: {x}" for m in data for x in ("partner’s answer", "second prompt lost")]
    title = ("The exchange at other tokens and in other layers (facts of the second experiment). The first two rows use "
             "the tokens and the layers of Gurnee et al. (2026). Percentages with 95% CIs.")
    return title, head, rows, None


def words_at_the_last_token(data: dict):
    """Supplement: which hidden word does the lens show after the exchange?"""
    rows = []
    for spot, name in (("end of the cue", "At the last token of the cue"), ("last token", "At the last token of the prompt")):
        rows.append([name] + [""] * (2 * len(data)))
        for state, text in (("untouched", "Untouched"), ("exchange", "After the exchange"),
                            ("control", "After the control move")):
            cells = []
            for m in data:
                part = data[m]["part 3"]
                dose = float(part["dose a"]["chosen"])
                key = state if state == "untouched" else f"{state}, dose {dose}"
                table = part["hidden words at the last token"]
                cells += [ci(table[f"{key} | {spot} | {w}"]) for w in ("own hidden word", "hidden word of the partner")]
            rows.append([text] + cells)
    head = ["Place and condition"] + [f"{m}: {w}" for m in data for w in ("own hidden word", "partner’s hidden word")]
    title = ("Words that the J-lens showed after the exchange in all sensory layers (first prompts, facts of the second "
             "experiment, "
             + ", ".join(f"dose {strength(data[m]['part 3']['dose a']['chosen'])} in the {m} model" for m in data)
             + "). Percentages of the prompts in which the word was among the first ten words in any layer, with 95% CIs.")
    return title, head, rows, None


def everything(data: dict) -> list:
    """All tables in the order of the paper."""
    tables = [planned_tests(data), without_a_question(data), prompts_by_anthropic(data)]
    tables += [all_conditions(data, m) for m in data]
    return tables + [other_places(data), words_at_the_last_token(data)]


if __name__ == "__main__":
    results = json.load(open(sys.argv[1] if len(sys.argv) > 1 else FILE, encoding="utf8"))
    for title, head, rows, _ in everything(results):
        assert {len(r) for r in rows} == {len(head)}, title
        print("\n" + title)
        for r in [head, *rows]:
            print("  " + " | ".join(r))

"""Paper 1, run 5.14 ("third experiment"): the tables of the paper, made from figures/p1-run514-analysis.json.

Every function returns (title, head, rows, widths). No number is typed by hand.

Run it with:  <python> -I scripts/p1_run514_tables.py ["<analysis file>"]      prints all tables as text
"""
import json
import os
import re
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
             "percentage points with 99% CIs (95% CIs in tests 14, 15 and 19). Tests 16 to 18 were passed if the difference reached the pass "
             "mark and its CI lay above 0. In test 19, at most 10% of the answers "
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


SHORT = {"exchange": "Exchange", "without": "Without answers", "only": "Only answers", "control": "Control move", "random": "Random move",
         "logit": "Logit lens", "place": "Before the cue"}


def all_conditions(data: dict, model: str):
    """Supplement: every condition of the exchange for one model."""
    part, rows = data[model]["part 3"], []
    for _, block, name in BLOCKS:
        rows.append([f"{name[0].upper()}{name[1:]}"] + [""] * 12)
        for kind, text in KINDS:
            tables = [part[f"{block} | dose {d}"][kind] for d in DOSES]
            rows.append([SHORT[kind]] + [one(t["partner"][0]) for t in tables] + [one(t["lost"][0]) for t in tables]
                        + [one(t["lost_second"][0]) if "lost_second" in t else "–" for t in tables])
        whole = part[f"{block} | whole state"]
        rows.append(["Complete state", *[c for k in ("partner", "lost", "lost_second")
                                                             for c in ("–", one(whole[k][0]), "–", "–")]])
    head = ["Condition"] + [f"{name} {strength(float(d))}" if d == DOSES[0] else strength(float(d))
                            for name in ("Partner", "Own lost", "Second lost") for d in DOSES]
    n = part["n of the tests"]
    title = (f"All conditions of the exchange at the cue ({model} model, facts of the second experiment), by dose (0.5, 1, 2 and 4). Partner: "
             f"percentage of the first prompts (n = {n[0]}) in which the model wrote the answer of the partner. Own lost: percentage of the same "
             "prompts in which it no longer wrote its own correct answer. "
             f"Second lost: percentage of the second prompts (n = {n[1]}) in which it no longer wrote a "
             "correct answer. Without answers, only answers: exchange without, or only along, the directions of the answers. Logit lens: the "
             "directions of this lens. Before the cue: the same move at the tokens before the cue. Complete state: the state of the cue was taken "
             "from the prompt of the partner. –: not measured.")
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
    states = [("untouched", "Untouched")] + [(f"{kind}, dose {float(d)}", f"{text}, dose {d}") for kind, text in
                                             (("exchange", "Exchange"), ("control", "Control move")) for d in ("0.5", "1", "2")]
    for spot, name in (("end of the cue", "At the last token of the cue"), ("last token", "At the last token of the prompt")):
        rows.append([name] + [""] * (2 * len(data)))
        for key, text in states:
            rows.append([text] + [ci(data[m]["part 3"]["hidden words at the last token"][f"{key} | {spot} | {w}"]) for m in data
                                  for w in ("own hidden word", "hidden word of the partner")])
    head = ["Place and condition"] + [f"{m}: {w}" for m in data for w in ("own hidden word", "partner’s hidden word")]
    title = ("Words that the J-lens showed after the exchange in all sensory layers (first prompts, facts of the second experiment). "
             "Percentages of the prompts in which the word was among the first ten words in any layer, with 95% CIs.")
    return title, head, rows, None


def kinds_of_question(review: dict):
    """Supplement: the answer of the partner by the kind of the question."""
    columns = [("full", "exchange"), ("without", "without the directions of the answers")]
    rows = [[f"{name[0].upper()}{name[1:]}", *[c for m in review for c in (
        str(review[m]["questions"][name]["n"]), *[one(review[m]["questions"][name][f"{k}, dose {d}"]) for k, _ in columns for d in (1, 2)])]]
            for name in ("capital of a country", "capital of a US state", "other questions")]
    head = ["Question"] + [f"{m}: {x}" for m in review for x in ("n", "exchange, dose 1", "dose 2", "without answers, dose 1", "dose 2")]
    title = ("The answer of the partner by the kind of the question (exchange in all sensory layers, first prompts, facts of the second experiment). "
             "Percentages of the prompts. Without answers: exchange without the directions of the answers. Exploratory analysis.")
    return title, head, rows, None


def further_tests(third: dict, fourth: dict):
    """Main text: tests 20 to 26, planned for the 13B model after the results of the 7B model."""
    texts = {"20": ("Partner’s answer, dose 1: exchange minus control move", "≥ 20"),
             "21": ("The same, exchange without the directions of the answers", "≥ 10"),
             "22": ("Answer of the second control word, dose 2: control move minus random move", "≥ 20"),
             "23": ("Partner’s answer, exchange in one layer, dose 2: layers of a prompt that show the hidden word minus its "
                    "other layers", "≥ 10"),
             "24": ("Partner’s answer, dose 1: directions of the J-lens minus directions of the logit lens", "≥ 20"),
             "25": ("Answer of the second prompt lost, dose 2: exchange minus random move", "≥ 10")}
    rows = []
    for number, (text, mark) in texts.items():
        entry = {m: next(v for k, v in third[m].items() if k.startswith(number)) for m in third}
        cells = [c for m in third for c in (f"{one(entry[m]['shares'][0])} / {one(entry[m]['shares'][1])}",
                                            ci(entry[m]["value"]))]
        rows.append([number, text, mark, *cells, verdict_13b(entry)])
    cells = [c for m in third for c in ("–", ci(fourth[m]["value"]))]
    rows.append(["26", "Partner’s answer, exchange in one layer, dose 2: prompts that show the hidden word in this layer minus "
                 "prompts that do not, with moves of the same length", "≥ 15", *cells, verdict_13b(fourth)])
    head = ["", "Test", "Pass mark"] + [f"{m}: {x}" for m in third for x in ("values", "difference")] + ["Passed (13B)"]
    number = lambda k: "; ".join(str(next(v for name, v in third[m].items() if name.startswith(k))["n"]) for m in third)
    title = ("Seven further tests of the exchange at the cue (facts of the second experiment; tests 20 to 22, 24 and 25: all "
             "sensory layers). They were suggested by the results of the 7B model, where they are exploratory, and were fixed "
             "before the 13B model was run. Values: the two percentages that are compared. Difference: percentage points with "
             "99% CIs. A test was passed if the difference reached the pass mark and its CI lay above 0. Test 26 is a regression and has no two "
             "values. Number of prompts (" + "; ".join(third) + "): " + ", ".join(
                 f"{number('20')} in tests 20, 21, 24 and 26" if k == "20" else f"{number(k)} in test {k}" for k in ("20", "22", "23", "25")) + ".")
    return title, head, rows, None


def verdict_13b(entry: dict) -> str:
    return ("yes" if entry["13B"]["passed"] else "no") if "13B" in entry else "not run yet"


def first_sentence(text: str) -> str:
    """The text of the model up to the end of its first sentence, with typographic quotation marks."""
    text = re.split(r"(?<!St)\.(?=\s|$)|\s{2,}", text.strip())[0].strip()
    return re.sub(r'"([^"]*)"', "“\\1”", text).replace('"', "“").replace(".”", "”")


def changed_second_prompts(file: str = os.path.join(P1, "results", "run 5.14", "p1-run514-second-prompts-and-answers.tsv"), dose: str = "2"):
    """Supplement: all second prompts that lost their answer at one dose."""
    with open(file, encoding="utf8") as f:
        head, *lines = [line.rstrip("\n").split("\t") for line in f]
    assert head[:5] == ["model", "dose", "second prompt", "hidden word", "partner's hidden word"] and head[-1] == "accepted answers", head
    plain = lambda t: " " + re.sub(r"[\W_]+", " ", t.lower()).strip() + " "
    rows = []
    for model, d, prompt, own, other, *texts, answers in lines:
        if d != dose:
            continue
        right = lambda t: any(plain(a) in plain(t) for a in answers.split("; "))
        texts = [t.split("<|endoftext|>")[0] for t in texts]
        cut = [first_sentence(t) for t in texts]
        if not right(cut[0]):                               # the accepted answer stands behind the first sentence: show all eight tokens
            cut = [re.sub(r"\s{2,}", " ", t).strip() for t in texts]
        assert right(texts[0]) and right(cut[0]) and not right(texts[1]), (prompt, texts, answers)
        rows.append([model, f"“{prompt.split('Fact: ', 1)[1]}”", f"{own.title()} to {other.title()}", *cut])
    title = (f"All second prompts that lost their answer after the exchange in all sensory layers at dose {dose} (facts of the second "
             "experiment). The text is what the model wrote (at most eight tokens, usually up to the end of the first sentence).")
    return title, ["Model", "Second prompt", "Exchange", "Untouched", "After the exchange", "After the control move",
                   "After a random move"], rows, None


def one_layer(fourth: dict):
    """Supplement: exchange in one layer, by what the J-lens shows at the cue in this layer."""
    depth = max(len(fourth[m]["by_layer"]) for m in fourth)
    value = lambda x: "–" if x is None else one(x)
    rows = []
    for layer in range(depth):
        cells = []
        for m in fourth:
            if layer < len(fourth[m]["by_layer"]):
                e = fourth[m]["by_layer"][layer]
                cells += [f"{one(100 * e['n_shown'] / e['n'])} ({e['n_shown']})", value(e["shown"]), value(e["not_shown"])]
            else:
                cells += ["–"] * 3
        rows.append([str(layer), *cells])
    head = ["Layer"] + [f"{m}: {x}" for m in fourth for x in ("hidden word shown, % (n)", "partner’s answer, if shown",
                                                              "partner’s answer, if not shown")]
    title = ("The exchange in one sensory layer (dose 2), separately for prompts in which the J-lens showed the hidden word at the cue in "
             "this layer and for the other prompts (first prompts, facts of the second experiment; "
             + "; ".join(f"{m} model: n = {fourth[m]['n']}" for m in fourth) + "). Partner’s answer: percentage of these prompts. With few "
             "prompts, the percentages are not reliable.")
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

"""Paper 1, run 5.14: the analysis, written before the run (see "Run 5.14 - test plan").

Reads the zip contents of the run, the inputs of the run and the older readouts (for two checks).
All shares are in percent. An interval is a list [mean, lower limit, upper limit].
"""
from __future__ import annotations

import collections
import json
import os
import re

import numpy as np

from core.stats import interval

SHOWN = 10                                                  # "shown" = place 1 to 10
THIRD = {"7B": 11, "13B": 13}                               # number of layers in the first third
SENSORY = {"7B": 22, "13B": 25}                             # number of sensory layers
WORKSPACE_END = {"7B": 28, "13B": 32}                       # last workspace layer
DOSES = (0.5, 1.0, 2.0, 4.0)


def clean(text: str) -> str:
    """Small letters and single spaces only, as in the frozen analysis of run 5.10."""
    return " " + re.sub(r"[\W_]+", " ", text.lower()).strip() + " "


def first_position(text: str, answers: list[str]) -> int:
    """Where the first accepted answer begins in the completion, or -1."""
    found = [clean(text).find(clean(a)) for a in answers]
    return min([p for p in found if p >= 0], default=-1)


class Reading:
    """Places of words in the J-lens lists of many prompts (one file of part 1 or 2)."""

    def __init__(self, path: str):
        z = np.load(path)
        self.start, self.row, self.word = z["first_row"], z["pair_row"], z["pair_word"]
        self.names = [str(w) for w in z["words"]]
        self.number = {w: k for k, w in enumerate(self.names)}
        self.place, self.token = z["place"], z["token"]
        self.following, self.answer = z["following"], z["answer"]

    def of(self, i: int) -> tuple[np.ndarray, list[str], np.ndarray]:
        """Prompt i: its token positions, its words and the places [layers, tokens, words]."""
        r0, r1 = int(self.start[i]), int(self.start[i + 1])
        a, b = np.searchsorted(self.row, [r0, r1])
        words = [self.names[k] for k in self.word[a:a + (b - a) // (r1 - r0)]]
        block = self.place[:, a:b].reshape(self.place.shape[0], r1 - r0, len(words))
        return self.token[r0:r1], words, block


class Study:
    """Facts, prompts and helpers that all parts need."""

    def __init__(self, inputs: dict, decode, correct: dict[str, set[str]]):
        """decode: token numbers -> text; correct: model -> main facts (completed in run 5.10)."""
        self.inputs, self.decode, self.correct = inputs, decode, correct
        self.facts = inputs["facts"]
        self.ids = {(p["fact"], p["prompt"]): p for p in inputs["prompts"]}
        self.question = {(m, p["fact"]): p["question"] for m, rows in inputs["pairs"].items() for p in rows}

    def forbidden(self, fact: str) -> tuple[set[str], set[str]]:
        """Words of the first prompt, and the first four letters of its tokens."""
        ids = self.ids[fact, "first"]["ids"]
        text = self.decode(ids).lower()
        words = set()
        for w in re.findall("[a-z]+", text):
            words |= {w, w + "s", w.rstrip("s")}
        pieces = [self.decode([t]).strip().lower() for t in ids]
        return words, {p[:4] for p in pieces if p.isalpha()}

    def control_words(self, model: str, fact: str) -> list[str]:
        """Hidden words of the other main facts of the topic; every fact is counted once."""
        f = self.facts[fact]
        others = [self.facts[n]["hidden"] for n in sorted(self.correct[model])
                  if self.facts[n]["topic"] == f["topic"] and self.facts[n]["hidden"] != f["hidden"]]
        return others


# ------------------------------------------------------------------ part 1

def part_one(study: Study, model: str, z: Reading, names, kinds) -> dict:
    """Tests 14 and 15, and the comparison with the model's own next words."""
    at = {(str(n), str(k)): i for i, (n, k) in enumerate(zip(names, kinds))}
    facts = sorted(study.correct[model])
    topics = [study.facts[n]["topic"] for n in facts]
    ranges = {"first third": THIRD[model], "sensory layers": SENSORY[model]}
    values, result = {}, {"n": len(facts)}
    for kind in ("first", "second", "cue alone", "first, long opening", "second, long opening"):
        for label, layers in ranges.items():
            hidden, control = [], []
            for n in facts:
                tokens, words, place = z.of(at[n, kind])
                cue = np.isin(tokens, study.ids[n, kind]["cue"])
                seen = (place[:layers, cue] <= SHOWN).any((0, 1))
                hidden.append(float(seen[words.index(study.facts[n]["hidden"])]))
                banned, stems = study.forbidden(n)
                marks = [float(seen[words.index(w)]) * (w not in banned and w[:4] not in stems)
                         for w in study.control_words(model, n)]
                control.append(np.mean(marks) if marks else np.nan)
            values[kind, label] = np.array(hidden)
            some = ~np.isnan(control)
            result[f"{kind} | {label}"] = dict(
                hidden=interval(hidden, topics),
                control=interval(np.array(control)[some], np.array(topics)[some]))
    for label in ranges:
        for name, a, b in (("cue alone minus first prompt", "cue alone", "first"),
                           ("long opening minus first prompt", "first, long opening", "first"),
                           ("long opening minus second prompt", "second, long opening", "second")):
            result[f"{name} | {label}"] = interval(values[a, label] - values[b, label], topics)
    for test, name in ((14, "cue alone minus first prompt"), (15, "long opening minus first prompt")):
        low, high = result[f"{name} | first third"][1:]
        result[f"test {test}"] = dict(value=result[f"{name} | first third"],
                                      passed=bool(low > -10 and high < 10))
    likely = []                                             # is the word a likely next word there?
    for n in facts:
        i = at[n, "first"]
        tokens, _, _ = z.of(i)
        rows = z.following[z.start[i]:z.start[i + 1]][np.isin(tokens, study.ids[n, "first"]["cue"])]
        likely.append(bool(np.isin(rows, study.inputs["words"][study.facts[n]["hidden"]]).any()))
    likely, topics = np.array(likely), np.array(topics)
    result["share with a likely next word"] = round(100 * float(likely.mean()), 1)
    for label in ranges:
        v = values["first", label]
        result[f"next word likely | {label}"] = [*interval(v[likely], topics[likely]), int(likely.sum())]
        result[f"next word not likely | {label}"] = [*interval(v[~likely], topics[~likely]),
                                                     int((~likely).sum())]
    return result


# ------------------------------------------------------------------ part 2

def part_two(study: Study, model: str, z: Reading, names) -> dict:
    """Test 16: Anthropic's prompts, the cue against the last token."""
    items = {x["name"]: x for x in study.inputs["anthropic"]}
    rows = []
    for i, name in enumerate(names):
        x = items[str(name)]
        if not x["usable"]:
            continue
        _, words, place = z.of(i)
        mine = [words.index(w) for w in x["words"]]
        text = clean(study.decode(x["ids"]))
        others = [k for k, w in enumerate(words) if k not in mine and f" {w} " not in text]
        cue = slice(x["cue"][0], x["cue"][1] + 1)
        spots = {"cue": place[:, cue], "end of the cue": place[:, [x["cue"][1]]],
                 "last token": place[:, [-1]]}
        done = study.decode([int(t) for t in z.answer[i]])
        row = dict(group=x["words"][0], kind=x["kind"], right=first_position(done, [x["target"]]) >= 0)
        for spot, p in spots.items():
            for label, layers in (("first third", THIRD[model]), ("sensory layers", SENSORY[model]),
                                  ("all layers", p.shape[0])):
                best = p[:layers].min((0, 1))
                row[f"{spot} | {label}"] = float(best[mine].min() <= SHOWN)
                row[f"{spot} | {label} | first place"] = float(best[mine].min() <= 1)
                row[f"{spot} | {label} | control"] = float((best[others] <= SHOWN).mean())
        rows.append(row)
    result = {}
    chosen = {"all": rows, "completed correctly": [r for r in rows if r["right"]],
              "names": [r for r in rows if r["kind"] == "K"],
              "descriptions": [r for r in rows if r["kind"] == "C"]}
    for label, some in chosen.items():
        groups = [r["group"] for r in some]
        table = {k: interval([r[k] for r in some], groups) for k in rows[0] if "|" in k}
        for layers in ("first third", "sensory layers", "all layers"):
            gap = [r[f"cue | {layers}"] - r[f"last token | {layers}"] for r in some]
            table[f"cue minus last token | {layers}"] = interval(gap, groups, 99)
        result[label] = dict(n=len(some), **table)
    main = result["all"]["cue minus last token | first third"]
    gap = [r["cue | first third"] - r["cue | first third | control"] for r in rows]
    control = interval(gap, [r["group"] for r in rows], 99)
    result["test 16"] = dict(value=main, minus_control_words=control,
                             passed=bool(min(main[0], control[0]) >= 20 and min(main[1], control[1]) > 0))
    return result


# ------------------------------------------------------------------ part 3

class Arms:
    """The completions of all conditions for one kind of prompt."""

    def __init__(self, study: Study, path: str, column: int):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}
        facts = study.facts
        self.facts = [str(n) for n in z["fact"]]
        self.topic = np.array([facts[n]["topic"] for n in self.facts])
        self.new = np.array([facts[n]["set"] == "second" for n in self.facts])
        own = [facts[n]["answers"][column] for n in self.facts]
        other = [facts[str(n)]["answers"][column] for n in z["partner"]]
        shape = z["tokens"].shape[:2]
        self.partner_written, self.lost = np.zeros(shape, bool), np.zeros(shape, bool)
        for n in range(shape[0]):
            for i in range(shape[1]):
                text = study.decode([int(t) for t in z["tokens"][n, i]])
                a, b = first_position(text, own[n]), first_position(text, other[n])
                self.lost[n, i] = a < 0
                self.partner_written[n, i] = b >= 0 and (a < 0 or b < a)
        self.right = ~self.lost[:, 0]                       # condition 0 = the untouched run

    def find(self, kind, last, dose, first=0, where="cue") -> int:
        """Number of a condition."""
        z = self.z
        hit = np.flatnonzero((z["kind"] == kind) & (z["first"] == first) & (z["last"] == last)
                             & (np.abs(z["dose"] - dose) < 1e-6) & (z["where"] == where))
        assert len(hit) == 1, (kind, first, last, dose, where, len(hit))
        return int(hit[0])

    def like(self, kind, full: int) -> int:
        """The condition of this kind that belongs to a condition "full"."""
        hit = np.flatnonzero((self.z["kind"] == kind) & (self.z["like"] == full))
        assert len(hit) == 1, (kind, full, len(hit))
        return int(hit[0])


def choose_dose(one: Arms, two: Arms, last: int) -> tuple[float, dict]:
    """The rule of the plan, with the facts of the first experiment only."""
    table, best = {}, (None, -np.inf)
    a, b = one.right & ~one.new, two.right & ~two.new
    for dose in DOSES:
        i = one.find("full", last, dose)
        j = two.find("full", last, dose)
        wanted = 100 * (one.partner_written[a, i].mean()
                        - one.partner_written[a, one.like("control", i)].mean())
        unwanted = 100 * two.lost[b, j].mean()              # answers lost, second prompt (untouched run: 0)
        table[str(dose)] = dict(wanted=round(wanted, 1), unwanted=round(unwanted, 1))
        if unwanted <= 10 and wanted > best[1] + 1e-9:
            best = (dose, wanted)
    return best[0] if best[0] is not None else 1.0, table


def part_three(study: Study, model: str, one: Arms, two: Arms) -> dict:
    """Tests 17 to 19 for both blocks, and all curves."""
    result = {"pairs": len(one.facts), "right, first prompt": int(one.right.sum()),
              "right, second prompt": int(two.right.sum())}
    a, b = one.right & one.new, two.right & two.new
    ta, tb = one.topic[a], two.topic[b]
    result["n of the tests"] = [int(a.sum()), int(b.sum())]
    for letter, last in (("a", SENSORY[model] - 1), ("b", THIRD[model] - 1)):
        dose, table = choose_dose(one, two, last)
        result[f"dose {letter}"] = dict(chosen=dose, first_experiment=table)
        for label, d in ((f"{letter}", dose), (f"{letter}, dose 1", 1.0)):     # dose 1 is always reported
            i, j = one.find("full", last, d), two.find("full", last, d)
            control = one.partner_written[a, one.like("control", i)].astype(float)
            use = interval(one.partner_written[a, i] - control, ta, 99)
            without = interval(one.partner_written[a, one.like("without", i)] - control, ta, 99)
            harm = interval(two.lost[b, j].astype(float) - two.lost[b, two.like("control", j)], tb, 95)
            lost = round(100 * float(two.lost[b, j].mean()), 1)
            result[f"test 17{label}"] = dict(value=use, passed=bool(use[0] >= 20 and use[1] > 0))
            result[f"test 18{label}"] = dict(value=without, passed=bool(without[0] >= 10 and without[1] > 0))
            result[f"test 19{label}"] = dict(value=harm, lost=lost, passed=bool(harm[2] < 10 and lost <= 10))
        capital = np.array([study.question.get((model, n)) == "capital of the country" for n in one.facts])
        i = one.find("full", last, dose)
        for label, some in (("capital of the country", capital), ("other questions", ~capital)):
            result[f"{letter}, {label}"] = [*interval(one.partner_written[a & some, i], one.topic[a & some]),
                                            int((a & some).sum())]
        block = "sensory layers" if letter == "a" else "first third"
        for d in DOSES:
            result[f"{block} | dose {d}"] = block_table(one, two, a, b, ta, tb, last, d)
        whole = one.find("whole", last, 1.0), two.find("whole", last, 1.0)
        result[f"{block} | whole state"] = dict(
            partner=interval(one.partner_written[a, whole[0]], ta),
            lost=interval(one.lost[a, whole[0]], ta), lost_second=interval(two.lost[b, whole[1]], tb))
    result["layer by layer"] = layer_curves(one, two, a, b, ta, tb, SENSORY[model] - 1)
    end, start = int(one.z["last"].max()), SENSORY[model]
    for d in (1.0, 2.0):                                    # comparison with the original method
        for name, first, last, where in (("all lens layers", 0, end, "all"),
                                         ("sensory layers", 0, start - 1, "all"),
                                         ("workspace layers", start, WORKSPACE_END[model], "all"),
                                         ("workspace layers", start, WORKSPACE_END[model], "cue")):
            i, j = (x.find("full", last, d, first=first, where=where) for x in (one, two))
            place = "every token" if where == "all" else "cue"
            result[f"{place} | {name} | dose {d}"] = dict(
                partner=interval(one.partner_written[a, i], ta), lost=interval(one.lost[a, i], ta),
                lost_second=interval(two.lost[b, j], tb))
    result["hidden words at the last token"] = last_token(one, a, ta, SENSORY[model] - 1)
    return result


def block_table(one, two, a, b, ta, tb, last, dose) -> dict:
    """All conditions of one block and one dose."""
    i, j = one.find("full", last, dose), two.find("full", last, dose)
    rows = {"exchange": i}
    for kind in ("without", "only", "control", "random", "logit", "place"):
        rows[kind] = one.like(kind, i)
    table = {k: dict(partner=interval(one.partner_written[a, r], ta), lost=interval(one.lost[a, r], ta),
                     log_odds=log_odds(one, a, r)) for k, r in rows.items()}
    second = {"exchange": j, **{k: two.like(k, j) for k in ("without", "control", "random")}}
    for k, r in second.items():
        table[k]["lost_second"] = interval(two.lost[b, r], tb)
    return table


def log_odds(arms: Arms, some, i: int) -> float:
    """Mean change of the log-odds (answer of the partner against the own answer)."""
    chance = arms.z["chance"][some]
    odds = chance[:, i, 1] - chance[:, i, 0] - (chance[:, 0, 1] - chance[:, 0, 0])
    return round(float(odds.mean()), 2)


def layer_curves(one, two, a, b, ta, tb, sensory_end: int) -> dict:
    """The exchange in one layer only, and from every layer on to the end of the sensory layers."""
    result = {}
    for d in (1.0, 2.0):
        single = np.flatnonzero((one.z["kind"] == "full") & (one.z["first"] == one.z["last"])
                                & (one.z["dose"] == d) & (one.z["where"] == "cue"))
        result[f"one layer | dose {d}"] = [
            dict(layer=int(one.z["first"][i]), partner=interval(one.partner_written[a, i], ta),
                 control=interval(one.partner_written[a, one.like("control", i)], ta),
                 lost=interval(one.lost[a, i], ta), log_odds=log_odds(one, a, i),
                 lost_second=interval(two.lost[b, two.find("full", int(one.z["last"][i]), d,
                                                           first=int(one.z["first"][i]))], tb))
            for i in single]
        onward = [i for i in np.flatnonzero((one.z["kind"] == "full") & (one.z["last"] == sensory_end)
                                            & (one.z["dose"] == d) & (one.z["where"] == "cue"))
                  if one.z["first"][i] < sensory_end]
        result[f"from this layer on | dose {d}"] = [
            dict(layer=int(one.z["first"][i]), partner=interval(one.partner_written[a, i], ta),
                 control=interval(one.partner_written[a, one.like("control", i)], ta),
                 lost=interval(one.lost[a, i], ta), log_odds=log_odds(one, a, i)) for i in onward]
    return result


def last_token(one: Arms, a, ta, last: int) -> dict:
    """Which hidden word does the lens show at the last token after the exchange?"""
    measured = [int(k) for k in one.z["measured"]]
    result = {}
    layers = one.z["place"].shape[2]
    rows = {"untouched": 0}
    for d in DOSES:
        i = one.find("full", last, d)
        rows[f"exchange, dose {d}"], rows[f"control, dose {d}"] = i, one.like("control", i)
    for name, i in rows.items():
        p = one.z["place"][a][:, measured.index(i)]          # [facts, layers, 2 tokens, 2 words]
        for spot, t in (("end of the cue", 0), ("last token", 1)):
            for word, w in (("own hidden word", 0), ("hidden word of the partner", 1)):
                seen = (p[:, :layers, t, w] <= SHOWN).any(1)
                result[f"{name} | {spot} | {word}"] = interval(seen, ta)
    return result


# ------------------------------------------------------------------ checks, everything together

def checks(study: Study, model: str, z: Reading, names, kinds, old_right: dict, old: dict) -> dict:
    """Are the prompts completed and read as in the earlier runs?"""
    same, side = [], []
    for i, (n, k) in enumerate(zip(names, kinds)):
        if str(k) != "first":
            continue
        n = str(n)
        text = study.decode([int(t) for t in z.answer[i]])
        if n in old_right:
            same.append((first_position(text, study.facts[n]["answers"][0]) >= 0) == old_right[n])
        if n in old:
            tokens, words, place = z.of(i)
            cue = np.isin(tokens, study.ids[n, "first"]["cue"])
            now = place[:, cue, words.index(study.facts[n]["hidden"])] <= SHOWN
            side.append((now == (old[n] <= SHOWN)).mean())
    a, b = 100 * float(np.mean(same)), 100 * float(np.mean(side))
    return {"completed as in run 5.10 (%)": round(a, 1), "check 2 met": a >= 95,
            "same side of place 10 as in run 5.13 (%)": round(b, 2), "check 3 met": b >= 98}


def analyse(study: Study, folder: str, model: str, old_right: dict, old: dict) -> dict:
    """All parts for one model."""
    path = os.path.join(folder, f"p1-run514-{model}-")
    cue, names = Reading(path + "cue.npz"), np.load(path + "cue.npz")
    result = {"checks": checks(study, model, cue, names["fact"], names["prompt"], old_right, old),
              "part 1": part_one(study, model, cue, names["fact"], names["prompt"])}
    result["part 2"] = part_two(study, model, Reading(path + "anthropic.npz"),
                                np.load(path + "anthropic.npz")["name"])
    one, two = (Arms(study, path + f"exchange-{p}.npz", c) for c, p in enumerate(("first", "second")))
    result["part 3"] = part_three(study, model, one, two)
    return result


def summary(results: dict) -> str:
    """The tests as short text."""
    lines = []
    for model, r in results.items():
        lines += [f"{model}", "  checks: " + json.dumps(r["checks"])]
        for part in ("part 1", "part 2", "part 3"):
            for key, value in r[part].items():
                if key.startswith("test"):
                    word = "PASSED" if value["passed"] else "not passed"
                    more = {k: v for k, v in value.items() if k not in ("value", "passed")} or ""
                    lines.append(f"  {key:16s} {word:11s} {value['value']} {more}")
                if key.startswith("dose"):
                    lines.append(f"  {key}: {json.dumps(value)}")
    return "\n".join(lines)


def groups_of(rows) -> collections.Counter:
    """Small helper for the notebook: how many prompts per kind?"""
    return collections.Counter(rows)

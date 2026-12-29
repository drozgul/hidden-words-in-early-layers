"""Paper 1, after the second review (28 December 2026): further results from the saved readouts.

  need        the hidden word in the lens as a test for "the question needs this word"
  next word   is the hidden word at the cue only the next word that the model wants to write?
  position    does the result depend on the position of the cue in the text?
  agreement   do both models show the same facts early?
  letters     the main values when signs without a letter or digit are removed from the lists
  pass@k      the measure of Gurnee et al. (2026), all facts
  R-lens      the two planned tests of the R-lens, and a table by reading position (7B model)

All analyses are exploratory, except the two tests of the R-lens (planned in run 5.10).
Run it with:  <python> -I scripts/p1_second_review_numbers.py need|agreement|rlens
Writes        figures/p1-second-review-<part>.json
"""
import json
import os
import sys

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
from core.analyse514 import SENSORY, SHOWN, THIRD, Study  # noqa: E402
from core.stats import interval, ratio_interval, roc_area_interval  # noqa: E402

HALF = {"7B": 16, "13B": 20}
INPUTS = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
ITEMS = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"),
                                              encoding="utf8"))["items"]}
TOK = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))


def decode(ids) -> str:
    return TOK.decode([int(t) for t in ids], skip_special_tokens=False)


class Saved:
    """The saved readout of one model: places and first words at every token of every prompt."""

    def __init__(self, *files: str, names=("place", "top")):
        self.rows, self.right, self.data = {}, {}, []
        for number, file in enumerate(files):
            z = np.load(os.path.join(P1, "results", file))
            self.data.append({k: z[k] for k in names})
            for i, (n, c) in enumerate(zip(z["name"], z["cond"])):
                self.rows[str(n), int(c)] = (number, int(z["offsets"][i]), int(z["offsets"][i + 1]))
                self.right[str(n), int(c)] = bool(z["ok"][i])
            self.forms = [str(w) for w in z["forms"]]

    def at(self, name: str, fact: str, prompt: int, where: str) -> np.ndarray:
        """Saved values of one prompt [tokens, layers, ...] at the cue, the last or every token."""
        number, a, b = self.rows[fact, prompt]
        block = self.data[number][name][a:b]
        if where == "cue":
            return block[np.array(ITEMS[fact]["cue_tokens"][prompt])]
        return block[-1:] if where == "last token" else block


FILES = {"7B": ("run 5.10/7B/p1-run510-7B.npz",), "13B": ("run 5.10/13B/p1-run510-13B.npz",)}


def main_facts(saved: Saved) -> list[str]:
    return sorted(n for (n, c), ok in saved.right.items() if c == 0 and ok)


def topics_of(facts) -> np.ndarray:
    return np.array([ITEMS[n]["family"] for n in facts])


def need(result: dict) -> None:
    """Need as a diagnosis, next word, position, pass@k and lists without signs, for both models."""
    signs = np.array([not any(ch.isalnum() for ch in decode([t])) for t in range(100278)])
    for model in ("7B", "13B"):
        saved = Saved(*FILES[model], names=("place", "top", "top_token"))
        facts = main_facts(saved)
        topics, r = topics_of(facts), {"n": len(facts)}
        best = {(w, c): np.array([saved.at("place", n, c, w).min(0) for n in facts])
                for w in ("cue", "last token") for c in (0, 1)}
        layers = best["cue", 0].shape[1]
        parts = {"first third": slice(0, THIRD[model]), "sensory layers": slice(0, SENSORY[model]),
                 "second half": slice(HALF[model], layers), "all layers": slice(0, layers)}
        for where in ("cue", "last token"):
            for label, part in parts.items():
                a, b = (best[where, c][:, part].min(1) for c in (0, 1))
                r[f"diagnosis | {where} | {label}"] = dict(
                    sensitivity=interval(a <= SHOWN, topics), specificity=interval(b > SHOWN, topics),
                    likelihood_ratio=(ratio_interval(a <= SHOWN, b <= SHOWN, topics)
                                      if (b <= SHOWN).mean() > 0.02 else None),
                    roc_area=roc_area_interval(-a, -b, topics))
            r[f"ROC area by layer | {where}"] = [
                roc_area_interval(-best[where, 0][:, k], -best[where, 1][:, k], topics, draws=2000)
                for k in range(layers)]
        cue = best["cue", 0]
        third, half, sensory = ((cue[:, :k] <= SHOWN).any(1).astype(float)
                                for k in (THIRD[model], HALF[model], SENSORY[model]))
        groups = {"next word likely": cue[:, -1] <= SHOWN, "next word not likely": cue[:, -1] > SHOWN,
                  "not among the first 100": cue[:, -1] > 100}
        end = np.array([max(ITEMS[n]["cue_tokens"][0]) for n in facts])
        groups |= {"cue ends before position 16": end < 16, "cue ends later": end >= 16}
        for label, some in groups.items():
            r[label] = dict(n=int(some.sum()), **{k: interval(v[some], topics[some]) for k, v in
                                                  (("first third", third), ("first half", half),
                                                   ("sensory layers", sensory))})
        every = sorted({n for n, c in saved.rows if c == 0})
        r["pass@k, all facts"] = {"n": len(every)}
        for where in ("cue", "last token"):
            low = np.array([saved.at("place", n, 0, where).min() for n in every])
            r["pass@k, all facts"][where] = {f"pass@{k}": interval(low <= k, topics_of(every))
                                             for k in (1, 10)}
        r["without signs"] = without_signs(saved, model, facts, topics, signs)
        result[model] = r


def without_signs(saved: Saved, model: str, facts, topics, signs) -> dict:
    """First ten words after signs are removed (from the first 40: a lower limit)."""
    study = Study(INPUTS, decode, {model: set(facts)})
    number = {w: k for k, w in enumerate(saved.forms)}
    result = {}
    for label, end in (("first third", THIRD[model]), ("sensory layers", SENSORY[model])):
        for removed in (False, True):
            hidden, control = [], []
            for n in facts:
                top = saved.at("top", n, 0, "cue")[:, :end]
                keep = ~signs[saved.at("top_token", n, 0, "cue")[:, :end]] if removed else np.ones(
                    top.shape, bool)
                seen = set(np.unique(top[keep & (np.cumsum(keep, -1) <= SHOWN)]).tolist())
                hidden.append(number[INPUTS["facts"][n]["hidden"]] in seen)
                banned, stems = study.forbidden(n)
                marks = [number[w] in seen and w not in banned and w[:4] not in stems
                         for w in study.control_words(model, n)]
                control.append(np.mean(marks) if marks else np.nan)
            some = ~np.isnan(control)
            result[f"{label} | {'without signs' if removed else 'all tokens'}"] = dict(
                hidden=interval(hidden, topics),
                control=interval(np.array(control)[some], topics[some]))
    return result


def percent(values: np.ndarray) -> float:
    return round(100 * float(values.mean()), 1)


def rank(values: np.ndarray) -> np.ndarray:
    """Ranks; equal values get their mean rank."""
    order = np.sort(values)
    return (np.searchsorted(order, values, "left") + np.searchsorted(order, values, "right") - 1) / 2


def agreement(result: dict) -> None:
    """Facts of both experiments that both models completed correctly, at the cue."""
    seven = Saved("run 5.9 with the program of run 5.10/p1-run510-7B.npz", *FILES["7B"],
                  names=("place",))
    first = {}
    for model, saved in (("7B", seven), ("13B", None)):
        saved = saved or Saved(*FILES["13B"], names=("place",))
        for n in main_facts(saved):
            shown = (saved.at("place", n, 0, "cue") <= SHOWN).any(0)
            layer = int(np.flatnonzero(shown)[0]) if shown.any() else None
            first[model, n] = (layer, len(shown), bool(shown[:THIRD[model]].any()))
        del saved
    both = sorted(n for m, n in first if m == "7B" and ("13B", n) in first)
    early = {m: np.array([first[m, n][2] for n in both]) for m in ("7B", "13B")}
    same = np.mean(early["7B"] == early["13B"])
    a, b = early["7B"].mean(), early["13B"].mean()
    chance = a * b + (1 - a) * (1 - b)
    shown = [n for n in both if first["7B", n][0] is not None and first["13B", n][0] is not None]
    depth = {m: np.array([first[m, n][0] / first[m, n][1] for n in shown]) for m in ("7B", "13B")}
    topics = topics_of(shown)

    def spearman(rows):
        return float(np.corrcoef(rank(depth["7B"][rows]), rank(depth["13B"][rows]))[0, 1])

    names, rng = np.unique(topics), np.random.default_rng(510)
    members = {t: np.flatnonzero(topics == t) for t in names}
    drawn = [spearman(np.concatenate([members[t] for t in rng.choice(names, len(names))]))
             for _ in range(5000)]
    result.update(facts=len(both), topics=len(set(topics_of(both).tolist())), shown_in_both=len(shown),
                  spearman=[round(spearman(np.arange(len(shown))), 2),
                            *[round(float(q), 2) for q in np.percentile(drawn, [2.5, 97.5])]],
                  first_third=dict(agreement=round(100 * float(same), 1),
                                   kappa=round(float((same - chance) / (1 - chance)), 2),
                                   early_13B_if_early_7B=percent(early["13B"][early["7B"]]),
                                   early_13B_if_not=percent(early["13B"][~early["7B"]])))


def rlens(result: dict) -> None:
    """The planned tests R1 and R2, and J-lens and R-lens by reading position (7B, 220 facts)."""
    tests = json.load(open(os.path.join(P1, "results", "run 5.10", "7B-R", "p1-run510-7B-R-tests.json"),
                           encoding="utf8"))
    result["R1"] = dict(difference_99=tests["R minus J"]["third, itself"]["hidden"],
                        passed=tests["pass R1"])
    result["R2"] = dict(difference_99=tests["main"]["tests"][1], passed=tests["pass R2"],
                        hidden=tests["main"]["half, planet"]["hidden"],
                        control=tests["main"]["half, planet"]["control"])
    saved = Saved("run 5.10/7B/p1-run510-7B.npz", names=("place", "top"))
    z = np.load(os.path.join(P1, "results", "run 5.10", "7B-R", "p1-run510-7B-Rlens.npz"))
    saved.data[0].update(place_R=z["place_R"], top_R=z["top_R"])
    facts = main_facts(saved)
    topics, study = topics_of(facts), Study(INPUTS, decode, {"7B": set(facts)})
    number = {w: k for k, w in enumerate(saved.forms)}
    for where in ("cue", "last token", "every token"):
        for label, end in (("first third", THIRD["7B"]), ("sensory layers", SENSORY["7B"])):
            marks = {}
            for lens, place, top in (("J-lens", "place", "top"), ("R-lens", "place_R", "top_R")):
                hidden = np.array([(saved.at(place, n, 0, where)[:, :end] <= SHOWN).any()
                                   for n in facts], float)
                control = []
                for n in facts:
                    seen = set(np.unique(saved.at(top, n, 0, where)[:, :end, :SHOWN]).tolist())
                    banned, stems = study.forbidden(n)
                    row = [number[w] in seen and w not in banned and w[:4] not in stems
                           for w in study.control_words("7B", n)]
                    control.append(np.mean(row) if row else np.nan)
                some = ~np.isnan(control)
                marks[lens] = hidden
                result[f"{lens} | {where} | {label}"] = dict(
                    hidden=interval(hidden, topics),
                    control=interval(np.array(control)[some], topics[some]))
            result[f"R-lens minus J-lens | {where} | {label}"] = interval(
                marks["R-lens"] - marks["J-lens"], topics)


if __name__ == "__main__":
    out: dict = {}
    {"need": need, "agreement": agreement, "rlens": rlens}[sys.argv[1]](out)
    path = os.path.join(P1, "figures", f"p1-second-review-{sys.argv[1]}.json")
    json.dump(out, open(path, "w", encoding="utf8"), indent=1)
    print(json.dumps(out)[:6000])

"""Recalculates the main numbers of the paper from the two small files in core-data/ (a few seconds).

  Table 7  hidden word itself, at the cue and at every token, in three ranges of the layers
  Table 8  influence of the question
  Figures 2 and 4: the curves over the layers (written as csv files)

Run it with:  <python> core/make_tables.py            (needs only numpy)
"""
import csv
import gzip
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.stats import interval  # noqa: E402

RANGES = {"7B": {"first third": (0, 11), "first half": (0, 16), "sensory layers": (0, 22),
                 "workspace layers": (22, 29), "motor layers": (29, 31), "second half": (16, 31)},
          "13B": {"first third": (0, 13), "first half": (0, 20), "sensory layers": (0, 25),
                  "workspace layers": (25, 33), "motor layers": (33, 39), "second half": (20, 39)}}
COLUMNS = ("before_cue", "cue", "after_cue", "last_token")


def read(name: str) -> list[dict]:
    with gzip.open(os.path.join(ROOT, "core-data", name), "rt", encoding="utf8") as file:
        return list(csv.DictReader(file))


class Data:
    """Places of the hidden word and the control words of the main facts of one model."""

    def __init__(self, model: str, places: list[dict], controls: list[dict]):
        rows = [r for r in places if r["model"] == model and (model == "13B" or r["experiment"] == "second")]
        right = {r["fact"] for r in rows if r["prompt"] == "1" and r["completed_correctly"] == "1"}
        self.layers = 1 + max(int(r["layer"]) for r in rows)
        self.facts = sorted(right)
        self.topics = {r["fact"]: r["topic"] for r in rows}
        self.place = {}
        for r in rows:
            if r["fact"] in right and r["prompt"] in "12":
                for c in COLUMNS:
                    row = self.place.setdefault((r["fact"], r["prompt"], c), np.full(self.layers, 10 ** 6))
                    row[int(r["layer"])] = int(r[c] or 10 ** 6)
        self.control = {}
        for r in controls:
            if r["model"] == model and r["fact"] in right:
                for c in ("at_cue", "any_token", "last_token"):
                    self.control.setdefault((r["fact"], r["prompt"], c), []).append([d == "1" for d in r[c]])

    def hidden(self, prompt: str, columns, layers) -> tuple[list[float], list[str]]:
        """1 or 0 for every fact: shown at one of these places in one of these layers?"""
        a, b = layers
        value = [float(min(self.place[f, prompt, c][a:b].min() for c in columns) <= 10) for f in self.facts]
        return value, [self.topics[f] for f in self.facts]

    def controls(self, prompt: str, column: str, layers) -> tuple[list[float], list[str]]:
        """For every fact: share of its control words that are shown."""
        a, b = layers
        facts = [f for f in self.facts if (f, prompt, column) in self.control]
        value = [np.array(self.control[f, prompt, column])[:, a:b].any(1).mean() for f in facts]
        return value, [self.topics[f] for f in facts]


def text(v: list[float]) -> str:
    return f"{v[0]:.1f} ({v[1]:.1f} to {v[2]:.1f})"


def main() -> dict:
    places, controls, result = read("places.csv.gz"), read("control-words.csv.gz"), {}
    for model in ("7B", "13B"):
        d = Data(model, places, controls)
        print(f"\nOLMo-2-{model}: {len(d.facts)} facts\nTable 7: hidden word (95% CI) / control words, percent")
        for name in ("first third", "first half", "sensory layers"):
            layers = RANGES[model][name]
            for label, columns, column in (("at the cue", ["cue"], "at_cue"), ("every token", COLUMNS, "any_token")):
                hidden, control = interval(*d.hidden("1", columns, layers)), interval(*d.controls("1", column, layers))
                result[model, "7", name, label] = (hidden, control)
                print(f"  {name:15s} {label:12s} {text(hidden):24s} / {control[0]:.1f}")
        print("Table 8: needed, not needed")
        for label, column, names in (("at the cue", "cue", ("first third", "first half", "sensory layers")),
                                     ("at the last token", "last_token", ("sensory layers", "workspace layers",
                                                                          "motor layers", "second half"))):
            for name in names:
                both = [interval(*d.hidden(p, [column], RANGES[model][name])) for p in "12"]
                result[model, "8", name, label] = tuple(both)
                print(f"  {label:18s} {name:17s} {text(both[0]):24s} {text(both[1])}")
        curves(model, d)
    return result


def curves(model: str, d: Data) -> None:
    """Figure 2: layers 0 up to l. Figure 4: every layer alone."""
    path = os.path.join(ROOT, "core-data", f"figures-2-and-4-{model}.csv")
    with open(path, "w", newline="", encoding="utf8") as file:
        out = csv.writer(file, lineterminator="\n")
        out.writerow(["layer", "fig2_cue", "fig2_last_token", "fig2_control_words_cue", "fig4_cue_needed",
                      "fig4_cue_not_needed", "fig4_last_token_needed", "fig4_last_token_not_needed"])
        mean = lambda pair: round(100 * float(np.mean(pair[0])), 1)
        for k in range(d.layers):
            out.writerow([k, mean(d.hidden("1", ["cue"], (0, k + 1))), mean(d.hidden("1", ["last_token"], (0, k + 1))),
                          mean(d.controls("1", "at_cue", (0, k + 1))),
                          *[mean(d.hidden(p, [c], (k, k + 1))) for c in ("cue", "last_token") for p in "12"]])


if __name__ == "__main__":
    main()

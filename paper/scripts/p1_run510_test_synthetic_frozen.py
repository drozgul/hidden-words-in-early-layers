"""Paper 1, run 5.10: tests the FROZEN analysis program (tests 1 to 6) with invented facts whose truth is known.

Written on 28 December 2026, after the run. A review by Claude Opus 5.6 had found that the older test
(p1_run510_test_synthetic.py) belongs to an earlier draft of the analysis (tests A, B and C) and stops with the
frozen program. This test replaces it. The frozen program itself is unchanged.

Run it with:  <python> -I scripts/p1_run510_test_synthetic_frozen.py
"""
import importlib.util
import os

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("an", os.path.join(P1, "scripts", "p1_run510_analyze.py"))
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
FACTS, TOPICS, STUDIES = 200, 25, 20

# chances: itself and a planet in the first half (hidden word, control word); itself or planet in the first third;
# at the cue (needed, not needed); at the last token (needed, not needed); planets of the cue at the last token
TRUE = dict(itself=(.78, .06), planet=(.74, .24), third=(.76, .17), cue=(.76, .75), last=(.93, .45), planets=.50)
CASES = {
    "like the paper": ({}, "yes yes yes yes yes yes"),
    "hidden words are no better than control words": (dict(itself=(.10, .10), planet=(.24, .24), third=(.17, .17)),
                                                      "no no no yes yes yes"),
    # here the truth of test 6 (70% minus 50%) lies exactly on its pass mark of 20 points: any result is right
    "the need does not matter": (dict(cue=(.76, .76), last=(.70, .70)), "yes yes yes no yes any"),
    "called up only when needed": (dict(cue=(.80, .50)), "yes yes yes any no yes"),
    "planets reach the last token as often": (dict(planets=.93), "yes yes yes yes yes no"),
}


def study(chance: dict, rng) -> list[dict]:
    """Invented facts in the form that the frozen program expects."""
    topic = np.sort(rng.integers(0, TOPICS, FACTS))
    rows = []
    for i in range(FACTS):
        luck = rng.random(6)
        row = dict(topic=str(topic[i]), set="new", older_cue=False, flags=[], name=str(i), h=i)
        others = [int(k) for k in np.flatnonzero(topic == topic[i]) if k != i]
        for c in (an.OWN, an.TWIN):
            half = {i} if luck[0] < chance["itself"][0] else set()
            half |= {k for k in others if rng.random() < chance["itself"][1]}
            near = {i} if luck[1] < chance["planet"][0] else set()
            near |= {k for k in others if rng.random() < chance["planet"][1]}
            third = {i} if luck[2] < chance["third"][0] else set()
            third |= {k for k in others if rng.random() < chance["third"][1]}
            up = (luck[3] if rng.random() < .9 else rng.random()) < chance["cue"][c]
            arrived = (luck[4] if rng.random() < .5 else rng.random()) < chance["last"][c]
            row[c] = dict(ok=1, up=bool(up), arr=bool(arrived), other=[bool(rng.random() < .1)] * 3,
                          planets=[bool(rng.random() < chance["planets"]) for _ in range(6)],
                          early=dict(half=(half, near), third=(third, set()), last=False),
                          cue_by_layer=np.zeros(3, bool), last_by_layer=np.zeros(3, bool))
        rows.append(row)
    return rows


def main() -> None:
    wrong = 0
    for number, (name, (change, expected)) in enumerate(CASES.items()):
        passed = np.array([an.analyse(study({**TRUE, **change}, np.random.default_rng([number, k])),
                                      lambda text: None)["pass"] for k in range(STUDIES)])
        share = passed.mean(0)
        for value, truth in zip(share, expected.split()):
            wrong += (truth == "yes" and value < .8) or (truth == "no" and value > .1)
        print(f"{name:48s} tests 1 to 6 passed in " + " ".join(f"{100 * v:3.0f}%" for v in share)
              + f"   should be: {expected}")
    print("ALL CASES AS EXPECTED" if not wrong else f"{wrong} VALUES NOT AS EXPECTED")


if __name__ == "__main__":
    main()

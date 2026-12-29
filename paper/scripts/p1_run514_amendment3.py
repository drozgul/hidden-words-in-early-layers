"""Paper 1, run 5.14, amendment 3: tests 20 to 25 for the 13B model. They come from the results of the 7B model and
were fixed before the 13B model was run. In the 7B model, the same comparisons are exploratory.

All tests: facts of the second experiment, exchange at the cue in all sensory layers, 99% intervals over topics.
Run it with:  <python> -I scripts/p1_run514_amendment3.py
Writes        figures/p1-run514-amendment3.json
"""
import json
import os
import sys

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
sys.path.insert(0, os.path.join(P1, "scripts"))
import p1_run514_more as more  # noqa: E402
from core.analyse514 import SENSORY, Arms, Reading, Study  # noqa: E402
from core.stats import interval  # noqa: E402


def comparisons(model: str) -> dict:
    """test -> (minimum difference, differences per prompt, topics, the two shares)"""
    path = os.path.join(more.FOLDER, f"p1-run514-{model}-")
    study = Study(more.INPUTS, more.decode, {})
    one, two = Arms(study, path + "exchange-first.npz", 0), Arms(study, path + "exchange-second.npz", 1)
    last, new = SENSORY[model] - 1, {}
    a, b = one.right & one.new, two.right & two.new
    ta, tb = one.topic[a], two.topic[b]
    full = {d: one.find("full", last, d) for d in (1.0, 2.0)}

    def add(test, least, first, second, topics):
        first, second = np.asarray(first, float), np.asarray(second, float)
        new[test] = dict(least=least, shares=[round(100 * float(first.mean()), 1), round(100 * float(second.mean()), 1)],
                         value=interval(first - second, topics, 99), n=len(first))

    written = lambda kind, d: one.partner_written[a, one.like(kind, full[d])]
    add("20 partner's answer, dose 1: exchange minus control move", 20, one.partner_written[a, full[1.0]],
        written("control", 1.0), ta)
    add("21 partner's answer, dose 1: without the directions of the answers minus control move", 10,
        written("without", 1.0), written("control", 1.0), ta)
    pairs = {p["fact"]: p for p in more.INPUTS["pairs"][model]}
    bank = more.known_answers()
    use = [n for n in np.flatnonzero(a)
           if (pairs[one.facts[n]]["question"], pairs[one.facts[n]]["control"][1].lower()) in bank]
    marks = {}
    for kind in ("control", "random"):
        i = one.like(kind, full[2.0])
        marks[kind] = [more.written(more.decode(one.z["tokens"][n, i]), more.FACTS[one.facts[n]]["answers"][0],
                                    bank[pairs[one.facts[n]]["question"], pairs[one.facts[n]]["control"][1].lower()])
                       for n in use]
    add("22 answer of the second control word, dose 2: control move minus random direction", 20, marks["control"],
        marks["random"], one.topic[use])
    shown, topics, effect = single_layers(model, study, one)
    keep = shown.any(1) & (~shown).any(1)
    add("23 exchange in one layer, dose 2: layers that show the hidden word minus the other layers", 10,
        [effect[k][shown[k]].mean() for k in np.flatnonzero(keep)],
        [effect[k][~shown[k]].mean() for k in np.flatnonzero(keep)], topics[keep])
    add("24 partner's answer, dose 1: J-lens directions minus logit lens directions", 20,
        one.partner_written[a, full[1.0]], written("logit", 1.0), ta)
    i = two.find("full", last, 2.0)
    add("25 answer of the second prompt lost, dose 2: exchange minus random direction", 10, two.lost[b, i],
        two.lost[b, two.like("random", i)], tb)
    for t in new.values():
        t["passed"] = bool(t["value"][0] >= t["least"] and t["value"][1] > 0)
    return new


def single_layers(model: str, study: Study, one: Arms):
    """[facts, sensory layers]: is the hidden word shown at the cue, and is the partner's answer written (dose 2)?"""
    path = os.path.join(more.FOLDER, f"p1-run514-{model}-cue.npz")
    z, names = Reading(path), np.load(path)
    at = {str(n): i for i, (n, k) in enumerate(zip(names["fact"], names["prompt"])) if str(k) == "first"}
    use = np.flatnonzero(one.right & one.new)
    shown = []
    for n in use:
        fact = one.facts[n]
        tokens, words, place = z.of(at[fact])
        cue = np.isin(tokens, study.ids[fact, "first"]["cue"])
        shown.append((place[:SENSORY[model], cue, words.index(more.FACTS[fact]["hidden"])] <= 10).any(1))
    effect = np.array([one.partner_written[use, one.find("full", layer, 2.0, first=layer)]
                       for layer in range(SENSORY[model])], float).T
    return np.array(shown), one.topic[use], effect


if __name__ == "__main__":
    out = {}
    for name in ("7B", "13B"):
        if os.path.exists(os.path.join(more.FOLDER, f"p1-run514-{name}-exchange-first.npz")):
            out[name] = comparisons(name)
            print(name, "(planned)" if name == "13B" else "(exploratory: the tests come from these results)")
            for test, t in out[name].items():
                print(f"  {'PASSED    ' if t['passed'] else 'not passed'} {test}: {t['shares'][0]} and {t['shares'][1]}, "
                      f"difference {t['value']}, at least {t['least']}, n = {t['n']}")
    json.dump(out, open(os.path.join(P1, "figures", "p1-run514-amendment3.json"), "w", encoding="utf8"), indent=1)

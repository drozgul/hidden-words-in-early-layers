"""Paper 1, after the second review: does the answer change when the hidden word is reduced at the cue?

In the first experiment (run 5.9, 7B model), the value of the hidden word along its J-lens direction was
set to its usual size at the cue (layers 8 to 21), and as a control the value of another word that the lens
showed at a similar place. The notebook saved the probability of the correct answer. Exploratory analysis.

Facts: first prompt completed correctly, control tokens available, hidden word shown at the last token in
layers 16 to 30, and another word available for the control (405 facts, as in the paper).

Run it with:  <python> -I scripts/p1_direction_answer.py
Writes        figures/p1-direction-answer.json
"""
import json
import os
import sys

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
from core.stats import interval  # noqa: E402

FIRST = os.path.join(os.path.dirname(P1), "first-experiment")


def main() -> None:
    blocks = np.load(os.path.join(FIRST, "results", "run 5.9", "exp5-run5.9-blocks.npz"))
    reading = np.load(os.path.join(FIRST, "results", "run 5.9", "exp5-run5.9-reading.npz"))
    topic = {}
    for file in ("exp5-run59-facts.json", "exp5-run59-older-facts.json"):
        data = json.load(open(os.path.join(FIRST, "data", file), encoding="utf8"))
        rows = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
        topic.update({x["name"]: x["family"] for x in rows})
    right = {str(n): bool(ok) for n, kind, ok in zip(reading["name"], reading["kind"],
                                                     reading["answer_ok"]) if kind != 1}
    names = [str(n) for n in blocks["name"]]
    shown_at_the_end = blocks["hid"][:, 0, 16:31].min(1) <= 10
    use = np.array([right[n] for n in names]) & blocks["room"] & shown_at_the_end & (blocks["dir_ok"] == 1)
    topics = np.array([topic[n] for n in names])[use]
    untouched = blocks["p_right"][use, 0].astype(float)
    hidden, other = blocks["dir_p"][use, 0].astype(float), blocks["dir_p"][use, 1].astype(float)
    lost = blocks["dir_hid"][use][:, :, 16:31].min(2) > 10
    result = dict(
        n=int(use.sum()), topics=len(set(topics.tolist())),
        probability=dict(untouched=interval(untouched, topics), hidden_word=interval(hidden, topics),
                         other_word=interval(other, topics)),
        hidden_word_minus_untouched=interval(hidden - untouched, topics),
        other_word_minus_untouched=interval(other - untouched, topics),
        hidden_word_minus_other_word=interval(hidden - other, topics),
        hidden_word_minus_other_word_99=interval(hidden - other, topics, 99),
        halved=dict(hidden_word=interval(hidden < untouched / 2, topics),
                    other_word=interval(other < untouched / 2, topics)),
        hidden_word_lost_at_the_last_token=dict(hidden_word=interval(lost[:, 0], topics),
                                                other_word=interval(lost[:, 1], topics)))
    json.dump(result, open(os.path.join(P1, "figures", "p1-direction-answer.json"), "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

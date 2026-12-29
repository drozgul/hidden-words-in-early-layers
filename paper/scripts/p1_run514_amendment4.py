"""Paper 1, run 5.14, amendment 4: test 26 for the 13B model, fixed before the 13B model was run.

Does the reading of the J-lens predict in which prompts the exchange works? Exchange in ONE layer only (dose 2), first
prompts, facts of the second experiment, every sensory layer. Prompts are compared inside the same layer: prompts in which
the J-lens shows the hidden word at the cue in this layer, and prompts in which it does not. The length of the move is held
constant with a linear regression:  partner's answer (0/1) = mean of the layer + a * shown + b * log2(length of the move).
Test 26 is passed if a is at least 15 percentage points and its 99% interval (bootstrap over topics) lies above 0.

Run it with:  <python> -I scripts/p1_run514_amendment4.py
Writes        figures/p1-run514-amendment4.json
"""
import json
import os
import sys

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
sys.path.insert(0, os.path.join(P1, "scripts"))
import p1_run514_amendment3 as third  # noqa: E402
import p1_run514_more as more  # noqa: E402
from core.analyse514 import SENSORY, Arms, Study  # noqa: E402


def effect_of_reading(shown, moved, answer, weight) -> tuple[float, float]:
    """(a with the length held constant, a without the length); weight = how often every prompt was drawn."""
    w = np.repeat(weight[:, None], shown.shape[1], 1).astype(float)
    columns = []
    for v in (shown.astype(float), np.log2(moved), answer.astype(float)):
        columns.append((v - (w * v).sum(0) / w.sum(0)).ravel())        # inside every layer
    s, d, y = columns
    w = w.ravel()
    x = np.stack([s, d])
    full = np.linalg.solve((x * w) @ x.T, (x * w) @ y)
    return 100 * full[0], 100 * float((w * s * y).sum() / (w * s * s).sum())


def test(model: str, resamples: int = 10000) -> dict:
    study = Study(more.INPUTS, more.decode, {})
    one = Arms(study, os.path.join(more.FOLDER, f"p1-run514-{model}-exchange-first.npz"), 0)
    shown, topics, answer = third.single_layers(model, study, one)
    use = np.flatnonzero(one.right & one.new)
    measured = [int(k) for k in one.z["measured"]]
    layers = range(SENSORY[model])
    moved = np.array([one.z["moved"][use][:, measured.index(one.find("full", k, 2.0, first=k)), k] for k in layers]).T
    assert (moved > 0).all()
    names = np.unique(topics)
    member = topics[None] == names[:, None]
    rng = np.random.default_rng([514, 26])
    draws = np.array([effect_of_reading(shown, moved, answer,
                                        (np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[:, None]
                                         * member).sum(0)) for _ in range(resamples)])
    a, plain = effect_of_reading(shown, moved, answer, np.ones(len(use)))
    low, high = np.percentile(draws[:, 0], [.5, 99.5])
    by_layer = [dict(layer=k, shown=round(100 * float(answer[shown[:, k], k].mean()), 1) if shown[:, k].any() else None,
                     not_shown=round(100 * float(answer[~shown[:, k], k].mean()), 1) if (~shown[:, k]).any() else None,
                     n_shown=int(shown[:, k].sum()), n=len(use)) for k in layers]
    return dict(value=[round(a, 1), round(float(low), 1), round(float(high), 1)], without_length=round(plain, 1), n=len(use),
                passed=bool(a >= 15 and low > 0), by_layer=by_layer)


if __name__ == "__main__":
    out = {}
    for name in ("7B", "13B"):
        if os.path.exists(os.path.join(more.FOLDER, f"p1-run514-{name}-exchange-first.npz")):
            out[name] = test(name)
            t = out[name]
            print(name, "(planned)" if name == "13B" else "(exploratory)", "test 26:", "PASSED" if t["passed"] else "not passed",
                  t["value"], "| without the length of the move:", t["without_length"], "| n =", t["n"])
            print("  ", [(r["layer"], r["shown"], r["not_shown"], r["n_shown"]) for r in t["by_layer"]])
    json.dump(out, open(os.path.join(P1, "figures", "p1-run514-amendment4.json"), "w", encoding="utf8"), indent=1)

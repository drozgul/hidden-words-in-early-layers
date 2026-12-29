"""
OLD: this test belongs to draft 2 of the analysis (tests A, B and C) and stops with the frozen program (draft 3, tests 1 to 6). It is kept as a record. The test of the frozen program is p1_run510_test_synthetic_frozen.py.
Paper 1, run 5.10: does the analysis say the right thing when the truth is known? Made-up facts, 60 studies per case, 180 facts answered right in 25 topics (topics differ from each other).
Run it with:  <python> -I scripts/p1_run510_test_synthetic.py
"""
import importlib.util, os
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sp = importlib.util.spec_from_file_location("an", os.path.join(P1, "scripts", "p1_run510_analyze.py")); an = importlib.util.module_from_spec(sp); sp.loader.exec_module(an)
CASES = {  # called up (own, twin), arrives (own, twin), a called-up moon arrives; what should pass
    "1 like run 5.9":                              ((.78, .74), (.93, .49), .49, "A yes, B yes, C yes"),
    "2 the need does not matter":                  ((.76, .76), (.70, .70), .40, "A no, B yes, C yes"),
    "3 called up only when needed (20 points)":    ((.80, .60), (.93, .45), .49, "B no"),
    "4 called up a little more when needed (12)":  ((.80, .68), (.93, .49), .49, "B mostly no"),
    "5 the moons travel as often as the word":     ((.78, .75), (.93, .49), .93, "C no"),
    "6 weak effect of the need (10 points)":       ((.76, .76), (.80, .70), .40, "A no (too small)"),
}


def study(up, arr, moon, rng, n=180, topics=25):
    T = rng.integers(0, topics, n); shift = rng.normal(0, .35, topics); lo = lambda p: np.log(p / (1 - p)); sig = lambda x: 1 / (1 + np.exp(-x)); rows = []
    for i in range(n):
        s = shift[T[i]]; u = rng.random(); a = rng.random(); d = dict(topic=str(T[i]), set="new", older_cue=False, flags=[], name=str(i))    # the same luck for own and twin: they share the fact
        for c in (0, 1):
            ui = u if rng.random() < .75 else rng.random(); ai = a if rng.random() < .5 else rng.random(); mu = [bool(k) for k in rng.random(6) < .27]
            d[c] = dict(ok=1, up=bool(ui < sig(lo(up[c]) + s)), arr=bool(ai < sig(lo(arr[c]) + s)), m_up=mu, m_arr=[bool(k) for k in rng.random(6) < moon * (1 if c == 0 else .5)], rivals=[False], cue_by_layer=np.zeros(3, bool), last_by_layer=np.zeros(3, bool))
        rows.append(d)
    return rows


for name, (up, arr, moon, truth) in CASES.items():
    P = np.array([[r["pass A"], r["pass B"], r["pass C"]] for r in (an.analyse(study(up, arr, moon, np.random.default_rng([7, k])), lambda s: None) for k in range(60))])
    print(f"{name:46s} A passes in {100 * P[:, 0].mean():3.0f}%   B {100 * P[:, 1].mean():3.0f}%   C {100 * P[:, 2].mean():3.0f}%    should be: {truth}")

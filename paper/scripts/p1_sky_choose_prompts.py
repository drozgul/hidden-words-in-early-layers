"""Paper 1: chooses the prompts for the page "The sky of one prompt": the six examples and random prompts.

For every topic, one prompt is drawn at random (fixed seed) among the first prompts that both models completed
correctly. The six examples come first; they are not drawn again.

Run it with:  <python> -I scripts/p1_sky_choose_prompts.py [prompts per topic, 1 if nothing is given; "all"]
Writes        figures/p1-sky-prompts.json     [{"name", "topic", "random"}]
"""
import json
import os
import sys

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLES = ["portugal", "athens", "winter", "tiger", "istanbul", "utah"]
NUMBER = 10 ** 6 if sys.argv[1:] == ["all"] else int((sys.argv[1:] or ["1"])[0])
facts = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))["facts"]
right = {}
for model, files in (("7B", ("run 5.10/7B", "run 5.9 with the program of run 5.10")), ("13B", ("run 5.10/13B",))):
    right[model] = set()
    for folder in files:
        z = np.load(os.path.join(P1, "results", folder, f"p1-run510-{model}.npz"))
        right[model] |= {str(n) for n, c, o in zip(z["name"], z["cond"], z["ok"]) if c == 0 and o == 1}
examples = ["twostep4-" + e for e in EXAMPLES]
both = [n for n in sorted(facts) if n in right["7B"] and n in right["13B"] and n not in examples]
rng = np.random.default_rng(2026)
rows = [dict(name=n, topic=facts[n]["topic"], random=False) for n in examples]
for topic in sorted({facts[n]["topic"] for n in both}):
    here = [n for n in both if facts[n]["topic"] == topic]
    rows += [dict(name=here[k], topic=topic, random=True) for k in sorted(rng.permutation(len(here))[:NUMBER])]
json.dump(rows, open(os.path.join(P1, "figures", "p1-sky-prompts.json"), "w", encoding="utf8"), indent=1)
print(len(rows), "prompts,", len({r["topic"] for r in rows}), "topics;", len(both) + 6, "possible")
print([r["name"] for r in rows], sorted({r["topic"] for r in rows}))

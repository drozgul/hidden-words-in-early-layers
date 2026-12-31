"""
Paper 1 (30 December 2026), asked by a reviewer (Claude Fable 5.2): is the loss of the answer of the second prompts (which do not need the hidden word) larger after the exchange than after the control move? Differences with 95% CIs, all sensory layers, facts of the second experiment.
Uses the functions of core/analyse514.py and p1_run514_more.py.          Run it with:  <python> -I scripts/p1_second_prompts_difference.py          Writes: figures/p1-second-prompts-difference.json
"""
import json, os, sys
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(P1, "scripts"), P1]
import p1_run514_more as more
from core.analyse514 import SENSORY, Arms, Study
from core.stats import interval
O = {}
for model in ("7B", "13B"):
    two = Arms(Study(more.INPUTS, more.decode, {}), os.path.join(more.FOLDER, f"p1-run514-{model}-exchange-second.npz"), 1); b = two.right & two.new; t = two.topic[b]; O[model] = {"n": int(b.sum())}
    for dose in (1.0, 2.0):
        j = two.find("full", SENSORY[model] - 1, dose); c, r = two.like("control", j), two.like("random", j); L = two.lost[b].astype(float); O[model][f"dose {dose:g}"] = {"exchange, control move, random move": [round(100 * float(L[:, k].mean()), 1) for k in (j, c, r)], "exchange minus control move, 95% CI": [round(float(v), 1) for v in interval(L[:, j] - L[:, c], t)], "control move minus random move, 95% CI": [round(float(v), 1) for v in interval(L[:, c] - L[:, r], t)]}
    print(model, json.dumps(O[model]))
json.dump(O, open(os.path.join(P1, "figures", "p1-second-prompts-difference.json"), "w"), indent=1)

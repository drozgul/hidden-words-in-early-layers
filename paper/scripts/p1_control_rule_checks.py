"""
Paper 1 (28 Dec 2026, after the review of the code of version 6.35): tests 6 and 9 of the second experiment with other rules for the counted words. Nothing in the fixed programs is changed; one line of a copy in the memory is replaced.
  test 6   as fixed: planets that are accepted answers are left out     other rule: they are counted
  test 9   as fixed: control words = hidden words of the other WRONGLY completed facts of the topic     other rule: hidden words of the CORRECTLY completed facts of the topic, as in the main analysis
  answers  as fixed: a prompt is completed correctly if an accepted answer stands within the next eight tokens     stricter rule: nothing but an article may stand before it (left out: for example "Polish zloty" for zloty)
Every fixed value must first be repeated exactly. Result: figures/p1-control-rule-checks.json
Run it with:  <python> -I scripts/p1_control_rule_checks.py
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); path = os.path.join(P1, "scripts", "p1_run510_analyze.py"); code = open(path, encoding="utf8").read(); quiet = lambda s: None
def program(change=None):
    s = code.replace('if __name__ == "__main__":', "if False:")
    if change: assert s.count(change[0]) == 1; s = s.replace(*change)
    m = types.ModuleType("an"); m.__file__ = path; exec(compile(s, "an", "exec"), m.__dict__); return m
an, with_answers = program(), program((" & ~ans[up]", "")); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); decode = lambda k: tk.decode([k]); items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); OUT = {}
for m in ("7B", "13B"):
    run = os.path.join(P1, "results", "run 5.10", m); z = dict(np.load(os.path.join(run, f"p1-run510-{m}.npz")).items()); saved = json.load(open(os.path.join(run, f"p1-run510-{m}-tests.json")))["main"]; O = OUT[m] = {}
    a = an.analyse(an.facts_table(z, items, decode), quiet); assert a["tests"][5] == saved["tests"][5]; b = with_answers.analyse(with_answers.facts_table(z, items, decode), quiet)
    O["test 6"] = {"as fixed": dict(n=a["test 6"]["n"], difference=a["tests"][5]), "accepted answers counted as planets": dict(n=b["test 6"]["n"], difference=b["tests"][5], passed=b["pass"][5])}
    wrong = dict(z); wrong["ok"] = np.where(z["ok"] == 1, 0, 1); W, G = an.facts_table(wrong, items, decode), an.facts_table(z, items, decode); v, t = an.early(W, 0, "half"); c = ~np.isnan(v[:, 1, 0]); fixed = an.interval((v[:, 0, 0] - v[:, 1, 0])[c], t[c], 99); old = json.load(open(next(os.path.join(run, f) for f in os.listdir(run) if "amendment2" in f and f.endswith(".json"))))["9"]; assert np.allclose(fixed, old["difference"], atol=.06), (fixed, old)
    pool = {}; [pool.setdefault(d["topic"], []).append(d["h"]) for d in G]; ctl = np.array([np.mean([g in d[0]["early"]["half"][0] for g in pool[d["topic"]] if g != d["h"]]) if any(g != d["h"] for g in pool.get(d["topic"], [])) else np.nan for d in W]); k = ~np.isnan(ctl)
    O["test 9"] = {"as fixed": dict(n=int(c.sum()), difference=fixed), "control words of the main analysis": dict(n=int(k.sum()), hidden=an.interval(v[k, 0, 0], t[k], 95), control=an.interval(ctl[k], t[k], 95), difference=an.interval((v[:, 0, 0] - ctl)[k], t[k], 99))}
    letters = lambda t: re.sub(r"[^a-z ]", "", str(t).lower()).strip(); text = {str(n): re.sub(r"^(the|a|an) ", "", letters(a)) for n, c, a in zip(z["name"], z["cond"], z["answer"]) if c == 0}; start = {x["name"]: any(text[x["name"]].startswith(letters(t)) for t in x["answers"][0]) for x in items if x["name"] in text}; S = [d for d in G if start[d["name"]]]; ts = np.array([d["topic"] for d in S]); last = {"7B": 21, "13B": 24}[m]; cue = lambda q: an.interval([bool(np.any(d[0]["cue_by_layer"][:last + 1])) for d in q], np.array([d["topic"] for d in q]), 95); r = an.analyse(S, quiet); assert cue(G)[0] == {"7B": 87.3, "13B": 87.1}[m]
    O["answer at the start"] = dict(n=len(S), left_out=len(G) - len(S), hidden_at_the_cue_sensory=cue(S), tests=r["tests"], passed=r["pass"], passed_as_fixed=saved["pass"])
    for name, q in O.items(): print(m, name, json.dumps(q))
json.dump(OUT, open(os.path.join(P1, "figures", "p1-control-rule-checks.json"), "w"), indent=1)

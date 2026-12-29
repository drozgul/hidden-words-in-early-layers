"""
Paper 1 (27 Dec 2026, description, after the run): the six tests of run 5.10 only for new facts whose hidden word was no hidden word of the first experiment (run 5.9), and only for the others. The functions of the frozen analysis are used unchanged.
Run it with:  <python> -I scripts/p1_new_hidden_words.py "<run folder>" [label]      (P1_MODEL=13B for the 13B)      Writes figures/p1-new-hidden-words-<label>.json
"""
import json, os, sys, types
import numpy as np
from tokenizers import Tokenizer
MODEL = os.environ.get("P1_MODEL", "7B"); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"
an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); z = {k: v for k, v in np.load(os.path.join(run, f"p1-run510-{MODEL}.npz")).items()}; rows = [d for d in an.facts_table(z, items, lambda k: tk.decode([k])) if d["set"] == "new"]; hid = {x["name"]: an.plain(x["hidden"]) for x in items}; old = {an.plain(x["hidden"]) for x in items if x["set"] == "old59"}; O = {}
for lab, keep in (("hidden word new", lambda d: hid[d["name"]] not in old), ("hidden word used before", lambda d: hid[d["name"]] in old)):
    S = [d for d in rows if keep(d)]; print(f"\n{lab.upper()}, n {len(S)}"); O[lab] = an.analyse(S, print)
json.dump(O, open(os.path.join(P1, "figures", f"p1-new-hidden-words-{label}.json"), "w"), indent=1)

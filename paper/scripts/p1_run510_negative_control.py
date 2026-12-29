"""
Paper 1, run 5.10: the opposite check. Raw reading of run 5.9, but the hidden words are mixed inside every topic. Tests 1 to 3 must NOT pass.   <python> -I scripts/p1_run510_negative_control.py "<folder made by p1_run510_check_on_run59.py>"
"""
import importlib.util, os, sys
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = importlib.util.spec_from_file_location("an", os.path.join(P1, "scripts", "p1_run510_analyze.py")); an = importlib.util.module_from_spec(sp); sp.loader.exec_module(an); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
z = {k: v for k, v in np.load(os.path.join(sys.argv[1], "p1-run510-7B.npz")).items()}; rows = an.facts_table(z, an.load_items(os.path.join(P1, "data", "p1-run510-all.json")), lambda k: tk.decode([k])); t = np.array([d["topic"] for d in rows]); H = np.array([d["h"] for d in rows])
for seed in range(3):
    r = np.random.default_rng(seed); h = H.copy()
    for q in np.unique(t): i = np.flatnonzero(t == q); h[i] = np.roll(H[r.permutation(i)], 1) if len(i) > 1 else H[i]
    keep = h != H
    for d, k in zip(rows, h): d["h"] = int(k)
    R = an.analyse([d for d, k in zip(rows, keep) if k], lambda s: None); print(f"mixed {seed + 1}: {int(keep.sum())} facts | tests 1 to 3:", [v[0] for v in R["tests"][:3]], "| pass:", R["pass"][:3])

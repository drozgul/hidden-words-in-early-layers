"""Paper 1: the calculations of p1_sky_one_map.py for many prompts in ONE process (the data are loaded once).

Run it with:  P1_SKY_NAMES="<list.json>" P1_MODEL=7B|13B <python> -I scripts/p1_sky_many.py "<cache>"
Steps "words" (if words.npz is missing) and "layout" for every prompt that is not finished yet. It can be started again.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "p1_sky_one_map.py")
CACHE = sys.argv[1]
source = open(FILE, encoding="utf8").read()
a, b, c = (source.index(f'if MODE == "{m}":') for m in ("words", "layout", "page"))


def space(mode: str) -> dict:
    """The head of the program with its functions."""
    sys.argv = [FILE, mode, CACHE]
    names = {"__file__": FILE, "__name__": "sky"}
    exec(compile(source[:a], FILE, "exec"), names)
    return names


def both_experiments(names: dict) -> None:
    """In the 7B model, the readouts of the two experiments are in two files: every prompt uses its own file."""
    analysis, items, first, tokenizer = names["data"]()
    files = [first]
    if names["MODEL"] == "7B":
        path = os.path.join(names["P1"], "results", "run 5.10", "7B", "p1-run510-7B.npz")
        with np.load(path) as z:
            second = {k: z[k] for k in first}
        ten = [np.sort(z["near20"][:, :10], 1) for z in files + [second]]
        assert (second["forms"] == first["forms"]).all() and (ten[0] == ten[1]).all()
        first["near20"] = second["near20"]                  # the same ten words, but here in the order of closeness
        files.append(second)
    where = {str(n): z for z in files for n, kind in zip(z["name"], z["cond"]) if kind == 0}
    single = names["find"]
    names["find"] = lambda name, a_, items_, z, t: single(name, a_, items_, where[name], t)
    names["data"] = lambda: (analysis, items, first, tokenizer)


if not os.path.exists(os.path.join(CACHE, "words.npz")):
    w = space("words")
    both_experiments(w)
    exec(compile(source[a:b], FILE, "exec"), w)
    del w
g = space("layout")
both_experiments(g)
with np.load(os.path.join(CACHE, "words.npz")) as z:
    words = {k: z[k] for k in z.files}
real = np.load
np.load = lambda p, *x, **k: words if str(p).endswith("words.npz") else real(p, *x, **k)
layout = compile(source[b:c], FILE, "exec")
start, done = time.time(), 0
for name in g["NAMES"]:
    if os.path.exists(os.path.join(CACHE, f"prompt-{name}.json")):
        continue
    g["ARG"] = [name]
    exec(layout, g)
    done += 1
    print(f"-- {done} finished, {time.time() - start:.0f} s", flush=True)
print("ALL PROMPTS FINISHED", flush=True)

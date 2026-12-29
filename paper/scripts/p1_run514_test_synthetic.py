"""Paper 1, run 5.14: tests the analysis with INVENTED data in which the right answers are known.

Run it with:  <python> -I scripts/p1_run514_test_synthetic.py "<scratch folder>"
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(sys.argv[1], "synthetic514")
os.makedirs(OUT, exist_ok=True)
INPUTS = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
FACTS, FAR = INPUTS["facts"], 5000
from tokenizers import Tokenizer  # noqa: E402
TOK = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
source = open(os.path.join(P1, "core", "run514.py"), encoding="utf8").read()
g = {"torch": None}
exec(re.search(r"^MODELS = .*?^DOSES[^\n]*\n", source, re.S | re.M).group(0), g)
exec(re.search(r"^def conditions\(.*?(?=^class )", source, re.S | re.M).group(0), g)


def eight(text):
    ids = TOK.encode(" " + text + ".", add_special_tokens=False).ids[:8]
    return ids + [13] * (8 - len(ids))


def table(prompts):
    names = sorted({w for p in prompts for w in p["words"]})
    number = {w: k for k, w in enumerate(names)}
    first = np.cumsum([0] + [len(p["tokens"]) for p in prompts])
    row = np.concatenate([np.repeat(np.arange(first[i], first[i + 1]), len(p["words"]))
                          for i, p in enumerate(prompts)])
    word = np.concatenate([np.tile([number[w] for w in p["words"]], len(p["tokens"])) for p in prompts])
    return names, first, row, word


def old_places(model):
    """Places of the hidden word at the cue in run 5.13, so that check 3 can be met."""
    sys.path.insert(0, os.path.join(P1, "scripts"))
    import p1_run514_analyze as a
    right, main, places = a.earlier_results(INPUTS)
    return right[model], places[model]


def make(model, layers, third, sensory, rng):
    topics = {}
    for f in FACTS.values():
        topics.setdefault(f["topic"], set()).add(f["hidden"])
    right, places = old_places(model)
    latent = {n: rng.random() for n in FACTS}
    limit = {"cue alone": 0.03, "first, long opening": 0.30, "second, long opening": 0.0, "second": 0.0}
    prompts = []
    for p in INPUTS["prompts"]:
        f = FACTS[p["fact"]]
        prompts.append(dict(tokens=sorted({*p["cue"], len(p["ids"]) - 1}), cue=p["cue"], p=p,
                            words=sorted(topics[f["topic"]] | set(f["answer_words"]))))
    names, first, row, word = table(prompts)
    place = np.full((layers, len(row)), FAR, np.uint32)
    answer, following = [], np.zeros((first[-1], 40), np.int32)
    for i, q in enumerate(prompts):
        n, kind = q["p"]["fact"], q["p"]["prompt"]
        a, b = np.searchsorted(row, [first[i], first[i + 1]])
        block = place[:, a:b].reshape(layers, len(q["tokens"]), len(q["words"]))
        k = q["words"].index(FACTS[n]["hidden"])
        cue = np.isin(q["tokens"], q["cue"])
        block[:, cue, k] = places[n] if n in places else FAR
        if kind != "first" and latent[n] < limit[kind]:      # planted: this share is lost
            block[:, cue, k] = FAR
        place[:, a:b] = block.reshape(layers, -1)
        good = right.get(n, True)
        answer.append(eight(FACTS[n]["answers"][0][0] if good else "something else"))
        if latent[n] < 0.4:
            following[first[i]:first[i + 1], 3] = INPUTS["words"][FACTS[n]["hidden"]][0]
    shape = dict(first_row=first, words=np.array(names), pair_row=row.astype(np.uint32),
                 pair_word=word.astype(np.uint16), place=place, top=np.zeros((1, 1, 10)),
                 following=following, answer=np.array(answer))
    np.savez(f"{OUT}/p1-run514-{model}-cue.npz", fact=np.array([q["p"]["fact"] for q in prompts]),
             prompt=np.array([q["p"]["prompt"] for q in prompts]),
             token=np.concatenate([q["tokens"] for q in prompts]), **shape)
    items = INPUTS["anthropic"]
    every = sorted({w for x in items for w in x["words"]})
    prompts = [dict(tokens=list(range(len(x["ids"]))), words=every) for x in items]
    names, first, row, word = table(prompts)
    place = np.full((layers, len(row)), FAR, np.uint32)
    for i, x in enumerate(items):
        a, b = np.searchsorted(row, [first[i], first[i + 1]])
        block = place[:, a:b].reshape(layers, len(x["ids"]), len(every))
        if rng.random() < (0.7 if x["kind"] == "K" else 0.3):
            block[5, x["cue"][1], every.index(x["words"][0])] = 3
        place[:, a:b] = block.reshape(layers, -1)
    np.savez(f"{OUT}/p1-run514-{model}-anthropic.npz", name=np.array([x["name"] for x in items]),
             token=np.concatenate([p["tokens"] for p in prompts]), first_row=first, words=np.array(names),
             pair_row=row.astype(np.uint32), pair_word=word.astype(np.uint16), place=place,
             following=np.zeros((first[-1], 40), np.int32), answer=np.array([eight(x["target"]) for x in items]))
    exchange(model, layers, third, sensory, rng)


def exchange(model, layers, third, sensory, rng):
    pairs = INPUTS["pairs"][model]
    wanted = {("full", sensory): {0.5: .05, 1: .2, 2: .45, 4: .5}, ("without", sensory): {2: .3, 4: .35},
              ("full", third): {1: .05, 2: .1, 4: .1}}
    harm = {("full", sensory): {2: .01, 4: .4}, ("full", third): {4: .02}}
    for column, prompt in enumerate(("first", "second")):
        rows = g["conditions"](model, prompt)
        tokens = np.zeros((len(pairs), len(rows), 8), np.int32)
        for n, p in enumerate(pairs):
            own, other = (FACTS[p[k]]["answers"][column][0] for k in ("fact", "partner"))
            for i, r in enumerate(rows):
                key = (r["kind"], r["last"]) if r["first"] == 0 and r["tokens"] == "cue" else None
                chance = (wanted if column == 0 else harm).get(key, {}).get(r["dose"], 0)
                hit = rng.random() < chance
                tokens[n, i] = eight((other if column == 0 else "nothing") if hit else own)
        measured = [i for i, r in enumerate(rows) if r["kind"] in ("clean", "full", "whole")
                    or (r["kind"] in ("control", "without") and r["first"] == 0 and r["last"] > 0)]
        np.savez(f"{OUT}/p1-run514-{model}-exchange-{prompt}.npz", fact=np.array([p["fact"] for p in pairs]),
                 partner=np.array([p["partner"] for p in pairs]), tokens=tokens,
                 chance=np.zeros((len(pairs), len(rows), 2), np.float32),
                 place=np.full((len(pairs), len(measured), layers, 2, 2), FAR, np.uint32),
                 measured=np.array(measured), kind=np.array([r["kind"] for r in rows]),
                 where=np.array([r["tokens"] for r in rows]),
                 **{k: np.array([r[k] for r in rows]) for k in ("first", "last", "dose", "like")})


for model, layers, third, sensory in (("7B", 31, 10, 21), ("13B", 39, 12, 24)):
    make(model, layers, third, sensory, np.random.default_rng([1, layers]))
run = subprocess.run([sys.executable, "-I", os.path.join(P1, "scripts", "p1_run514_analyze.py"), OUT],
                     capture_output=True, text=True)
print(run.stdout, run.stderr[-1500:])
R = json.load(open(os.path.join(OUT, "p1-run514-analysis.json")))
OLD = json.load(open(os.path.join(P1, "figures", "p1-sensory-numbers.json"), encoding="utf8"))
for model, r in R.items():
    p1, p2, p3 = r["part 1"], r["part 2"], r["part 3"]
    paper = OLD[model]["first third | cue"]["itself"]
    # the invented data contain the real places of run 5.13; they differ a little from run 5.10 (rounding)
    assert abs(p1["first | first third"]["hidden"][0] - paper["hidden"][0]) < 0.5
    assert abs(p1["first | sensory layers"]["hidden"][0]
               - OLD[model]["sensory | cue"]["itself"]["hidden"][0]) < 0.6
    assert p1["test 14"]["passed"] and not p1["test 15"]["passed"] and p2["test 16"]["passed"]
    assert p3["dose a"]["chosen"] == 2.0 and p3["dose b"]["chosen"] in (2.0, 4.0)
    assert p3["test 17a"]["passed"] and p3["test 18a"]["passed"] and p3["test 19a"]["passed"]
    assert not p3["test 17b"]["passed"] and p3["test 19b"]["passed"]
    assert r["checks"]["check 2 met"] and r["checks"]["check 3 met"]
print("ALL TESTS OF THE ANALYSIS PASSED")

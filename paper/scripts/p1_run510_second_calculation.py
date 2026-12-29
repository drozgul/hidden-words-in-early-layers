"""
Paper 1, run 5.10: the six main tests calculated a second time, written new from the plan (plain Python sets and loops; nothing is taken from p1_run510_analyze.py). Compares the middle values with the file of the frozen analysis.
Run it with:  <python> -I scripts/p1_run510_second_calculation.py 7B|13B "<run folder>"
"""
import json, os, re, sys
from collections import defaultdict
import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); model, run = sys.argv[1:3]; tok = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); z = np.load(os.path.join(run, f"p1-run510-{model}.npz")); Z = {k: z[k] for k in ("name", "cond", "offsets", "ok", "place", "token_ids", "forms", "near20", "n_layers")}; Z["top"] = z["top"][:, :, :10]
word = [str(w) for w in Z["forms"]]; number = {w: i for i, w in enumerate(word)}; layers = int(Z["n_layers"]); early, late, first3 = range(layers // 2), range(layers // 2, layers - 1), range(round(layers / 3)); near = {i: [int(k) for k in Z["near20"][i, :10]] for i in range(len(word)) if Z["near20"][i, 0] >= 0}; where = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(Z["name"], Z["cond"]))}; facts = []
for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]:
    if (x["name"], 0) in where and Z["ok"][where[(x["name"], 0)]] == 1: facts.append(x)


def lists(x, c, tokens, ly):
    a = Z["offsets"][where[(x["name"], c)]]; return {int(w) for t in tokens for l in ly for w in Z["top"][a + t, l] if w >= 0}


def left_out(x, c):
    i = where[(x["name"], c)]; a, b = Z["offsets"][i], Z["offsets"][i + 1]; out = set(); hid = x["hidden"].lower()
    for w in re.findall("[a-z]+", x["sentences"][c].lower()): out |= {w, w + "s", w.rstrip("s")}
    piece = {tok.decode([int(t)]).strip().lower()[:4] for t in Z["token_ids"][a:b] if tok.decode([int(t)]).strip().lower() in number and tok.decode([int(t)]).strip().isalpha()}; out = {number[w] for w in out if w in number} | {i for i, w in enumerate(word) if w[:4] in piece}; out.discard(number[hid]); return out, b - a


same4 = defaultdict(set)
for i, w in enumerate(word): same4[w[:4]].add(i)
topic = defaultdict(set); [topic[x["family"]].add(x["hidden"].lower()) for x in facts]; score = defaultdict(list); up, end = defaultdict(list), defaultdict(list); test6 = []
for x in facts:
    h = number[x["hidden"].lower()]; forms = same4[x["hidden"].lower()[:4]]; out, n = left_out(x, 0); controls = [number[w] for w in topic[x["family"]] if w != x["hidden"].lower()]
    # several facts can share a control word: the frozen rule counts every other fact, so count them again
    controls = [number[y["hidden"].lower()] for y in facts if y["family"] == x["family"] and y["hidden"].lower() != x["hidden"].lower()]
    for lab, ly in (("half", early), ("third", first3)):
        s = lists(x, 0, range(n), ly); reach = {k for w in s if w not in out and w not in forms and w in near for k in near[w]}; itself = lambda k: k in s and k not in out; planet = lambda k: k in reach and k not in out
        for kind, f in (("itself", itself), ("planet", planet), ("either", lambda k: itself(k) or planet(k))):
            if controls: score[lab, kind].append(f(h) - sum(f(k) for k in controls) / len(controls))
    for c in (0, 1):
        a = Z["offsets"][where[(x["name"], c)]]; m = Z["offsets"][where[(x["name"], c)] + 1] - a; cue = x["cue_tokens"][c]; up[c].append(any(Z["place"][a + t, l] <= 10 for t in cue for l in early)); end[c].append(any(Z["place"][a + m - 1, l] <= 10 for l in late))
    answers = {number[w.lower()] for q in x["answers"] for t in q for w in re.findall("[A-Za-z]+", str(t)) if w.lower() in number}; s = {w for w in lists(x, 0, x["cue_tokens"][0], early) if w not in out and w not in forms and w in near and w not in answers}; last = lists(x, 0, [n - 1], late); P = [w for w in s if h in near[w]]
    if up[0][-1] and P and len(P) < len(s): test6.append(end[0][-1] - sum(w in last for w in P) / len(P))
m = lambda v: round(100 * float(np.mean(v)), 1); T = [m(score["half", "itself"]), m(score["half", "planet"]), m(score["third", "either"]), m((np.array(end[0], float) - np.array(end[1], float)) - (np.array(up[0], float) - np.array(up[1], float))), m(np.array(up[0], float) - np.array(up[1], float)), m(test6)]
F = json.load(open(os.path.join(run, f"p1-run510-{model}-tests.json")))["main"]; print(len(facts), "facts | second calculation:", T, "| frozen analysis:", [v[0] for v in F["tests"]]); print("BOTH CALCULATIONS AGREE:", all(abs(a - b[0]) < .06 for a, b in zip(T, F["tests"])) and len(facts) == F["n"])

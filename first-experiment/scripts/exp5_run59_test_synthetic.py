"""
Exp #5 run 5.9: does the analysis script give the right verdicts when the truth is known? Made-up readings and blocks for the real list of prompts; random words, into which the hidden
word is put at a known rate. The thesaurus is shuffled, so nothing about the real control of test 1a can be seen before the freeze.
Scenarios:  null    no difference anywhere                                        -> no test passes
            clear   every effect clearly above its line                           -> all four pass
            small   real but small effects, well below the lines                  -> no test passes
            onlycue the cue block and the control block both cost 70%             -> 1a, 1b, 3 pass, 2 not
Run it with:   <python> -I scripts/exp5_run59_test_synthetic.py <scratch folder> <scenario>
"""
import importlib.util
import json
import os
import shutil
import sys

import numpy as np

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, SC = os.path.join(sys.argv[1], sys.argv[2]), sys.argv[2]
P = dict(null=dict(own=.10, twin=.10, cue=.30, ctrl=.30, hid=.30, riv=.30), clear=dict(own=.48, twin=.15, cue=.70, ctrl=.20, hid=.95, riv=.20), small=dict(own=.14, twin=.09, cue=.33, ctrl=.25, hid=.50, riv=.35),
         onlycue=dict(own=.48, twin=.15, cue=.70, ctrl=.70, hid=.95, riv=.20))[SC]
rng = np.random.default_rng(list(P).__len__() + sum(map(ord, SC)))
os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
for f in ("exp5-run59-facts.json", "exp5-run59-older-facts.json"):
    shutil.copy(os.path.join(E, "data", f), os.path.join(OUT, "data", f))
w = dict(np.load(os.path.join(E, "data", "exp5-run59-words.npz")))
w["near"], w["near_old"] = (w[k][rng.permutation(len(w[k]))] for k in ("near", "near_old"))      # shuffled thesaurus
np.savez(os.path.join(OUT, "data", "exp5-run59-words.npz"), **w)
sp = importlib.util.spec_from_file_location("an", os.path.join(E, "scripts", "exp5_run59_analyze.py"))
an = importlib.util.module_from_spec(sp); sp.loader.exec_module(an)
R = an.Rules(w)
js = lambda f: json.load(open(os.path.join(OUT, "data", f)))["items"]
F, O = js("exp5-run59-facts.json"), js("exp5-run59-older-facts.json")
rows = [(x, 0) for x in F] + [(x, 2) for x in O] + [(x, 1) for x in F]
seen = np.flatnonzero((w["df_lens"][:, 5] > 0) & (w["df_lens"][:, 5] < 40) & w["whole"])       # ordinary words, as in real lists
tokw = np.array([R.tokens_of[int(k)][0] for k in seen])
filler = np.flatnonzero(w["lut"] < 0)                                                     # tokens that are no words: so the finder's list has only the words that are put in
lists, ids, off, ok, put = [], [], [0], [], {'5.7': [], '5.8': []}
arr = {}
for i, (x, kind) in enumerate(rows):
    n = x["twin_n"] if kind == 1 else x["n"]
    m = filler[rng.integers(0, len(filler), (n, 31, 40))].astype(np.int32)
    called = tokw[rng.choice(len(tokw), 9, replace=False)]                                # nine words that are called up by this prompt
    h = R.tokens_of[R.at[an.plain(x["intermediates"][0])]][0]
    for q, t in enumerate(called):
        m[rng.integers(3, n - 1), 10:16, q] = t
    r = {0: P["own"], 1: P["twin"], 2: .54}[kind]
    inside = rng.random() < r
    if inside:
        m[rng.integers(3, n - 1), 8:16, 30] = h
    if kind == 2:
        put[x['run']].append(inside)
    m[-1] = filler[rng.integers(0, len(filler), (31, 40))]
    a = rng.random() < P["hid"] if kind == 0 else rng.random() < .86
    if a:
        m[-1, 21:28, 1] = h
    for q, t in enumerate(called):
        if rng.random() < P["riv"]:
            m[-1, 21:23 if q < 8 else 24, 2 + q % 8] = t if q < 8 else m[-1, 21, 2]
            m[-1, 25 if q == 8 else 21, 2 + q % 8] = t
    arr[i] = a
    lists.append(m); ids += rng.choice(w["near_of"], n).tolist(); off.append(off[-1] + n); ok.append(int(rng.random() < (.66 if kind == 0 else .3 if kind == 1 else 1)))
N = len(rows)
os.makedirs(os.path.join(OUT, "run"), exist_ok=True)
L = np.concatenate(lists)
np.savez(os.path.join(OUT, "run", "exp5-run5.9-reading.npz"), name=np.array([x["name"] for x, _ in rows]), kind=np.array([k for _, k in rows]), offsets=np.array(off), token_ids=np.array(ids), top_lens=L, top_logit=L[:, :16][:, ::-1],
         answer=np.array([x["target"] for x, _ in rows]), answer_ok=np.array(ok), last15=rng.integers(1, 100278, (N, 2)))
NF = len(F) + len(O)
win = [f"{g} {a}-{z} {rd}" for a, z in an.WINDOWS for g in ("cue", "control") for rd in ("all", "last")]
cond = ["none", "cue 14-31 all", "control 14-31 all", "cue 0-31 all", "start 14-31 all"] + win
hid = np.full((NF, len(cond), 31), 5000)
riv = rng.integers(20, 5000, (NF, 3, 31, 10))
ans = np.full((NF, 5), "nothing of the kind", dtype=object)
topic_bad = {t: rng.normal(0, .08) for t in {x["family"] for x, _ in rows}}                # topics differ a little, as in real data
for i in range(NF):
    x = rows[i][0]
    for c, n in enumerate(cond):
        p = 0 if n == "none" else P["cue"] if n.startswith("cue 14-31") else P["ctrl"] if n.startswith("control 14-31") else .8 if n == "cue 0-31 all" else .1
        gone = rng.random() < p + (topic_bad[x["family"]] if n != "none" and "14-31" in n else 0)
        if arr[i] and not gone:
            hid[i, c, 21:28] = rng.integers(1, 11)
        if c < 5 and not gone:
            ans[i, c] = x["target"] + "."
room = np.array([x["cue_tokens"][0] - 3 >= len(x["cue_tokens"]) for x, _ in rows[:NF]])
np.savez(os.path.join(OUT, "run", "exp5-run5.9-blocks.npz"), name=np.array([x["name"] for x, _ in rows[:NF]]), cond=np.array(cond), answer_cond=np.array(cond[:5]), room=room, att=np.ones((NF, 2)), hid=hid, riv=riv,
         p_right=rng.random((NF, len(cond))), answer=ans.astype(str), dir_ok=np.ones(NF), dir_hid=np.full((NF, 2, 31), 7), dir_p=np.ones((NF, 2)) / 2)
json.dump(dict(V1_same_top25=.995, V1_n=100, V2_expected=[100 * float(np.mean(put[q])) for q in ('5.7', '5.8')], V3_identical_without_block=True, V3_largest_blocked_weight=0.0, V3_words_before_unchanged=True), open(os.path.join(OUT, "run", "exp5-run5.9-checks.json"), "w"))
res = an.main(os.path.join(OUT, "run"), os.path.join(OUT, "out"), os.path.join(OUT, "data"))
want = dict(null=(0, 0, 0, 0), clear=(1, 1, 1, 1), small=(0, 0, 0, 0), onlycue=(1, 1, 0, 1))[SC]
got = tuple(int(res[k]["passed"]) for k in ("1a", "1b", "2", "3"))
print(f"\n{SC}: verdicts {got}, expected {want}: {'AS EXPECTED' if got == want else 'NOT AS EXPECTED'}")

"""
Tests the Exp #5 run 5.9 notebook (exp5_run59_colab.ipynb) on the Mac's CPU before it runs on the GPU: a TINY random OLMo-2 model (32 blocks, width 32, float32), a random lens, a few prompts.
Runs every code cell in order; then recalculates, one prompt at a time and without the notebook's hooks, batches and shortcuts:
  1. the block, layer by layer with its own mask: places of the hidden word and of the finder's words at the last word, answer probability, the 8 written tokens
  2. the readings at every word from the full softmax(W_U norm(J h)); 3. the finder with plain Python dictionaries; 4. the control group by trying all groups; 5. the trace; 6. the direction test
  7. the analysis script runs on the files
Run it with:   <python> -I scripts/exp5_run59_test_notebook_cpu.py <scratch folder> [number of prompts per set]
"""
import collections
import itertools
import json
import math
import os
import re
import sys
import types

import numpy as np
import torch

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, LIM = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "14"
os.makedirs(OUT, exist_ok=True)
os.environ.update(EXP5_BASE=OUT, EXP5_ITEM_LIMIT=LIM, EXP5_LENS=os.path.join(OUT, "tiny-lens.npy"), EXP5_LENS_SHA="skip", HF_HUB_OFFLINE="1")
torch.manual_seed(3); torch.set_num_threads(4)
from transformers import AutoModelForCausalLM, AutoTokenizer, Olmo2Config, Olmo2ForCausalLM
W = 32
cfg = Olmo2Config(vocab_size=100352, hidden_size=W, intermediate_size=64, num_hidden_layers=32, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256, pad_token_id=100277, eos_token_id=100265, tie_word_embeddings=False)
cfg._attn_implementation = "eager"
tiny = Olmo2ForCausalLM(cfg).float()
with torch.no_grad():
    for p in tiny.parameters():
        if p.dim() == 2:
            p.normal_(0, 0.25)
AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, *a, **k: tiny)
np.save(os.environ["EXP5_LENS"], (np.random.default_rng(0).normal(size=(31, W, W)) + 1.5 * np.eye(W)).astype(np.float16))
cells = ["".join(c["source"]) for c in json.load(open(os.path.join(E, "exp5_run59_colab.ipynb")))["cells"] if c["cell_type"] == "code"]
SETUP = '''
import torch, importlib.metadata as md
from packaging.version import Version
DEVICE = "cpu"; gpu = "cpu-test"; tv = Version(md.version("transformers"))
torch.cuda.max_memory_allocated = lambda *a, **k: 0
'''
g = {"__name__": "__main__"}
exec(SETUP, g)
for i, c in enumerate(cells[1:11], 2):
    print(f"--- cell {i}")
    if i == 10:                                                            # the tiny model never has the hidden word at the cue: put it into the list, so that the direction test runs
        for n in range(g["N_FACT"]):
            g["LISTS"][g["OFF"][n] + g["ITEMS"][n]["cue"][0] - 1, 10, 4] = int(g["H_TOK"][n][0])
    exec(compile(c, f"cell{i}", "exec"), g)
IT, OFF, tok, RULES, an = (g[k] for k in ("ITEMS", "OFF", "tok", "RULES", "an"))
MU = np.load(os.environ["EXP5_LENS"]).astype(np.float64)
WU, GF = tiny.lm_head.weight[:g["V"]].double().numpy(), tiny.model.norm.weight.double().numpy()
eps = tiny.model.norm.variance_epsilon


def direct(ids, hidden=(), readers=(), layers=(0, -1), push=None):
    """the model by hand, one prompt, no padding: every block gets its own mask"""
    n = len(ids)
    base = torch.triu(torch.full((n, n), float("-inf")), 1)
    x = tiny.model.embed_tokens(torch.tensor([ids]))
    pos = torch.arange(n)[None]
    rope = tiny.model.rotary_emb(x, pos)
    st = [x]
    with torch.no_grad():
        for i, b in enumerate(tiny.model.layers):
            m = base.clone()
            if layers[0] <= i <= layers[1]:
                for r in readers:
                    for k in hidden:
                        m[r, k] = float("-inf")
            o = b(x, attention_mask=m[None, None], position_ids=pos, position_embeddings=rope)
            x = o[0] if isinstance(o, tuple) else o
            if push is not None and 8 <= i + 1 <= 21:
                v, mu, at = push
                for c in at:
                    x = x.clone(); x[0, c] += (mu[i + 1 - 8] - x[0, c] @ v[i + 1 - 8]) * v[i + 1 - 8]
            st.append(x)
        lg = tiny.lm_head(tiny.model.norm(x))[0, :, :g["V"]]
    return [s[0].double().numpy() for s in st], lg


def read(h, l):
    y = MU[l] @ h
    z = WU @ (y / math.sqrt((y ** 2).mean() + eps) * GF)
    e = np.exp(z - z.max())
    return e / e.sum()


def place(p, w):
    b = max(p[t] for t in range(len(p)) if t in FORM_TOK[w])
    return int((p > b).sum()) + 1


FORM_TOK = collections.defaultdict(set)
for t in range(g["V"]):
    s = tok.decode([t])
    if re.fullmatch(r"\s?[A-Za-z]+", s) and len(re.sub(r"[^a-z]", "", s.lower())) >= 3:
        FORM_TOK[re.sub(r"[^a-z]", "", s.lower())].add(t)
bad = collections.Counter(); n_ = collections.Counter()


def check(name, a, b, tol=0):
    n_[name] += 1
    if abs(a - b) > tol:
        bad[name] += 1


b = np.load(os.path.join(OUT, "run5.9", "exp5-run5.9-blocks.npz")); r = np.load(os.path.join(OUT, "run5.9", "exp5-run5.9-reading.npz"))
cond = [str(c) for c in b["cond"]]
rng = np.random.default_rng(1)
NF = g["N_FACT"]
for n in list(rng.permutation(NF)[:6]) + list(rng.permutation(np.arange(NF, len(IT)))[:3]):
    x = IT[n]
    assert "".join(tok.decode([x["ids"][c]]) for c in x["cue"]).strip() == x["x"]["cue"] or x["x"]["cue"] in tok.decode([x["ids"][c] for c in x["cue"]]), (x["name"], x["x"]["cue"])
    st, lg = direct(x["ids"])
    T = len(x["ids"]) - 1
    for t in rng.permutation(T)[:3].tolist() + [T - 1]:
        for l in (0, 7, 15, 30):
            p = read(st[l][t + 1], l)
            check("place of the hidden word at any word", int(r["hid_place"][OFF[n] + t, l]), place(p, RULES.forms[x["h"]]), 1)
            check("first 40 words of a list", len(set(np.argsort(-p)[:40].tolist()) & set(r["top_lens"][OFF[n] + t, l].tolist())), 40, 1)
    # the finder, plain
    d = collections.defaultdict(float)
    for t in range(T):
        for l in range(16):
            for k, tk in enumerate(r["top_lens"][OFF[n] + t, l]):
                s = tok.decode([int(tk)])
                if re.fullmatch(r"\s?[A-Za-z]+", s) and len(re.sub(r"[^a-z]", "", s.lower())) >= 3:
                    d[re.sub(r"[^a-z]", "", s.lower())] += 1 / (k + 1)
    for q in re.findall(r"[A-Za-z]+", x["prompt"]):
        for v in (q.lower(), q.lower() + "s", q.lower().rstrip("s")):
            d.pop(v, None)
    j = an.LAST_LAYERS.index(15)
    d = {w: v * math.log(389 / max(1, int(RULES.df[RULES.at[w], j]))) for w, v in d.items()}
    X = RULES.score(r["top_lens"][OFF[n]:OFF[n + 1]], x["prompt"])
    h = RULES.forms[x["h"]]
    check("the finder's place", RULES.place(X, h), sum(v > d[h] + 1e-12 for v in d.values()) + 1 if d.get(h, 0) > 0 else an.NEVER)
    if n >= NF:
        continue
    # the control group: all groups
    cue = [c - 1 for c in x["cue"]]
    cand = list(range(3, cue[0]))
    ctrl = json.loads(str(b["control"][n]))
    if len(cand) >= len(cue) and math.comb(len(cand), len(cue)) <= 20000:
        att = r["att"][OFF[n]:OFF[n + 1]].astype(float)
        best = min(abs(sum(att[k] for k in c) - sum(att[k] for k in cue)) for c in itertools.combinations(cand, len(cue)))
        check("control group", abs(sum(att[k] for k in ctrl) - sum(att[k] for k in cue)), best, 1e-5)
    if ctrl is None:
        check("control group", len(cand) < len(cue), True)
    P = len(x["ids"])
    after = list(range(x["cue"][-1] + 1, P))
    for c in ["none", "cue 14-31 all", "control 14-31 all", "cue 0-31 all", "start 14-31 all"] + [cond[i] for i in rng.permutation(np.arange(5, len(cond)))[:6]]:
        w = c.split()
        hide = [] if c == "none" else x["cue"] if w[0] == "cue" else [0, 1, 2, 3] if w[0] == "start" else [k + 1 for k in (ctrl or [])]
        lay = (0, -1) if c == "none" else tuple(int(v) for v in w[1].split("-"))
        rd = after if len(w) < 3 or w[2] == "all" else [P - 1]
        s2, l2 = direct(x["ids"], hide, rd, lay)
        i = cond.index(c)
        for l in (3, 15, 22, 30):
            p = read(s2[l][P - 1], l)
            check("place under a block", int(b["hid"][n, i, l]), place(p, h), 1)
            if i < 3:
                for k, v in enumerate(json.loads(str(b["riv_word"][n]))[:3]):
                    check("place of the finder's words under a block", int(b["riv"][n, i, l, k]), place(p, v), 1)
        check("probability of the answer", float(b["p_right"][n, i]), float(l2[-1].softmax(-1)[g["A_TOK"][n]].sum()), 1e-4)
        if i < 5 and c in ("none", "cue 14-31 all", "control 14-31 all"):                       # the 8 written tokens, written with the block going on
            s = list(x["ids"])
            for _ in range(8):
                _, l3 = direct(s, hide, list(range(x["cue"][-1] + 1, len(s))), lay)
                s.append(int(l3[-1].argmax()))
            check("8 written tokens", tok.decode(s[P:]) == str(b["answer"][n, i]), True)
    if b["dir_ok"][n]:
        mean = np.stack([np.mean([direct(IT[m]["ids"])[0][i][c] for m in range(NF) for c in IT[m]["cue"]], 0) for i in range(8, 22)]) if "MEAN_" not in globals() else MEAN_
        MEAN_ = mean
        for w in (0, 1):
            v = np.stack([MU[i].T @ (WU[g["DIR_T"][n, w]] * GF) for i in range(8, 22)]); v /= np.linalg.norm(v, axis=1, keepdims=True)
            s2, l2 = direct(x["ids"], push=(torch.tensor(v, dtype=torch.float32), torch.tensor((v * mean).sum(1), dtype=torch.float32), x["cue"]))
            for l in (15, 22, 30):
                check("direction test", int(b["dir_hid"][n, w, l]), place(read(s2[l][P - 1], l), h), 2)
            check("direction test", float(b["dir_p"][n, w]), float(l2[-1].softmax(-1)[g["A_TOK"][n]].sum()), 1e-4)
# the trace, one prompt
PL = {}
for n, x in enumerate(IT):
    if x["kind"] == 2 or n < 2:
        p = read(direct(x["ids"])[0][15][-1], 15); PL[n] = (-p).argsort().argsort() + 1
for n in (0, 1):
    ref = [m for m in PL if IT[m]["kind"] == 2 and m != n and IT[m]["ids"][-1] == IT[n]["ids"][-1]]
    if len(ref) >= 2:
        sh = np.mean([PL[m] > PL[n] for m in ref], 0)
        v = min(int(((sh > sh[t]) | ((sh == sh[t]) & (PL[n] < PL[n][t]))).sum()) + 1 for t in FORM_TOK[RULES.forms[IT[n]["h"]]])
        check("trace", int(r["last15"][n, 1]), v, 25)
        check("plain place, layer 15", int(r["last15"][n, 0]), min(int(PL[n][t]) for t in FORM_TOK[RULES.forms[IT[n]["h"]]]), 1)
for k in n_:
    print(f"   {k:45s} {n_[k] - bad[k]:4d} of {n_[k]:4d} the same")
print("SAME AS THE DIRECT CALCULATION" if not sum(bad.values()) else f"DIFFERENCES: {dict(bad)}")
c12 = cells[11].replace("from google.colab import files", "raise ImportError")
exec(compile(c12, "cell12", "exec"), g)
import contextlib, io, shutil
DT = os.path.join(OUT, "data"); RT = os.path.join(OUT, "run5.9-as-if-right")                  # the analysis on these files, as if everything were answered right; the thesaurus shuffled
os.makedirs(DT, exist_ok=True); shutil.copytree(os.path.join(OUT, "run5.9"), RT, dirs_exist_ok=True)
for f in ("exp5-run59-facts.json", "exp5-run59-older-facts.json"):
    shutil.copy(os.path.join(E, "data", f), DT)
w_ = dict(np.load(os.path.join(E, "data", "exp5-run59-words.npz"))); w_["near"], w_["near_old"] = (w_[k][rng.permutation(len(w_[k]))] for k in ("near", "near_old")); np.savez(os.path.join(DT, "exp5-run59-words.npz"), **w_)
z_ = dict(np.load(os.path.join(RT, "exp5-run5.9-reading.npz"))); z_["answer_ok"] = np.ones_like(z_["answer_ok"]); np.savez(os.path.join(RT, "exp5-run5.9-reading.npz"), **z_)
z_ = dict(np.load(os.path.join(RT, "exp5-run5.9-blocks.npz"))); z_["hid"] = np.where(rng.random(z_["hid"].shape) < .02, 3, z_["hid"]); np.savez(os.path.join(RT, "exp5-run5.9-blocks.npz"), **z_)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    an.main(RT, os.path.join(OUT, "analysis"), DT)
print("the analysis script runs on the files:", len(buf.getvalue().split("\n")), "lines")
open(os.path.join(OUT, "analysis-of-the-tiny-model.txt"), "w").write(buf.getvalue())

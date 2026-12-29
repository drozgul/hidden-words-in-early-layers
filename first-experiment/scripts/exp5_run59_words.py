"""
Exp #5 run 5.9: everything the finder needs, made before the freeze from saved data only (no GPU). Output: data/exp5-run59-words.npz
  forms, lut, whole   the words (tokens with the same letters are one word), token -> word, and whether a token with these letters begins with a space
  df_lens             in how many of the 389 older facts' lists a word appears, for the finder's last layer 2, 5, 8, 10, 12, 15, 20, 30 (saved lists of runs 5.7 and 5.8)
  near_of, near       every token of the new facts, the twins and the older facts, and its 40 nearest REAL words in the model's plain word table: the thesaurus of test 1a. Cosine after the mean
                      vector of all real words is taken out, so that "near" means near in meaning and not near the middle of the table (the CV chat's review, 22 Dec 2026)
  near_old            the first version: 40 nearest tokens of any kind, nothing taken out; many of them are unused filler tokens (a description now)
  df_thes, df_thes_cue, df_thes_old   in how many older facts' thesaurus lists a word appears: all words of the prompt; only the cue's words; the first version
  v1_*                100 older facts of run 5.8 (fixed seed) and their top-25 lists at the last word, layers 0-30
  v2_expected         the finder on the older facts: % in the first 10, run 5.7 and run 5.8
Run it with:   <python> -I scripts/exp5_run59_words.py
"""
import hashlib
import importlib.util
import json
import os
import re

import numpy as np
from tokenizers import Tokenizer

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(E, "data")
sp = importlib.util.spec_from_file_location("an", os.path.join(E, "scripts", "exp5_run59_analyze.py"))
an = importlib.util.module_from_spec(sp)
sp.loader.exec_module(an)
T = Tokenizer.from_file(os.path.join(os.path.dirname(E), "OLMo-2-7B tokenizer", "tokenizer.json"))
V = T.get_vocab_size()
text = [T.decode([t]) for t in range(V)]
word = [an.token_form(x) for x in text]
forms = sorted(set(word) - {""})
at = {w: k for k, w in enumerate(forms)}
lut = np.array([at.get(w, -1) for w in word], dtype=np.int32)
whole = np.zeros(len(forms), bool)
for t, x in enumerate(text):
    if lut[t] >= 0 and re.fullmatch(r" [A-Za-z]+", x):
        whole[lut[t]] = True
js = lambda f: json.load(open(os.path.join(D, f)))["items"]
older, new = js("exp5-run59-older-facts.json"), js("exp5-run59-facts.json")
lists, ref = {}, {}
for run in ("5.7", "5.8"):
    e = np.load(os.path.join(E, "results", f"run {run}", f"exp5-run{run}-everyword.npz"))
    top, off, n = e["top_tokens"], e["offsets"], e["n_prompt"]
    for i, k in enumerate(str(x) for x in e["item_name"]):
        lists[(run, k)] = top[off[i]:off[i] + n[i]]
W0 = dict(forms=np.array(forms), lut=lut, whole=whole, df_lens=np.zeros((len(forms), len(an.LAST_LAYERS)), np.int32), df_thes=np.zeros(len(forms), np.int32))
R = an.Rules(W0)
for x in older:
    for j, L in enumerate(an.LAST_LAYERS):
        W0["df_lens"][:, j] += R.weights(lists[(x["run"], x["name"])][:, :L + 1], x["prompt"]) > 0
enc = lambda p: T.encode(p.rstrip(" "), add_special_tokens=False).ids
u = np.unique(np.concatenate([enc(p) for x in new for p in (x["prompt"], x["twin"])] + [enc(x["prompt"]) for x in older]))
LENS = os.path.join(E, "results", "run 5.8", "lens", "exp5-word-table-bf16.npz")
z = np.load(LENS)
wu, gain = z["wu"], z["gain"].astype(np.float32)
row = lambda a: (lambda v: v / np.linalg.norm(v, axis=1, keepdims=True))((a.astype(np.uint32) << 16).view(np.float32) * gain)
real = np.flatnonzero(lut >= 0)
plain_row = lambda a: (a.astype(np.uint32) << 16).view(np.float32) * gain
middle = sum(plain_row(wu[real[a:a + 8192]]).sum(0, dtype=np.float64) for a in range(0, len(real), 8192)) / len(real)
unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)


def nearest(pool, m, n=40):
    """for every token in u the n nearest tokens of the pool (without itself); m = the vector that is taken out first"""
    Q = unit(plain_row(wu[u]) - m)
    best_c, best_t = np.full((len(u), n + 1), -9, np.float32), np.full((len(u), n + 1), -1, np.int32)
    for a in range(0, len(pool), 8192):
        t = pool[a:a + 8192]
        c = Q @ unit(plain_row(wu[t]) - m).T
        c, t = np.concatenate([best_c, c], 1), np.concatenate([best_t, np.broadcast_to(t, c.shape)], 1)
        k = np.argpartition(-c, n, axis=1)[:, :n + 1]
        best_c, best_t = np.take_along_axis(c, k, 1), np.take_along_axis(t, k, 1)
    best_t = np.take_along_axis(best_t, np.argsort(-best_c, axis=1, kind="stable"), 1)
    return np.stack([r[r != t][:n] for r, t in zip(best_t, u)]).astype(np.int32)


W0["near_of"], W0["near"], W0["near_old"] = u.astype(np.int32), nearest(real, middle.astype(np.float32)), nearest(np.arange(V), np.float32(0))
W0["df_thes_cue"], W0["df_thes_old"] = np.zeros(len(forms), np.int32), np.zeros(len(forms), np.int32)
R = an.Rules(W0)
for x in older:
    t = enc(x["prompt"])
    for k, which in (("df_thes", "all"), ("df_thes_cue", "cue"), ("df_thes_old", "old")):
        W0[k] += R.thesaurus_weights(t, x["prompt"], which, x["cue_tokens"]) > 0
R = an.Rules(W0)
P = np.array([R.place(R.score(lists[(x["run"], x["name"])], x["prompt"]), x["intermediates"][0]) for x in older])
H = {k: np.array([R.place(R.thesaurus(enc(x["prompt"]), x["prompt"], k, x["cue_tokens"]), x["intermediates"][0]) for x in older]) for k in ("all", "cue", "old")}
q = np.array([x["run"] for x in older])
W0["v2_expected"] = np.array([100 * np.mean(P[q == r] <= 10) for r in ("5.7", "5.8")])
v1 = [x["name"] for x in older if x["run"] == "5.8"]
v1 = sorted(v1[i] for i in np.random.default_rng(591).permutation(len(v1))[:100])
W0["v1_names"], W0["v1_top25"] = np.array(v1), np.stack([lists[("5.8", n)][-1][:, :25] for n in v1]).astype(np.int32)
f = os.path.join(D, "exp5-run59-words.npz")
np.savez_compressed(f, **W0)
print(f"{len(forms):,} words; {len(u)} different tokens in the prompts; {os.path.getsize(f) / 1e6:.1f} MB; SHA-256 {hashlib.sha256(open(f, 'rb').read()).hexdigest()}")
print(f"the finder on the 389 older facts, first 10: all {100 * np.mean(P <= 10):.1f}%, run 5.7 {W0['v2_expected'][0]:.1f}%, run 5.8 {W0['v2_expected'][1]:.1f}%; first place {100 * np.mean(P == 1):.1f}%")
for k, n in (("all", "thesaurus of test 1a"), ("cue", "only the cue's words"), ("old", "the first version")):
    print(f"   {n}: first 10 {100 * np.mean(H[k] <= 10):.1f}% (run 5.7 {100 * np.mean(H[k][q == '5.7'] <= 10):.1f}%, run 5.8 {100 * np.mean(H[k][q == '5.8'] <= 10):.1f}%)")
for w in (" Istanbul", " Orleans"):
    t = enc("Fact:" + w)[-1]
    print(f"nearest words of '{w}':", [text[k] for k in R.near[t][:8]], "| first version:", [text[k] for k in R.near_old[t][:8]])

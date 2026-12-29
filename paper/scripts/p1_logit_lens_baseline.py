"""
Paper 1, for version 6 (27 Dec 2026, description; answers point FW4 of the reviewer Fable): the J-lens and the logit lens on the same prompts. 7B model, first experiment (330 facts, 214 completed correctly), layers 0 to 15.
The logit lens applies the output layer directly to the state of a layer. Its first 40 tokens at every token of the prompt were saved in run 5.9 (22 Dec 2026). Same rules as in the paper: shown = first 10; words of the prompt and their pieces left out; control words = hidden words of the other correct facts of the same topic.
Run it with:  <python> -I scripts/p1_logit_lens_baseline.py        Writes figures/p1-logit-lens-baseline.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); STUD = os.path.dirname(P1); E = os.path.join(STUD, "first-experiment"); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
W = np.load(os.path.join(E, "data", "exp5-run59-words.npz")); lut = W["lut"]; forms = [str(f) for f in W["forms"]]; num = {w: i for i, w in enumerate(forms)}; stem = np.array([w[:4] for w in forms]); tk = Tokenizer.from_file(os.path.join(STUD, "OLMo-2-7B tokenizer", "tokenizer.json")); NN = np.load(os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz"))["near20"][:, :10]
z = np.load(os.path.join(E, "results", "run 5.9", "exp5-run5.9-reading.npz")); name, kind, off, ids, ok = z["name"], z["kind"], z["offsets"], z["token_ids"], z["answer_ok"]; TJ, TL = z["top_lens"][:, :16], z["top_logit"]; items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")) if x["set"] == "old59"}; R = []
own = {str(n): i for i, (n, k) in enumerate(zip(name, kind)) if str(n) in items and k == 0}; print("prompts of the first experiment found:", len(own), "| answered right:", sum(int(ok[i]) for i in own.values()))
for n, i in own.items():
    if not ok[i]: continue
    x = items[n]; a, b = off[i], off[i + 1]; h = num[an.plain(x["hidden"])]; ban = np.zeros(len(forms), bool); assert len(x["cue_tokens"][0]) and b - a == x["n"][0], n
    for w in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()):
        for v in (w, w + "s", w.rstrip("s")):
            if v in num: ban[num[v]] = True
    pc = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; no = ban | (stem == stem[h]); d = dict(t=x["family"], h=h)
    for lens, T in (("J-lens", TJ), ("logit lens", TL)):
        L = lut[T[a:b][:, :, :10]]
        for lab, k in (("first half", 16), ("first third", 11)):
            s = np.unique(L[:, :k]); s = s[s >= 0]; src = s[~no[s]]; src = src[NN[src, 0] >= 0]; near = np.unique(NN[src]); d[lens, lab] = (set(s[~ban[s]].tolist()), set(near[(near >= 0) & ~ban[near]].tolist()))
    f = [l for l in range(16) if (lut[TL[a:b][:, l, :10]] == h).any()]; d["first logit"] = f[0] if f else 99; f = [l for l in range(16) if (lut[TJ[a:b][:, l, :10]] == h).any()]; d["first J"] = f[0] if f else 99; R.append(d)
T = np.array([r["t"] for r in R]); H = np.array([r["h"] for r in R]); O = {"n": len(R)}; V = {}
for lens in ("J-lens", "logit lens"):
    for lab in ("first third", "first half"):
        q = np.full((len(R), 2, 2), np.nan)
        for i, r in enumerate(R):
            s, p = r[lens, lab]; f = lambda k: (k in s, k in s or k in p); q[i, 0] = f(int(H[i])); c = [int(H[j]) for j in np.flatnonzero((T == T[i]) & (H != H[i]))]
            if c: q[i, 1] = np.mean([f(k) for k in c], 0)
        k = ~np.isnan(q[:, 1, 0]); V[lens, lab] = q
        for j, m in enumerate(("itself", "itself or planet")): O[f"{lens}, {lab}, {m}"] = {"hidden": an.interval(q[:, 0, j], T, 95), "control": an.interval(q[k, 1, j], T[k], 95), "difference, 99%": an.interval(q[k, 0, j] - q[k, 1, j], T[k], 99)}
for lab in ("first third", "first half"): O[f"J-lens minus logit lens, itself, {lab}, 99%"] = an.interval(V["J-lens", lab][:, 0, 0] - V["logit lens", lab][:, 0, 0], T, 99)
O["first layer of the hidden word (middle of those shown): J-lens, logit lens"] = [float(np.median([r["first J"] for r in R if r["first J"] < 99])), float(np.median([r["first logit"] for r in R if r["first logit"] < 99] or [np.nan]))]
json.dump(O, open(os.path.join(P1, "figures", "p1-logit-lens-baseline.json"), "w"), indent=1); [print(f"{a:60s} {b}") for a, b in O.items()]

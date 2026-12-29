"""
Paper 1 (28 Dec 2026): numbers for version 6.36, asked for by the review of version 6.35 (Fable, science). Rules of the paper; every program part first gives the known values of the paper (assert).
  borders     where does the sharpness begin to rise, and what is the main result with other borders of the sensory layers (persistence, start of the rise, lens vectors, rule of the paper)?
  depth       first third / rest of the first half / rest of the sensory layers: hidden word and control words at the cue, after the cue, last token, needed minus not needed
  layers      hidden word and control words at the cue in every single layer          new        13B model: the 236 new prompts alone and the 197 prompts of the first experiment
  all facts   without the condition that the first prompt was completed correctly       topics     number and size of the topics          excluded   control words that are words of the prompt
Run it with:  <python> -I scripts/p1_after_review.py       Writes figures/p1-after-review.json
"""
import json, os, re, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); J = lambda n: json.load(open(os.path.join(P1, "figures", n + ".json"), encoding="utf8")); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); IT = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; LG, S5 = J("p1-layer-groups"), J("p1-sensory-numbers"); A = json.load(open(os.path.join(P1, "results", "run 5.12", "p1-run512-analysis.json"))); O = {}
for m in ("7B", "13B"):
    k = np.array(A[m]["sharpness"]); p = np.array(A[m]["persistence"]); N = len(k); c = 100 * k / k[1:N - 1].max(); top_, up = int(np.argmax(k[1:N - 1])) + 1, c[:round(N / 3)].max(); rise = next(l for l in range(1, N) if (c[l:top_ + 1] > up).all())          # from this layer on, the sharpness stays above all values of the first third
    E = int(LG[m]["sensory"][1]); per = next(l for l in range(1, N - 3) if all(p[l + j] > .5 * p[1:N - 1].max() for j in range(3))); vec = LG[m]["cka"]["second_block"][0]; R = dict(sharpness_percent_of_maximum=[round(float(v), 1) for v in c], highest_in_first_third=round(float(up), 1), rise_begins_in_layer=rise, first_above={str(q): next(l for l in range(1, N) if c[l] > q) for q in (15, 20, 25, 50)}, depth={"persistence": round(100 * per / N, 1), "rise": round(100 * rise / N, 1), "lens vectors": round(100 * vec / N, 1), "rule": round(100 * (E + 1) / N, 1)})
    z = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); off, top, place, ids, name, cond, ok = z["offsets"], z["top"][:, :, :10], z["place"], z["token_ids"], z["name"].astype(str), z["cond"], z["ok"]; W = z["forms"].astype(str); num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); row = {(n, int(q)): i for i, (n, q) in enumerate(zip(name, cond))}
    def prepare(only_ok):
        P = []
        for i in np.flatnonzero((cond == 0) & ((ok == 1) | (not only_ok))):
            x = IT[name[i]]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; ban = np.zeros(len(W), bool); ban[[num[v] for w in re.findall("[a-z]+", x["sentences"][0].lower()) for v in (w, w + "s", w.rstrip("s")) if v in num]] = True; pc = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; q = x["cue_tokens"][0]; P.append(dict(t=x["family"], h=h, ban=ban, cue=a + np.array(q), after=np.arange(a + max(q) + 1, b), last=b - 1, set=x["set"], n=name[i]))
        T, H = np.array([d["t"] for d in P]), np.array([d["h"] for d in P])
        for d in P: d["ctl"] = H[(T == d["t"]) & (H != d["h"])]
        return P, T, H
    P, T, H = prepare(True); mean = lambda v: round(100 * float(np.nanmean(v)), 1)
    hid = lambda d, rows, lo, hi: bool((place[rows, lo:hi] <= 10).any()) if len(rows) else False
    def ctl(d, rows, lo, hi):
        if not len(d["ctl"]): return np.nan
        w = np.unique(top[rows][:, lo:hi]); s = set(w[(w >= 0)].tolist()); return np.mean([int(g) in s and not d["ban"][g] for g in d["ctl"]])
    third, h2 = round(N / 3), N // 2; ci = lambda v, t=T, l=95: an.interval([q for q in v if q == q], [u for q, u in zip(v, t) if q == q], l)
    R["borders"] = {lab: dict(layers=[0, b - 1], hidden=ci([hid(d, d["cue"], 0, b) for d in P]), control=ci([ctl(d, d["cue"], 0, b) for d in P])) for lab, b in (("persistence", per), ("first third", third), ("start of the rise of the sharpness", rise), ("first half", h2), ("lens vectors", vec), ("rule of the paper", E + 1))}; assert R["borders"]["rule of the paper"]["hidden"][0] == S5[m]["sensory | cue"]["itself"]["hidden"][0] and R["borders"]["first third"]["control"][0] == S5[m]["first third | cue"]["itself"]["control"][0]
    R["depth"], R["by depth"] = R["depth"], {}
    for lab, lo, hi in (("first third", 0, third), ("rest of the first half", third, h2), ("rest of the sensory layers", h2, E + 1)):
        need = np.array([hid(d, d["cue"], lo, hi) for d in P], float); no = np.array([bool((place[(lambda i: off[i] + np.array(IT[d["n"]]["cue_tokens"][1]))(row[d["n"], 1]), lo:hi] <= 10).any()) for d in P], float); R["by depth"][lab] = dict(layers=[lo, hi - 1], cue=mean(need), control=mean([ctl(d, d["cue"], lo, hi) for d in P]), after=mean([hid(d, d["after"], lo, hi) for d in P]), last=mean([hid(d, [d["last"]], lo, hi) for d in P]), needed_minus_not_needed=ci(need - no))
    R["single layers, cue"] = dict(hidden=[mean([hid(d, d["cue"], l, l + 1) for d in P]) for l in range(N - 1)], control=[mean([ctl(d, d["cue"], l, l + 1) for d in P]) for l in range(N - 1)]); R["single layers, last token"] = dict(hidden=[mean([hid(d, [d["last"]], l, l + 1) for d in P]) for l in range(N - 1)], control=[mean([ctl(d, [d["last"]], l, l + 1) for d in P]) for l in range(N - 1)])
    if m == "13B":
        for lab, g in (("new prompts", lambda d: d["set"] != "old59"), ("prompts of the first experiment", lambda d: d["set"] == "old59")):
            Q = [d for d in P if g(d)]; t = [d["t"] for d in Q]; HQ, TQ = np.array([d["h"] for d in Q]), np.array(t); keep = [d["ctl"] for d in Q]
            for d in Q: d["ctl"] = HQ[(TQ == d["t"]) & (HQ != d["h"])]                                    # control words only from the same group of prompts
            R[lab] = dict(n=len(Q), **{r: dict(hidden=ci([hid(d, d["cue"], 0, b) for d in Q], t), control=ci([ctl(d, d["cue"], 0, b) for d in Q], t)) for r, b in (("sensory", E + 1), ("first third", third), ("first half", h2))})
            for d, k_ in zip(Q, keep): d["ctl"] = k_
    F, TF, HF = prepare(False); R["all facts"] = dict(n=len(F), **{r: dict(hidden=ci([hid(d, d["cue"], 0, b) for d in F], TF), control=ci([ctl(d, d["cue"], 0, b) for d in F], TF)) for r, b in (("sensory", E + 1), ("first third", third))})
    u, cnt = np.unique(T, return_counts=True); R["topics"] = dict(number=len(u), smallest=int(cnt.min()), largest=int(cnt.max()), median=float(np.median(cnt))); R["excluded control words"] = [int(sum(d["ban"][g] for d in P for g in d["ctl"])), int(sum(len(d["ctl"]) for d in P))]; O[m] = R
    print(f"\n#### {m}"); [print("  ", a, "|", b if not isinstance(b, dict) else json.dumps(b)[:1500]) for a, b in R.items()]
json.dump(O, open(os.path.join(P1, "figures", "p1-after-review.json"), "w"), indent=1)

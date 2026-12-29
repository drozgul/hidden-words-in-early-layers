"""
Paper 1 (27 Dec 2026): comparison with two public code projects that read the hidden country at the name with the J-lens. (1) Quispe, jlens-open-models, experiment 04 (country -> capital token; result tables <model>_readout.csv, downloaded, only read). (2) Our own facts, divided into countries, US states and all other topics: hidden word among the first 10 words, first third of the layers, every token; and at the last token of the name alone, best single layer. Control words as in the paper. Writes figures/p1-kind-of-hidden-word.json (no CI with fewer than five topics).
Run it with:  <python> -I scripts/p1_compare_public_code.py <folder with the downloaded tables>
"""
import csv, glob, json, os, sys, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
print("QUISPE: hidden country among the first 10 words at the capital's last token (share of 172 prompts, countries with one token), and at the last token of the prompt")
for f in sorted(glob.glob(os.path.join(sys.argv[1], "q_read_*.csv"))):
    R = [r for r in csv.DictReader(open(f))]; g = lambda p, le: {int(r["layer"]): (float(r["top10"]), float(r["median"])) for r in R if r["position"] == p and r["lens"] == le}; J, G, E = g("capital", "J-lens"), g("capital", "logit lens") or g("capital", "logit"), g("last", "J-lens"); n = max(J) + 1; th = [k for k in J if k < round((n + 1) / 3)]
    b = max(th, key=lambda k: J[k][0]); first = next((k for k in sorted(J) if J[k][0] >= .5), None); print(f"  {os.path.basename(f)[7:-4]:18s} layers 0-{n - 1:2d} | first third (to layer {max(th)}): best layer {b}, {100 * J[b][0]:.0f}% (median place {J[b][1]:.0f}); logit lens there {100 * G[b][0]:.0f}% | half of the prompts first in layer {first} | last token of the prompt, first third: at most {100 * max(E[k][0] for k in th if k in E):.0f}%, best at all {100 * max(v[0] for v in E.values()):.0f}%")
print("  lenses in the tables:", sorted({r["lens"] for r in R}))
items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json")); CO = {"africa", "americas-oceania", "asia", "europe", "middle-east"}
import re
from tokenizers import Tokenizer
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); OUT = {}
src = open(os.path.join(P1, "scripts", "p1_name_page_data.py"), encoding="utf8").read(); LAND = set(re.search(r'COUNTRIES = "([^"]+)"', src).group(1).split()); STATE = set(re.search(r'STATES = "([^"]+)"', src).group(1).split())
for M in ("7B", "13B"):
    q = np.load(os.path.join(P1, "results", "run 5.10", M, f"p1-run510-{M}.npz")); off, ok, cond, name, top, place, ids = (q[k] for k in ("offsets", "ok", "cond", "name", "top", "place", "token_ids")); W = [str(w) for w in q["forms"]]; num = {w: i for i, w in enumerate(W)}; stem = np.array([w[:4] for w in W]); N = int(q["n_layers"]); k = round(N / 3); facts = {x["name"]: x for x in items}; P = []
    for i in range(len(name)):
        if cond[i] == 0 and ok[i] == 1:
            x = facts[str(name[i])]; a, b = int(off[i]), int(off[i + 1]); h = num[an.plain(x["hidden"])]; ban = np.zeros(len(W), bool)
            for w in re.findall("[a-z]+", x["sentences"][0].lower()):
                for v in (w, w + "s", w.rstrip("s")):
                    if v in num: ban[num[v]] = True
            pc = {tk.decode([int(t)]).strip().lower() for t in ids[a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; w = an.plain(x["hidden"]); P.append(dict(t=x["family"], h=h, kind="countries" if w in LAND else "US states" if w in STATE else "other topics", S=set(np.unique(top[a:b, :k, :10]).tolist()), ban=ban, name=(place[a + max(x["cue_tokens"][0]), :k] <= 10)))
    T = np.array([p["t"] for p in P]); H = np.array([p["h"] for p in P]); K = np.array([p["kind"] for p in P]); hit = np.array([p["h"] in p["S"] for p in P], float); ctl = np.array([np.mean([c in p["S"] and not p["ban"][c] for c in H[(T == p["t"]) & (H != p["h"])]]) if ((T == p["t"]) & (H != p["h"])).any() else np.nan for p in P]); nm = np.array([p["name"] for p in P])
    print(f"\nOURS, {M}: first third (layers 0-{k - 1}), first 10 words")
    OUT[M] = {}
    for kd in ("countries", "US states", "other topics", "all"):
        g = (K == kd) if kd != "all" else np.ones(len(P), bool); s = nm[g].mean(0); u = g & ~np.isnan(ctl); e = an.interval(hit[g], T[g], 95); c_ = an.interval(ctl[u], T[u], 95); few = len(set(T[g])) < 5; OUT[M][kd] = dict(n=int(g.sum()), topics=len(set(T[g])), hidden=e[:1] if few else e, control=c_[:1] if few else c_); print(f"  {kd:13s} n {g.sum():3d}, {len(set(T[g])):2d} topics | every token: hidden word {100 * hit[g].mean():.1f}%, control words {100 * np.nanmean(ctl[g]):.1f}% | last token of the name alone: any layer {100 * nm[g].any(1).mean():.1f}%, best layer {int(s.argmax())} with {100 * s.max():.1f}%")
json.dump(OUT, open(os.path.join(P1, "figures", "p1-kind-of-hidden-word.json"), "w"), indent=1); print(json.dumps(OUT))

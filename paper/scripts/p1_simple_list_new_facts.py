"""
Paper 1 (26 Dec 2026, description): 1  the frozen simple list of run 5.9 (finder, layers 0-15, first 40 places, rarity from older facts) on the new prompts of run 5.10: how often is the hidden word among its first 10 words?
2  the place of the hidden word at the token and layer where a planet appears first (planet before hidden word).       Run it with:  <python> -I scripts/p1_simple_list_new_facts.py "<run folder with p1-run510-7B.npz>"
"""
import importlib.util, json, os, re, sys
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment"); sp = importlib.util.spec_from_file_location("an", os.path.join(E, "scripts", "exp5_run59_analyze.py")); an = importlib.util.module_from_spec(sp); sp.loader.exec_module(an); R = an.Rules(dict(np.load(os.path.join(E, "data", "exp5-run59-words.npz")))); z = np.load(os.path.join(sys.argv[1], "p1-run510-7B.npz")); tt, off, ok, place, top, NN = z["top_token"], z["offsets"], z["ok"], z["place"], z["top"][:, :, :10], z["near20"][:, :10]
row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; P, t, H, X = [], [], [], []; pp = []
for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]:
    i = row.get((x["name"], 0))
    if i is None or ok[i] != 1: continue
    s = slice(off[i], off[i + 1]); S = R.score(tt[s], x["sentences"][0]); h = R.at[an.plain(x["hidden"])]; P.append(R.place(S, x["hidden"])); t.append(x["family"]); H.append(h); X.append(S); L = top[s]; ban = {R.at[q] for q in re.findall(r"[a-z]+", x["sentences"][0].lower()) if q in R.at}; done = False
    for l in range(16):
        if (L[:, l] == h).any(): break
        for a in range(L.shape[0]):
            if any(k >= 0 and k not in ban and R.forms[k][:4] != R.forms[h][:4] and h in NN[k] for k in L[a, l]): pp.append(int(place[s][a, l])); done = True; break
        if done: break
P, t, H = np.array(P), np.array(t), np.array(H); c = [np.mean([(X[i] >= X[i][h]).sum() <= 10 and X[i][h] > 0 for h in H[(t == t[i]) & (H != H[i])]]) for i in range(len(P)) if ((t == t[i]) & (H != H[i])).any()]; print(f"simple list on {len(P)} new facts: hidden word among the first 10: {an.interval((P <= 10) * 1.0, t, 1, level=95)}, first 1: {100 * (P <= 1).mean():.1f}%, control words of the same topic, first 10: {100 * np.mean(c):.1f}%")
pp = np.array(pp); print(f"planet first ({len(pp)}): place of the hidden word at that moment, middle {np.median(pp):.0f}, quarter to three quarters {np.percentile(pp, 25):.0f} to {np.percentile(pp, 75):.0f}; further than place 100: {100 * (pp > 100).mean():.0f}%")

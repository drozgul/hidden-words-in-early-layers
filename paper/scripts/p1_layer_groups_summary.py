"""
Paper 1, run 5.12 (27 Dec 2026): all numbers about the groups of layers that the manuscript and the supplement use, in one file. The rule and the tests come from p1_run512_analyze.py. Added after the results were seen (description only): the shares of the maximum in the first third, the beginning with the persistence alone, and the same rule with the persistence as log probability (the calculation of Gurnee et al. 2026).
Run it with:  <python> -I scripts/p1_layer_groups_summary.py       Writes figures/p1-layer-groups.json
"""
import importlib.util, json, os
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(P1, "results", "run 5.12"); sp = importlib.util.spec_from_file_location("a", os.path.join(P1, "scripts", "p1_run512_analyze.py")); a = importlib.util.module_from_spec(sp); sp.loader.exec_module(a); R = json.load(open(os.path.join(D, "p1-run512-analysis.json"))); TM = json.load(open(os.path.join(D, "p1-run512-tokenmap-analysis.json"), encoding="utf8")); O = {}
def runs(ok):
    """longest unbroken run of True, as (first, last)"""
    best = cur = None
    for l in sorted(ok): cur = (cur[0], l) if cur and l == cur[1] + 1 else (l, l); best = cur if best is None or cur[1] - cur[0] > best[1] - best[0] else best
    return best
for m in ("7B", "13B"):
    r = R[m]; N, T, H = r["blocks"], a.THIRD[m], a.HALF[m]; z = dict(np.load(os.path.join(D, f"p1-run512-{m}.npz"))); k, p, n = a.measures(z); lp = (z["logp_adjacent"] - z["logp_shuffled"]).mean(1); I = np.arange(1, N - 1); S = lambda v, last=N - 1: 100 * np.asarray(v) / np.asarray(v)[1:last].max(); s, q, g, nx = S(k), S(p), S(lp), S(n, N); up = lambda v: [int(l) for l in I if v[l] > 50]; rng = np.random.default_rng(20261227); st = []
    for _ in range(10000):
        i = rng.integers(0, 200, 200); kk, _, nn = a.measures(z, i); b = a.band(kk, (z["logp_adjacent"][:, i] - z["logp_shuffled"][:, i]).mean(1), nn); st.append(b if b else (np.nan, np.nan))
    st = np.array(st, float); O[m] = dict(layers=N, workspace=r["workspace"], start=r["start_95"], end=r["end_95"], test1=r["test1"], test2=r["test2"], depth=[round(100 * x / N, 1) for x in r["workspace"]], sensory=[0, r["workspace"][0] - 1], motor=[r["workspace"][1] + 1, N - 1], sharpness=dict(top_layer=int(1 + np.argmax(k[1:-1])), first_third=round(float(s[:T + 1].max()), 1), first_half=round(float(s[:H + 1].max()), 1), above=runs(up(s))), persistence=dict(top_layer=int(1 + np.argmax(p[1:-1])), first_third=round(float(q[:T + 1].max()), 1), above=runs(up(q))),
        persistence_logp=dict(top_layer=int(1 + np.argmax(lp[1:-1])), first_third=round(float(g[:T + 1].max()), 1), above=runs(up(g)), workspace=list(a.band(k, lp, n)), start=[float(x) for x in np.nanpercentile(st[:, 0], [2.5, 97.5])], end=[float(x) for x in np.nanpercentile(st[:, 1], [2.5, 97.5])]), next_word=dict(first_third=round(float(nx[:T + 1].max()), 1), above=runs(up(nx))), border=r["border"], border_share={w: round(100 * r["border"][w][0] / N, 1) for w in r["border"]}, name=r["name"], tokenmap={g_: {w: TM[m][g_][w] for w in ("lists", "prompts", "hidden word", "planet", "moon", "any of the three")} for g_ in ("A", "B")}, tokenmap_examples=len(TM[m]["examples"])); print(m, json.dumps({x: v for x, v in O[m].items() if x != "tokenmap"}))
O["13B minus 7B"] = R["13B minus 7B"]; json.dump(O, open(os.path.join(P1, "figures", "p1-layer-groups.json"), "w"), indent=1)

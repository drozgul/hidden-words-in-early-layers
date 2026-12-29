"""
Paper 1, run 5.12: the fixed rules and the analysis ("Run 5.12 - test plan (layer groups).md").
Workspace (rule of run 5.1): layers 1 to N-2 in which the sharpness (kurtosis minus the random baseline) and the persistence (first word at t also first at t+1, minus a shuffled partner) are above half of their maximum (over layers 1 to N-2) and the next word (first word = the model's own next word) is below half of its maximum (over layers 1 to N-1); the longest unbroken run, at least 3 layers. Before it: sensory layers; after it: motor layers.
  TEST 1  the workspace begins after our first third:  start > 10 (7B), > 12 (13B)      TEST 2  ... after our first half:  start > 15 (7B), > 19 (13B)
          passed = the lower end of the 95% interval of the start (10,000 resamples of the texts) lies above this layer; not passed also if there is no workspace by the rule
  border  for sharpness and persistence: number of layers between the last layer below 25% and the last layer below 75% of the maximum before the maximum (with interpolation); no pass mark
  name    first third: mean sharpness at the tokens of the name minus the other tokens of the same prompt (without start mark, "Fact" and ":"), interval over topics; also only tokens before the name, after it, at the same position in other prompts, and content words; no pass mark
Run it with:  <python> -I scripts/p1_run512_analyze.py ["<results folder>"]      Writes p1-run512-analysis.txt and .json there
"""
import json, os, sys
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); THIRD, HALF, DRAWS = {"7B": 10, "13B": 12}, {"7B": 15, "13B": 19}, 10000
SMALL = set("the of that which who whom whose where when is was are were be been a an and or to in on at by for with from as his her its their our it he she they this these those has had have did does do not no most first one after before into up out over under about than then many".split())

def band(k, a, n):
    """k, a, n: values for layers 0 ... N-1. Returns (first, last) layer of the workspace or None"""
    N = len(k); c = np.arange(1, N - 1); ok = (k[c] > .5 * k[c].max()) & (a[c] > .5 * a[c].max()) & (n[c] < .5 * n[1:].max()); best, cur = [], []
    for l, o in zip(c, ok):
        cur = cur + [int(l)] if o else []
        if len(cur) > len(best): best = cur
    return (best[0], best[-1]) if len(best) >= 3 else None

def width(v):
    """layers between the last value below 25% and the last value below 75% of the maximum, before the maximum (interpolated)"""
    v = np.asarray(v, float); top = 1 + int(np.argmax(v[1:-1])); m = v[top]; out = []
    for q in (.25, .75):
        b = [l for l in range(top) if v[l] < q * m]
        if not b: return np.nan
        l = b[-1]; out.append(l + (q * m - v[l]) / (v[l + 1] - v[l]))
    return out[1] - out[0]

def measures(z, idx=None):
    s = slice(None) if idx is None else idx; m = lambda k: z[k][:, s].mean(1); return m("K") - z["K_random"], m("A_adjacent") - m("A_shuffled"), m("N1")

def interval(v): v = np.asarray(v, float); v = v[~np.isnan(v)]; return [round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])] if len(v) else [None, None]

def cluster(v, topic, seed=512):
    """mean over prompts and 95% interval, whole topics drawn"""
    v, topic = np.asarray(v, float), np.asarray(topic); ok = ~np.isnan(v); v, topic = v[ok], topic[ok]; u, c = np.unique(topic, return_inverse=True); s, n = np.bincount(c, v), np.bincount(c); r = np.random.default_rng(seed).integers(0, len(u), (DRAWS, len(u))); b = s[r].sum(1) / n[r].sum(1); return [round(float(x), 3) for x in (v.mean(), *np.percentile(b, [2.5, 97.5]))]

def analyse(z, size, prompts, words, say):
    N = int(z["n_layers"]); T = z["K"].shape[1]; k, a, n = measures(z); b = band(k, a, n); rng = np.random.default_rng(20261227); S, E_, WK, WA = [], [], [], []
    for _ in range(DRAWS):
        kk, aa, nn = measures(z, rng.integers(0, T, T)); q = band(kk, aa, nn); S.append(q[0] if q else np.nan); E_.append(q[1] if q else np.nan); WK.append(width(kk)); WA.append(width(aa))
    none = float(np.isnan(S).mean()); lo, hi = interval(S); passed = lambda x: bool(b is not None and none < .025 and lo is not None and lo > x)
    out = dict(blocks=N, texts=T, workspace=b, start_95=[lo, hi], end_95=interval(E_), without_workspace=none, test1=passed(THIRD[size]), test2=passed(HALF[size]), sharpness=[round(float(x), 4) for x in k], persistence=[round(float(x), 4) for x in a], next_word=[round(float(x), 4) for x in n], next_ten=[round(float(x), 4) for x in z["N10"].mean(1)], next_word_logit_lens=[round(float(x), 4) for x in z["N1_logit"].mean(1)], persistence_logp=[round(float(x), 4) for x in (z["logp_adjacent"] - z["logp_shuffled"]).mean(1)], dim90=[round(float(x), 4) for x in z["dim90"]],
               border=dict(sharpness=[round(float(width(k)), 2), *interval(WK)], persistence=[round(float(width(a)), 2), *interval(WA)]), _draws=(np.array(WK) / N, np.array(WA) / N))
    say(f"\n{'=' * 90}\nOLMo-2-{size}-Instruct, {N} blocks, {T} texts"); say("layer  sharpness  persistence  next word  next ten  dimensions 90%   group"); f3 = lambda x: f"{x:9.3f}"
    for l in range(N): g = "" if b is None else "sensory" if l < b[0] else "WORKSPACE" if l <= b[1] else "motor"; say(f"{l:5d} {f3(k[l])} {f3(a[l])}    {f3(n[l])} {f3(z['N10'][l].mean())}  {f3(z['dim90'][l])}        {g}")
    say(f"WORKSPACE (rule): " + (f"layers {b[0]} to {b[1]} of 0 to {N - 1}; start {b[0]} (95% interval {lo} to {hi}), end {b[1]} ({out['end_95'][0]} to {out['end_95'][1]}); {100 * b[0] / N:.0f}% to {100 * b[1] / N:.0f}% of the depth" if b else "none") + f"; resamples without a workspace: {100 * none:.1f}%")
    say(f"TEST 1 (begins after layer {THIRD[size]}, our first third): {'PASS' if out['test1'] else 'NOT PASSED'}\nTEST 2 (begins after layer {HALF[size]}, our first half):  {'PASS' if out['test2'] else 'NOT PASSED'}"); say(f"border, layers from 25% to 75%: sharpness {out['border']['sharpness']}, persistence {out['border']['persistence']}")
    off, PK, nm = z["prompt_offsets"], z["prompt_K"], [str(x) for x in z["prompt_name"]]; P = {p["name"]: p for p in prompts}; first = slice(0, THIRD[size] + 1); D = {x: [] for x in ("all other tokens", "tokens before the name", "tokens after the name", "content words of the question", "same position in other prompts")}; tp = []; curve = []; pos_sum = {}
    is_name = np.zeros(len(PK), bool); at = np.concatenate([np.arange(off[i + 1] - off[i]) for i in range(len(nm))]); [is_name.__setitem__(off[i] + np.array(P[x]["cue"]), True) for i, x in enumerate(nm)]; m3 = PK[:, first].mean(1); oth = ~is_name & (at > 2); pos_mean = {p: m3[oth & (at == p)].mean() for p in np.unique(at) if (oth & (at == p)).sum() >= 20}
    for i, x in enumerate(nm):
        o, e = off[i], off[i + 1]; c = np.array(P[x]["cue"]); t = np.arange(3, e - o); r = np.array([q for q in t if q not in set(c.tolist())], int); v = m3[o:e]; nv = v[c].mean(); mean = lambda q: v[q].mean() if len(q) else np.nan; w = [q for q in r if q < c[0] and words(P[x]["ids"][q]).strip().lower() not in SMALL and words(P[x]["ids"][q]).strip().isalpha()]
        D["all other tokens"].append(nv - mean(r)); D["tokens before the name"].append(nv - mean(r[r < c[0]])); D["tokens after the name"].append(nv - mean(r[r > c[-1]])); D["content words of the question"].append(nv - mean(np.array(w, int))); q = [pos_mean[p] for p in c if p in pos_mean]; D["same position in other prompts"].append(v[[p for p in c if p in pos_mean]].mean() - np.mean(q) if q else np.nan); tp.append(P[x]["topic"]); curve.append((PK[o:e][c].mean(0), PK[o:e][r].mean(0)))
    out["name"] = {x: cluster(v, tp) for x, v in D.items()}; cv = np.array(curve).mean(0); out["name_curve"], out["other_curve"] = [[round(float(y), 4) for y in q] for q in cv]; say(f"\nAT THE NAME, first third (layers 0 to {THIRD[size]}), {len(nm)} prompts: sharpness of the name {np.nanmean([m3[off[i]:off[i + 1]][P[x]['cue']].mean() for i, x in enumerate(nm)]):.3f}; name minus ..."); [say(f"  {x:32s} {v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})") for x, v in out["name"].items()]
    return out

def main(folder):
    lines = []; say = lambda s: (lines.append(s), print(s)); prompts = json.load(open(os.path.join(P1, "data", "p1-run512-prompts.json"), encoding="utf8")); from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; words = lambda t: memo.setdefault(int(t), tk.decode([int(t)])); R = {s: analyse(dict(np.load(os.path.join(folder, f"p1-run512-{s}.npz"))), s, prompts, words, say) for s in ("7B", "13B") if os.path.exists(os.path.join(folder, f"p1-run512-{s}.npz"))}
    if len(R) == 2:
        say(f"\n{'=' * 90}\nIS THE BORDER SHARPER IN THE 13B? layers from 25% to 75%, as a share of all layers, 13B minus 7B (below 0 = sharper in the 13B)"); R["13B minus 7B"] = {}
        for j, w in enumerate(("sharpness", "persistence")): a, b = R["13B"]["_draws"][j], R["7B"]["_draws"][j]; v = R["13B"]["border"][w][0] / R["13B"]["blocks"] - R["7B"]["border"][w][0] / R["7B"]["blocks"]; lo, hi = np.nanpercentile(100 * (a - b), [2.5, 97.5]); R["13B minus 7B"][w] = [round(100 * v, 1), round(float(lo), 1), round(float(hi), 1)]; say(f"  {w:12s} {100 * v:+.1f}% of the depth (95% interval {lo:+.1f} to {hi:+.1f})")
    [q.pop("_draws", None) for q in R.values()]; open(os.path.join(folder, "p1-run512-analysis.txt"), "w", encoding="utf8").write("\n".join(lines) + "\n"); json.dump(R, open(os.path.join(folder, "p1-run512-analysis.json"), "w"), indent=1); return R
if __name__ == "__main__": main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(P1, "results", "run 5.12"))

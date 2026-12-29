"""
Paper 1, run 5.12: tests the analysis program with invented data whose true answer is known, before any real result exists. Six cases x 2 models. Run it with:  <python> -I scripts/p1_run512_test_synthetic.py
"""
import importlib.util, json, os
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = importlib.util.spec_from_file_location("a", os.path.join(P1, "scripts", "p1_run512_analyze.py")); a = importlib.util.module_from_spec(sp); sp.loader.exec_module(a); a.DRAWS = 1500; prompts = json.load(open(os.path.join(P1, "data", "p1-run512-prompts.json"), encoding="utf8")); from tokenizers import Tokenizer
tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); words = lambda t: tk.decode([int(t)]); res = []
def fake(N, start, end, slope, name=0., pos=0., seed=0, noise=.15, T=200):
    """sharpness and persistence rise around `start` (half of the maximum there), the next word rises around `end`; slope = layers from 25% to 75%"""
    r = np.random.default_rng(seed); l = np.arange(N); s = lambda c, w: 1 / (1 + np.exp(-(l - c) * 2 * np.log(3) / w)); up, late = s(start - .5, slope), s(end + .5, 2.); t = lambda v, sd: np.maximum(v[:, None] + r.normal(0, sd, (N, T)), -.5).astype(np.float32); K = .7 * up; A = .1 * up * (1 - .95 * late); off = np.concatenate([[0], np.cumsum([len(p["ids"]) for p in prompts])]); PK = r.normal(.3, .3, (off[-1], N)).astype(np.float32); PK += (pos * np.concatenate([np.arange(len(p["ids"])) for p in prompts]))[:, None]
    for i, p in enumerate(prompts): PK[off[i] + np.array(p["cue"])] += name
    return dict(K=t(K + .2, noise), K_random=np.full(N, .2), A_adjacent=t(A + .02, .03), A_shuffled=np.full((N, T), .02, np.float32), logp_adjacent=t(A, .1), logp_shuffled=np.zeros((N, T), np.float32), N1=t(.6 * late, .04), N10=t(.8 * late, .04), N1_logit=t(.6 * late, .04), dim90=.5 * up, n_layers=N, prompt_offsets=off, prompt_K=PK, prompt_name=np.array([p["name"] for p in prompts]))
def check(name, cond, extra=""): res.append(bool(cond)); print(f"{'ok   ' if cond else 'WRONG'} {name} {extra}")
quiet = lambda s: None
for size, N in (("7B", 32), ("13B", 40)):
    H, T3 = a.HALF[size], a.THIRD[size]
    r = a.analyse(fake(N, H + 7, N - 4, 5), size, prompts, words, quiet); check(f"{size} late workspace: both tests pass", r["test1"] and r["test2"] and abs(r["workspace"][0] - (H + 7)) <= 1, str((r["workspace"], r["start_95"], r["border"]["sharpness"])))
    r = a.analyse(fake(N, T3 + 3, N - 4, 3, seed=1), size, prompts, words, quiet); check(f"{size} workspace between third and half: only test 1", r["test1"] and not r["test2"], str((r["workspace"], r["start_95"])))
    r = a.analyse(fake(N, 6, N - 4, 3, seed=2), size, prompts, words, quiet); check(f"{size} early workspace: no test passes", not r["test1"] and not r["test2"], str((r["workspace"], r["start_95"])))
    z = fake(N, H + 7, N - 4, 5, seed=3); z["A_adjacent"] = z["A_adjacent"][::-1].copy(); r = a.analyse(z, size, prompts, words, quiet); check(f"{size} persistence only in the first layers: no workspace, no test passes", r["workspace"] is None and not r["test1"] and not r["test2"], str(r["workspace"]))
    r = a.analyse(fake(N, H + 7, N - 4, 5, name=.25, seed=4), size, prompts, words, quiet)["name"]; check(f"{size} name sharper by 0.25: found by all five comparisons", all(abs(v[0] - .25) < .03 and v[1] > 0 for v in r.values()), str(r["all other tokens"]))
    r = a.analyse(fake(N, H + 7, N - 4, 5, pos=.05, seed=5), size, prompts, words, quiet)["name"]; check(f"{size} only the position counts: the comparison at the same position shows no difference", abs(r["same position in other prompts"][0]) < .03 and r["tokens before the name"][1] > 0, str((r["same position in other prompts"], r["tokens before the name"])))
w = [a.width(fake(40, 24, 36, s, noise=0.)["K"].mean(1) - .2) for s in (3, 6, 9)]; check("border: 3, 6 and 9 layers are measured", all(abs(x - y) < .8 for x, y in zip(w, (3, 6, 9))), str(np.round(w, 2))); print("\nALL RIGHT" if all(res) else f"\n{res.count(False)} WRONG", len(res))

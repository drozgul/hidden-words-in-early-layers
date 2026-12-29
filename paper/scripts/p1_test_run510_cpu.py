"""
Paper 1: tests a notebook of run 5.10 on the Mac's CPU, with a TINY random OLMo-2 model (float32). Runs every code cell; then calculates again by hand, one sentence at a time, without the notebook's batches and hooks:
  1. the place of the hidden word at every word and layer   2. the blocked cue and the control   3. the lens, from the definition (13B: J-lens; 7B: R-lens, with its own version of the backward rules)   4. the nearest words   5. the analysis runs on the file
Run it with:  <python> -I scripts/p1_test_run510_cpu.py 7B|13B "<scratch folder>" [facts]
"""
import json, math, os, subprocess, sys
import numpy as np, torch

SIZE, OUT, LIM = sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "8"; P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); STUD = os.path.dirname(P1); os.makedirs(OUT, exist_ok=True)
os.environ.update(P1_BASE=OUT, P1_LIMIT=LIM, P1_TEXTS="2", P1_LENS=os.path.join(OUT, "tiny-lens.npy"), HF_HUB_OFFLINE="1"); torch.manual_seed(5); torch.set_num_threads(3)
from transformers import AutoModelForCausalLM, AutoTokenizer, Olmo2Config, Olmo2ForCausalLM
W, NL = 32, {"7B": 32, "13B": 40}[SIZE]
cfg = Olmo2Config(vocab_size=100352, hidden_size=W, intermediate_size=64, num_hidden_layers=NL, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256, pad_token_id=100277, eos_token_id=100265, tie_word_embeddings=False); cfg._attn_implementation = "eager"
tiny = Olmo2ForCausalLM(cfg).float()
with torch.no_grad():
    for p in tiny.parameters():
        if p.dim() == 2: p.normal_(0, .25)
real_tok = AutoTokenizer.from_pretrained(os.path.join(STUD, "OLMo-2-7B tokenizer"))
real_tok.bos_token = real_tok.eos_token = "<|endoftext|>"; real_tok.pad_token = "<|pad|>"                                        # the copy on the Mac has no start, end and filler marks; the model's own tokenizer on Colab has it
AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, *a, **k: tiny); AutoTokenizer.from_pretrained = classmethod(lambda cls, *a, **k: real_tok)
np.save(os.environ["P1_LENS"], (np.random.default_rng(0).normal(size=(31, W, W)) + 1.5 * np.eye(W)).astype(np.float16))
cells = ["".join(c["source"]) for c in json.load(open(os.path.join(P1, f"p1_run510_{SIZE}_colab.ipynb")))["cells"] if c["cell_type"] == "code"]
g = {"__name__": "__main__"}
exec('import torch, importlib.metadata as md\nfrom packaging.version import Version\nDEVICE = "cpu"; gpu = "cpu-test"; tv = Version(md.version("transformers"))\ntorch.cuda.max_memory_allocated = lambda *a, **k: 0', g)
for i, c in enumerate(cells[1:], 2): print(f"--- cell {i}"); exec(compile(c, f"cell{i}", "exec"), g)
IT, OFF, HP, V, NM = g["ITEMS"], g["OFF"], g["HPLACE"], g["V"], g["N_MAIN"]; MU = g["MU"].double().numpy(); LENS = {"J": (MU, HP)}
if SIZE == "7B": LENS["R"] = (g["MU_R"].double().numpy(), g["PLACE_R"])
WU_ = None; WU, GF = tiny.lm_head.weight[:V].double().numpy(), tiny.model.norm.weight.double().numpy(); eps = tiny.model.norm.variance_epsilon


def by_hand(ids, hidden=(), readers=(), layers=(0, -1)):
    """the model without the notebook's code: one sentence, no filler, every block with its own mask; gives the states h_0 ... h_NL at every word"""
    n = len(ids); base = torch.triu(torch.full((n, n), float("-inf")), 1); x = tiny.model.embed_tokens(torch.tensor([ids])); pos = torch.arange(n)[None]; rope = tiny.model.rotary_emb(x, pos); st = [x]
    with torch.no_grad():
        for i, b in enumerate(tiny.model.layers):
            m = base.clone()
            if layers[0] <= i <= layers[1]:
                for r in readers:
                    for k in hidden: m[r, k] = float("-inf")
            o = b(x, attention_mask=m[None, None], position_ids=pos, position_embeddings=rope); x = o[0] if isinstance(o, tuple) else o; st.append(x)
    return [s[0].double().numpy() for s in st]


def place(h, l, toks, M=None):
    y = (MU if M is None else M)[l] @ h; z = WU @ (y / math.sqrt((y ** 2).mean() + eps) * GF); return int((z > max(z[t] for t in toks)).sum()) + 1


rng = np.random.default_rng(1); bad = tot = 0; pick = rng.choice(NM, min(8, NM), replace=False)
for n in pick:
    st = by_hand(IT[n]["ids"]); toks = g["TOKENS"][IT[n]["h"]]
    for w in rng.choice(len(IT[n]["ids"]) - 1, 4, replace=False):
        for l in rng.choice(NL - 1, 6, replace=False): 
            for M_, P_ in LENS.values(): tot += 1; bad += abs(place(st[l][w + 1], l, toks, M_) - P_[OFF[n] + w, l]) > 3
print(f"\n1. places by hand: {tot - bad} of {tot} equal (up to 3 places of {V}: rounding)"); res = [bad == 0]
if SIZE == "13B":
    BL, bad, tot = g["BL"], 0, 0
    for j in rng.choice(len(BL["block_name"]), 5, replace=False):
        n = next(k for k in range(NM) if IT[k]["name"] == BL["block_name"][j] and IT[k]["cond"] == 0); ids, cue = IT[n]["ids"], IT[n]["cue"]; rd = range(cue[-1] + 1, len(ids))
        for c, hid in ((0, ()), (1, cue), (2, [k + 1 for k in (g["CTRL"][n] or [])])):
            st = by_hand(ids, hid, rd, (18, 39))
            for l in (5, 18, 25, 38): tot += 1; bad += abs(place(st[l][-1], l, g["TOKENS"][IT[n]["h"]]) - BL["block"][j, c, l]) > 3
    print(f"2. blocks by hand: {tot - bad} of {tot} equal"); res.append(bad == 0)
    J = torch.zeros(3, W, W)                                                 # 3. the definition, with torch's own jacobian function: z at the targets as a function of one state at one source word
    for t in range(2):
        ids = torch.tensor(g["CORPUS"][t:t + 1], dtype=torch.long); T = ids.shape[1]; S = list(range(16, T - 1))
        for q, l in enumerate((3, 20, 37)):
            with torch.no_grad(): keep = {}; h_ = (tiny.model.layers[l - 1]).register_forward_hook(lambda m, a, o: keep.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach().clone())); tiny.model(input_ids=ids, use_cache=False); h_.remove()
            base = torch.triu(torch.full((T, T), float("-inf")), 1)[None, None]; pos = torch.arange(T)[None]; rope = tiny.model.rotary_emb(keep["h"], pos)
            def tail(h):
                x = h[None]
                for b in tiny.model.layers[l:NL - 1]: o = b(x, attention_mask=base, position_ids=pos, position_embeddings=rope); x = o[0] if isinstance(o, tuple) else o
                return x[0, S].sum(0)
            J[q] += torch.autograd.functional.jacobian(tail, keep["h"][0])[:, S].mean(1) / 2
    d = max(float((J[q] / J[q].abs().max() - g["MU"][l]).abs().max()) for q, l in enumerate((3, 20, 37))); w_ = max(float((J[q] / J[q].abs().max() - g["MU"][l + 1]).abs().max()) for q, l in enumerate((3, 20, 37))); print(f"3. the lens from its definition: largest difference {d:.1e} (numbers up to 1; largest entry of J {float(J.abs().max()):.2f}, middle size {float((J[1] / J[1].abs().max()).abs().median()):.3f}); against the WRONG layer: {w_:.1e}"); res.append(d < 1e-3 < w_)
    res.append(.97 < g["CHECKS"]["lens_numeric_median"] < 1.03)
if SIZE == "7B":                                                               # 3. the R-lens again: every block written new; the "constants" of the rules are numbers from a normal pass, nothing is detached
    J = torch.zeros(3, W, W); act = torch.nn.functional.silu
    for t in range(2):
        ids = torch.tensor(g["CORPUS"][t:t + 1], dtype=torch.long); T = ids.shape[1]; S = list(range(16, T - 1)); base = torch.triu(torch.full((T, T), float("-inf")), 1)[None, None]; pos = torch.arange(T)[None]
        with torch.no_grad():
            x = tiny.model.embed_tokens(ids); rope = tiny.model.rotary_emb(x, pos); st, K = [x], []
            for b in tiny.model.layers:
                r = b.self_attn(hidden_states=x, attention_mask=base, position_ids=pos, position_embeddings=rope)[0]; f1 = 1 / torch.sqrt((r ** 2).mean(-1, keepdim=True) + b.post_attention_layernorm.variance_epsilon); y = x + b.post_attention_layernorm.weight * r * f1
                z, u = b.mlp.gate_proj(y), b.mlp.up_proj(y); r = b.mlp.down_proj(act(z) * u); f2 = 1 / torch.sqrt((r ** 2).mean(-1, keepdim=True) + b.post_feedforward_layernorm.variance_epsilon); x = y + b.post_feedforward_layernorm.weight * r * f2; st.append(x); K.append((f1, torch.sigmoid(z), act(z), u, f2))
        for q, l in enumerate((3, 16, 29)):
            def tail(h):
                x = h[None]
                for b, (f1, sg, a0, u0, f2) in list(zip(tiny.model.layers, K))[l:NL - 1]:
                    r = b.self_attn(hidden_states=x, attention_mask=base, position_ids=pos, position_embeddings=rope)[0]; y = x + b.post_attention_layernorm.weight * r * f1; z, u = b.mlp.gate_proj(y), b.mlp.up_proj(y); x = y + b.post_feedforward_layernorm.weight * b.mlp.down_proj(.5 * z * sg * u0 + .5 * a0 * u) * f2
                return x[0, S].sum(0)
            J[q] += torch.autograd.functional.jacobian(tail, st[l][0])[:, S].mean(1) / 2
    d, w_ = (max(float((J[q] / J[q].abs().max() - M).abs().max()) for q, M in enumerate(Ms)) for Ms in ([g["MU_R"][l] for l in (3, 16, 29)], [g["MU_R"][l + 1] for l in (3, 16, 29)])); print(f"3. the R-lens written again: largest difference {d:.1e}; against the wrong layer {w_:.2f} | R and J rules differ: cosine {g['CHECKS']['cosine_R_and_J_lens'][3]} (tiny J-lens is random)"); res.append(d < 2e-3 and w_ > .05); res.append(g["CHECKS"]["R_rules_change_the_model"] < 1e-5 and .97 < g["CHECKS"]["lens_numeric_median"] < 1.03)
lut = g["LUT"]; real = np.flatnonzero(lut >= 0); vec = WU * GF; mid = vec[real].mean(0); un = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True); bad = 0
sps = [t for t in real if real_tok.decode([int(t)])[:1] == " "]; M = {}
for t, u in zip(sps, un(vec[sps] - mid)): M[int(lut[t])] = M.get(int(lut[t]), 0) + u
ks = np.array(sorted(M)); U = un(np.stack([M[k] for k in ks]))
for j in rng.choice(len(ks), 12, replace=False): s = U @ U[j]; s[j] = -9; bad += len(set(ks[np.argsort(-s, kind="stable")[:20]]) & set(g["NEAR20"][ks[j]].tolist())) < 19
print("4. nearest words by hand: equal" if not bad else f"4. nearest words: {bad} DIFFERENT"); res.append(bad == 0)
q_ = os.path.join(OUT, f"run5.10-{SIZE}", f"p1-run510-{SIZE}.npz"); zz = dict(np.load(q_)); zz["ok"] = np.ones_like(zz["ok"]); zz.update({k: v for k, v in np.load(q_.replace('.npz', '-Rlens.npz')).items()} if SIZE == '7B' else {}); np.savez(q_, **zz)      # the tiny model never answers right: count every answer as right, so that the whole analysis runs
r = subprocess.run([sys.executable, "-I", os.path.join(P1, "scripts", "p1_run510_analyze.py"), SIZE, os.path.join(OUT, f"run5.10-{SIZE}")], capture_output=True, text=True); print("5. the analysis runs:", r.returncode == 0, "|", (r.stdout.strip().split("\n") or [""])[1][:150] + " | last line: " + r.stdout.strip().split("\n")[-1][:170] if r.returncode == 0 else r.stderr[-900:]); res.append(r.returncode == 0)
if SIZE == "7B": r = subprocess.run([sys.executable, "-I", os.path.join(P1, "scripts", "p1_run510_analyze.py"), SIZE, os.path.join(OUT, f"run5.10-{SIZE}"), "R"], capture_output=True, text=True); print("   the analysis with the R-lens runs:", r.returncode == 0, r.stderr[-300:]); res.append(r.returncode == 0)
print("   files:", sorted(os.listdir(os.path.join(OUT, f"run5.10-{SIZE}"))), "| arrays:", {k: v.shape for k, v in zz.items() if k in ("top", "top_R", "near20", "place")})
print(f"\n{SIZE}: {'ALL TESTS PASSED' if all(res) else 'SOMETHING IS WRONG'}", res)

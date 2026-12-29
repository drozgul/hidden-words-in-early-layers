"""
Paper 1: tests the notebook of run 5.12 (p1_run512_colab.ipynb) on the Mac's CPU, with a TINY random OLMo-2 model (float32) for each size. Runs the cells of the notebook; then calculates again by hand, in double precision and without the notebook's hooks and batches:
  1. sharpness, first word, first ten, logit lens, model's own next word of single texts and layers   2. persistence, with log probabilities   3. prompts: sharpness and first word of single tokens   4. CKA and dimensions
Run it with:  <python> -I scripts/p1_test_run512_cpu.py 7B|13B "<scratch folder>"
"""
import json, math, os, sys
import numpy as np, torch
SIZE, OUT = sys.argv[1], os.path.join(sys.argv[2], sys.argv[1]); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); STUD = os.path.dirname(P1); os.makedirs(OUT, exist_ok=True); W, NL = 32, {"7B": 32, "13B": 40}[SIZE]; os.environ.update(P1_BASE=OUT, P1_LIMIT="6", HF_HUB_OFFLINE="1", **{"P1_LENS_" + SIZE: os.path.join(OUT, "tiny-lens.npy")}); torch.manual_seed(5); torch.set_num_threads(3)
from transformers import AutoModelForCausalLM, AutoTokenizer, Olmo2Config, Olmo2ForCausalLM
cfg = Olmo2Config(vocab_size=100352, hidden_size=W, intermediate_size=64, num_hidden_layers=NL, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256, pad_token_id=100277, eos_token_id=100265, tie_word_embeddings=False); cfg._attn_implementation = "eager"; tiny = Olmo2ForCausalLM(cfg).float()
with torch.no_grad(): [p.normal_(0, .25) for p in tiny.parameters() if p.dim() == 2]
tok = AutoTokenizer.from_pretrained(os.path.join(STUD, "OLMo-2-7B tokenizer")); AutoModelForCausalLM.from_pretrained = classmethod(lambda c, *a, **k: tiny); AutoTokenizer.from_pretrained = classmethod(lambda c, *a, **k: tok); np.save(os.path.join(OUT, "tiny-lens.npy"), (np.random.default_rng(0).normal(size=(NL - 1, W, W)) * .3 + np.eye(W)).astype(np.float16))
cells = ["".join(c["source"]) for c in json.load(open(os.path.join(P1, "p1_run512_colab.ipynb")))["cells"] if c["cell_type"] == "code"]; g = {"__name__": "__main__"}; exec('import torch, importlib.metadata as md\nfrom packaging.version import Version\nDEVICE = "cpu"; gpu = "cpu-test"; tv = Version(md.version("transformers"))', g)
for i in (1, 2): exec(compile(cells[i], f"cell{i + 1}", "exec"), g)
exec(f'measure("{SIZE}")', g); exec(compile(cells[5], "cell6", "exec"), g)
z = np.load(os.path.join(OUT, "run5.12", f"p1-run512-{SIZE}.npz")); V = len(tok); WU, GF, eps = tiny.lm_head.weight[:V].detach().double().numpy(), tiny.model.norm.weight.detach().double().numpy(), tiny.model.norm.variance_epsilon; J = np.load(os.path.join(OUT, "tiny-lens.npy")).astype(np.float64); pos = z["positions"]
def by_hand(ids):
    n = len(ids); m = torch.triu(torch.full((n, n), float("-inf")), 1)[None, None]; x = tiny.model.embed_tokens(torch.tensor([ids])); p = torch.arange(n)[None]; rope = tiny.model.rotary_emb(x, p); st = [x]
    with torch.no_grad():
        for b in tiny.model.layers: o = b(x, attention_mask=m, position_ids=p, position_embeddings=rope); x = o[0] if isinstance(o, tuple) else o; st.append(x)
        last = tiny.lm_head(tiny.model.norm(x))[0, :, :V].double().numpy()
    return [s[0].double().numpy() for s in st], last
nrm = lambda y: y / np.sqrt((y ** 2).mean(-1, keepdims=True) + eps) * GF; read = lambda h, l: nrm(h @ J[l].T if l < NL - 1 else h) @ WU.T; kur = lambda a: ((a - a.mean(-1, keepdims=True)) ** 4).mean(-1) / ((a - a.mean(-1, keepdims=True)) ** 2).mean(-1) ** 2 - 3; T = g["T_IDS"]; rng = np.random.default_rng(2); res = []
def ok(name, a, b, tol): d = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)))); res.append(d <= tol); print(f"{'ok   ' if d <= tol else 'WRONG'} {name}: largest difference {d:.2g}")
for s in (0, 3):
    st, last = by_hand(T[s].tolist()); ok(f"text {s}: the model's own next words", last[pos].argmax(-1), z["pred"][s], 0)
    for l in (0, 5, NL // 2, NL - 2, NL - 1):
        a = read(st[l][pos], l); t1 = a.argmax(-1); lp = a - np.log(np.exp(a - a.max(-1, keepdims=True)).sum(-1, keepdims=True)) - a.max(-1, keepdims=True); t10 = np.argsort(-a, -1)[:, :10]; pr = z["pred"][s]; sh = z["shuffle"][s]; inv = np.argsort(sh); k = np.arange(len(pos))
        ok(f"text {s} layer {l}: sharpness", kur(a).mean(), z["K"][l, s], 2e-3 * max(1, abs(kur(a).mean()))); ok(f"text {s} layer {l}: first words", t1, z["top1"][l, s], 0); ok(f"text {s} layer {l}: next word 1 and 10, logit lens", [(t1 == pr).mean(), (t10 == pr[:, None]).any(-1).mean(), ((nrm(st[l][pos]) @ WU.T).argmax(-1) == pr).mean()], [z["N1"][l, s], z["N10"][l, s], z["N1_logit"][l, s]], 1e-6)
        ok(f"text {s} layer {l}: persistence", [(t1[1:] == t1[:-1]).mean(), (t1 == t1[sh]).mean(), lp[k[1:], t1[:-1]].mean(), lp[k, t1[inv]].mean()], [z["A_adjacent"][l, s], z["A_shuffled"][l, s], z["logp_adjacent"][l, s], z["logp_shuffled"][l, s]], 2e-3)
off = z["prompt_offsets"]; P = g["P_USE"]
for k in (0, 4):
    st, _ = by_hand(P[k]["ids"])
    for l in (0, 7, NL - 1): a = read(st[l], l); ok(f"prompt {k} layer {l}: sharpness and first word", np.concatenate([kur(a), a.argmax(-1)]), np.concatenate([z["prompt_K"][off[k]:off[k + 1], l], z["prompt_top1"][off[k]:off[k + 1], l]]), 5e-3 * max(1, np.abs(kur(a)).max()))
perm = torch.randperm(V, generator=torch.Generator().manual_seed(20261227 + 5)).numpy(); vec = lambda i, l: (WU[i] * GF) @ J[l] if l < NL - 1 else WU[i] * GF; c = lambda X: X - X.mean(0); gram = lambda X: (X @ X.T) / np.linalg.norm(X @ X.T); A, B = gram(c(vec(perm[:2000], 3))), gram(c(vec(perm[:2000], 20))); ok("CKA of layers 3 and 20", (A * B).sum(), z["cka"][3, 20], 1e-4)
X = c(vec(perm[:10000], 6)); ev = np.sort(np.linalg.eigvalsh(X.T @ X))[::-1]; ok("dimensions for 90%, layer 6", ((np.cumsum(ev) / ev.sum() < .9).sum() + 1) / W, z["dim90"][6], 1e-9); print("random baseline per layer:", np.round(z["K_random"][[0, 10, NL - 1]], 3)); print(f"\n{SIZE}:", "ALL TESTS PASSED" if all(res) else f"{res.count(False)} TESTS FAILED", f"({len(res)} comparisons)")

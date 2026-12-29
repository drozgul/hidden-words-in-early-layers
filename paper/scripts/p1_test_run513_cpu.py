"""
Paper 1: tests the notebook of run 5.13 on the Mac's CPU with a TINY random OLMo-2 model (float32). Runs the cells of the notebook, then calculates places, values and first words again by hand, in double precision and without the hooks and batches of the notebook.
Run it with:  <python> -I scripts/p1_test_run513_cpu.py 7B|13B "<scratch folder>"
"""
import json, os, sys
import numpy as np, torch
SIZE, OUT = sys.argv[1], os.path.join(sys.argv[2], sys.argv[1]); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.makedirs(OUT, exist_ok=True); W, NL = 32, {"7B": 32, "13B": 40}[SIZE]; os.environ.update(P1_BASE=OUT, P1_LIMIT="16", HF_HUB_OFFLINE="1", **{"P1_LENS_" + SIZE: os.path.join(OUT, "tiny-lens.npy")}); torch.manual_seed(7); torch.set_num_threads(3)
from transformers import AutoModelForCausalLM, AutoTokenizer, Olmo2Config, Olmo2ForCausalLM
cfg = Olmo2Config(vocab_size=100352, hidden_size=W, intermediate_size=64, num_hidden_layers=NL, num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256, pad_token_id=100277, eos_token_id=100265, tie_word_embeddings=False); cfg._attn_implementation = "eager"; tiny = Olmo2ForCausalLM(cfg).float()
with torch.no_grad(): [p.normal_(0, .25) for p in tiny.parameters() if p.dim() == 2]
tok = AutoTokenizer.from_pretrained(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer")); AutoModelForCausalLM.from_pretrained = classmethod(lambda c, *a, **k: tiny); AutoTokenizer.from_pretrained = classmethod(lambda c, *a, **k: tok); np.save(os.path.join(OUT, "tiny-lens.npy"), (np.random.default_rng(1).normal(size=(NL - 1, W, W)) * .3 + np.eye(W)).astype(np.float16))
cells = ["".join(c["source"]) for c in json.load(open(os.path.join(P1, "p1_run513_colab.ipynb")))["cells"] if c["cell_type"] == "code"]; g = {"__name__": "__main__"}; exec('import torch, importlib.metadata as md\nfrom packaging.version import Version\nDEVICE = "cpu"; gpu = "cpu-test"; tv = Version(md.version("transformers"))', g)
for i in (1, 2): exec(compile(cells[i], f"cell{i + 1}", "exec"), g)
exec(f'measure("{SIZE}")', g); exec(compile(cells[6], "cell7", "exec"), g)
z = np.load(os.path.join(OUT, "run5.13", f"p1-run513-{SIZE}.npz")); V = len(tok); WU, GF, eps = tiny.lm_head.weight[:V].detach().double().numpy(), tiny.model.norm.weight.detach().double().numpy(), tiny.model.norm.variance_epsilon; J = np.load(os.path.join(OUT, "tiny-lens.npy")).astype(np.float64); P = g["P_USE"]; TK = g["WTOK"]; off = z["offsets"]; assert z["place"].shape[0] == NL - 1 and len(z["pair_token"]) == sum(len(p["ids"]) * len(p["w"]) for p in P)
def by_hand(ids):
    n = len(ids); m = torch.triu(torch.full((n, n), float("-inf")), 1)[None, None]; x = tiny.model.embed_tokens(torch.tensor([ids])); p = torch.arange(n)[None]; rope = tiny.model.rotary_emb(x, p); st = [x]
    with torch.no_grad():
        for b in tiny.model.layers: o = b(x, attention_mask=m, position_ids=p, position_embeddings=rope); x = o[0] if isinstance(o, tuple) else o; st.append(x)
    return [s[0].double().numpy() for s in st]
nrm = lambda y: y / np.sqrt((y ** 2).mean(-1, keepdims=True) + eps) * GF; bad = n = 0; far = 0
for i in (0, 1, 7, 13):
    st = by_hand([100257] + P[i]["ids"])
    for l in (0, 6, NL - 2):
        S = nrm(st[l][1:] @ J[l].T) @ WU.T
        for t in (3, P[i]["cue"][-1], len(P[i]["ids"]) - 1):
            k = np.flatnonzero(z["pair_token"] == off[i] + t); a = np.array([1 + int((S[t] > S[t, TK[w]].max()).sum()) for w in z["pair_word"][k]]); d = np.abs(a - z["place"][l, k].astype(int)); assert z["pair_word"][k].tolist() == P[i]["w"]; n += len(k); bad += int((d > np.maximum(1, a * 2e-3)).sum()); far = max(far, int(d.max()))
            assert abs(S[t, TK[P[i]["h"]]].max() - z["own_value"][l, off[i] + t, 0]) < 2e-2 * max(1, abs(S[t]).max()) and abs(S[t].mean() - z["stats"][l, off[i] + t, 0]) < 2e-2 * max(1, abs(S[t]).max()) and abs(np.sort(S[t])[-40] - z["stats"][l, off[i] + t, 4]) < 2e-2 * max(1, abs(S[t]).max())
            r = np.flatnonzero(z["first_rows"] == off[i] + t)
            if len(r): assert np.mean(np.argsort(-S[t])[:100] == z["first_tokens"][l, r[0]]) > .97
print(f"\n{SIZE}: {n} places calculated by hand, {bad} different (largest difference {far} of {V} places):", "ALL TESTS PASSED" if not bad else "FAILED")

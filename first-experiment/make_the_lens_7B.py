"""
Calculates the J-lens (average Jacobian) of OLMo-2-1124-7B-Instruct that was used in all experiments of the paper. Needs a GPU with about 24 GB of memory; about 75 minutes on an A100.

The lens was calculated in an earlier run of the author, together with other measurements that belong to other studies. The two functions lens_graph and jacobian_text are copied from the notebook of this run; only the parts for the other measurements are left out. The notebook of the 13B model (paper/p1_run510_13B_colab.ipynb) uses the same recipe.

  J_l = mean over 64 texts and over the source tokens s of the sum over the target tokens t >= s of dz_t / dh_l,s
  z     state before the last block (layer 31); Gurnee et al. (2026) used this target in their standard lens
  h_l   state of layer l (0 = token embedding, l = after l blocks)
  s, t  tokens 16 to 126 of a text with 128 tokens (the first 16 tokens and the last token are left out)
  texts first-experiment/data/exp5-lens-corpus.npz: token numbers of 64 texts of C4 (Raffel et al., 2020)

Run it with:  python make_the_lens_7B.py <output file .npy>
              python make_the_lens_7B.py test       checks the calculation with a very small random model on the CPU (a few seconds)
"""
import os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

MODEL_ID = "allenai/OLMo-2-1124-7B-Instruct"; REVISION = "470b1fba1ae01581f270116362ee4aa1b97f4c84"
SKIP_FIRST, DIM_BATCH, TEST = 16, 8, sys.argv[1:] == ["test"]
if TEST:
    from transformers import Olmo2Config, Olmo2ForCausalLM
    torch.manual_seed(1); DEVICE = "cpu"; model = Olmo2ForCausalLM(Olmo2Config(vocab_size=60, hidden_size=24, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4, max_position_embeddings=64, pad_token_id=0)).double().eval()
    TEXTS = np.random.default_rng(1).integers(1, 60, (2, 40))
else:
    DEVICE = "cuda"; model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, device_map=DEVICE, dtype=torch.bfloat16).eval()
    TEXTS = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "exp5-lens-corpus.npz"))["ids"]
model.requires_grad_(False)
N_LAYERS, WIDTH = model.config.num_hidden_layers, model.config.hidden_size
N_SRC, T_SEQ = N_LAYERS - 1, TEXTS.shape[1]
VIDX = torch.arange(SKIP_FIRST, T_SEQ - 1, device=DEVICE)


def lens_graph(ids_row, B):
    cap = {}
    def emb_hook(module, args, output):
        out = output.detach().requires_grad_(True)
        cap[0] = out
        return out
    def blk_hook(i):
        def hook(module, args, output):
            cap[i] = output[0] if isinstance(output, tuple) else output
        return hook
    hs = [model.model.embed_tokens.register_forward_hook(emb_hook)]
    hs += [model.model.layers[i - 1].register_forward_hook(blk_hook(i)) for i in range(1, N_LAYERS)]
    try:
        with torch.enable_grad():
            model.model(input_ids=ids_row.expand(B, -1).contiguous(), use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return cap[N_LAYERS - 1], [cap[i] for i in range(N_SRC)]


def jacobian_text(ids_row, B):
    z, srcs = lens_graph(ids_row, B)
    jp = torch.zeros(N_SRC, WIDTH, WIDTH)                    # this text's J (CPU, float32)
    bidx = torch.arange(B, device=DEVICE)
    for d0 in range(0, WIDTH, B):
        nb = min(B, WIDTH - d0)
        cot = torch.zeros_like(z)
        cot[bidx[:nb, None], VIDX[None, :], (d0 + bidx[:nb])[:, None]] = 1
        grads = torch.autograd.grad(z, srcs, grad_outputs=cot, retain_graph=True)
        rows = torch.stack([g[:nb][:, VIDX, :].float().mean(1) for g in grads])   # (sources, nb, width)
        jp[:, d0:d0 + nb, :] = rows.cpu()
        del grads, rows, cot
    del z, srcs
    return jp


def average(texts):
    mean = torch.zeros(N_SRC, WIDTH, WIDTH)
    for n, row in enumerate(texts, 1):
        t = time.time(); mean += (jacobian_text(torch.tensor(row[None], device=DEVICE, dtype=torch.long), DIM_BATCH) - mean) / n
        if not TEST: print(f"text {n} of {len(texts)}, {time.time() - t:.0f} s", flush=True)
    return mean


def pushed(row, l, d):
    """the sum of z over the target tokens if the same small vector d is added to the state of layer l at all source tokens"""
    out = {}
    def push(module, args, output):
        h = (output[0] if isinstance(output, tuple) else output).clone(); h[0, VIDX] += d; return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
    def grab(module, args, output): out["z"] = output[0] if isinstance(output, tuple) else output
    hs = [(model.model.layers[l - 1] if l else model.model.embed_tokens).register_forward_hook(push), model.model.layers[N_LAYERS - 2].register_forward_hook(grab)]
    try:
        with torch.no_grad(): model.model(input_ids=torch.tensor(row[None]), use_cache=False)
    finally:
        for h in hs: h.remove()
    return out["z"][0, VIDX].sum(0)


if TEST:
    J = average(TEXTS).double(); worst = 0.0; EPS = 3e-3          # the norms of the model calculate with 32-bit numbers, a smaller step would measure only their rounding
    for l in range(N_SRC):
        for k in range(5):
            u = torch.nn.functional.normalize(torch.randn(WIDTH, dtype=torch.float64), dim=0); measured = sum((pushed(r, l, EPS * u) - pushed(r, l, -EPS * u)) / (2 * EPS) for r in TEXTS) / len(TEXTS) / len(VIDX); worst = max(worst, float((measured - J[l] @ u).norm() / measured.norm()))
    print(f"largest relative difference between the measured change and the calculated change: {worst:.1e}"); assert worst < 1e-2
else:
    J = average(TEXTS); assert torch.isfinite(J).all(); np.save(sys.argv[1], J.half().numpy()); print("saved:", sys.argv[1], tuple(J.shape))

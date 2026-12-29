"""
Paper 1 (27 Dec 2026): amendment 2 of run 5.12. Adds ONE cell to the notebook "p1_run512_colab (Drive).ipynb", after both models and before the zip cell: for every token of the vocabulary its 20 nearest words on the word map of the model (same rule as the word map of run 5.10). All other cells stay exactly as they are (checked). Writes "p1_run512_colab (Drive, map).ipynb".
Run it with:  <python> -I scripts/p1_make_run512_token_map.py [test]       "test" runs the calculation on this Mac with small random vectors and compares it with a slow, separate calculation
"""
import base64, copy, gzip, hashlib, json, os, sys
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); W = np.load(os.path.join(os.path.dirname(P1), "Exp #5 - J-lens tool", "data", "exp5-run59-words.npz")); lut = W["lut"].astype(np.int32); raw = lut.tobytes(); B64 = base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode(); SHA = hashlib.sha256(raw).hexdigest()
CORE = '''def near_words(W_, G_, tok_, k_=20, only=None):
    """W_: output vectors of all tokens; G_: gain of the final norm. Same rule as the word map of run 5.10: gain x vector, mean of all tokens with a word form taken out, cosine similarity; a word = mean of its tokens that begin with a space."""
    vec = lambda t: W_[torch.as_tensor(np.asarray(t), device=W_.device)] * G_; real = np.flatnonzero(LUT_ >= 0); mid_ = sum(vec(real[a:a + 8192]).double().sum(0) for a in range(0, len(real), 8192)) / len(real)
    unit = lambda t: torch.nn.functional.normalize((vec(t).double() - mid_).float(), dim=1); sps = np.array([t for t in real if tok_.decode([int(t)])[:1] == " "]); wd = np.unique(LUT_[sps]); wi = {int(k): i for i, k in enumerate(wd)}; U = torch.zeros(len(wd), W_.shape[1], device=W_.device)
    for a in range(0, len(sps), 8192): U.index_add_(0, torch.tensor([wi[int(k)] for k in LUT_[sps[a:a + 8192]]], device=W_.device), unit(sps[a:a + 8192]))
    U = torch.nn.functional.normalize(U, dim=1); T = np.arange(len(LUT_)) if only is None else np.asarray(only); near, sim = np.full((len(T), k_), -1, np.int32), np.zeros((len(T), k_), np.float16)
    for a in range(0, len(T), 2048):
        t = T[a:a + 2048]; S = unit(t) @ U.T; own = [(i, wi[int(LUT_[q])]) for i, q in enumerate(t) if int(LUT_[q]) in wi]
        if own: S[[i for i, _ in own], [j for _, j in own]] = -9
        v = S.topk(k_, -1); near[a:a + 2048] = wd[v.indices.cpu().numpy()]; sim[a:a + 2048] = v.values.cpu().numpy()
    return near, sim, wd
'''
CELL = f'''# @title 5b · The nearest words of every token on the word map (amendment 2) {{ display-mode: "form" }}
from huggingface_hub import snapshot_download
from safetensors import safe_open
_l = gzip.decompress(base64.b64decode("{B64}")); assert hashlib.sha256(_l).hexdigest() == "{SHA}"; LUT_ = np.frombuffer(_l, np.int32)
{CORE}
for size in ("7B", "13B"):
    t0_ = time.time(); mid = f"allenai/OLMo-2-1124-{{size}}-Instruct"; d_ = snapshot_download(mid, allow_patterns=["*.safetensors", "*.json", "*.txt"]); ix_ = json.load(open(f"{{d_}}/model.safetensors.index.json"))["weight_map"]
    def w_(n):
        with safe_open(f"{{d_}}/{{ix_[n]}}", "pt", device="cpu") as f_: return f_.get_tensor(n)
    tok_ = AutoTokenizer.from_pretrained(mid); near, sim, wd = near_words(w_("lm_head.weight")[:len(LUT_)].float().to(DEVICE), w_("model.norm.weight").float().to(DEVICE), tok_); np.savez_compressed(f"{{RUN_DIR}}/p1-run512-tokenmap-{{size}}.npz", near=near, sim=sim, map_words=wd.astype(np.int32)); print(size, "token map ready:", near.shape, "words on the map:", len(wd), f"{{time.time() - t0_:.0f}} s", flush=True); torch.cuda.empty_cache()
'''
if __name__ == "__main__" and "test" in sys.argv:
    import torch, types
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); tok = types.SimpleNamespace(decode=lambda i: tk.decode(i, skip_special_tokens=False)); g = dict(np=np, torch=torch, LUT_=lut); exec(CORE, g); torch.manual_seed(1); d = 24; V = torch.randn(len(lut), d); G = torch.rand(d) + .5; only = np.array([0, 13, 1981, 50000, 77777, *np.flatnonzero(lut >= 0)[[5, 500, 20000]]]); near, sim, wd = g["near_words"](V, G, tok, only=only)
    X = (V * G).double().numpy(); real = np.flatnonzero(lut >= 0); X = X - X[real].mean(0); X /= np.linalg.norm(X, axis=1, keepdims=True); by = {}
    for t in real:
        if tk.decode([int(t)]).startswith(" "): by.setdefault(int(lut[t]), []).append(t)
    K = sorted(by); M = np.stack([X[by[k]].mean(0) for k in K]); M /= np.linalg.norm(M, axis=1, keepdims=True); bad = 0
    for i, t in enumerate(only):
        s = M @ X[t]; j = K.index(int(lut[t])) if int(lut[t]) in by else None
        if j is not None: s[j] = -9
        o = np.argsort(-s)[:20]; bad += not ([K[q] for q in o] == near[i].tolist() and np.allclose(s[o], sim[i], atol=2e-3))
    print("words on the map:", len(wd), "| tokens checked:", len(only), "| different from the slow calculation:", bad); raise SystemExit(bad)
if __name__ == "__main__":
    nb = json.load(open(os.path.join(P1, "p1_run512_colab (Drive).ipynb"), encoding="utf8")); old = copy.deepcopy(nb["cells"]); c = copy.deepcopy(nb["cells"][5]); c["source"] = CELL.splitlines(keepends=True); c["outputs"] = []; c["execution_count"] = None; c.get("metadata", {}).pop("id", None); c.pop("id", None); assert "".join(nb["cells"][7]["source"]).startswith("# 6 · One zip"); nb["cells"].insert(7, c); assert [q for i, q in enumerate(nb["cells"]) if i != 7] == old; out = os.path.join(P1, "p1_run512_colab (Drive, map).ipynb"); json.dump(nb, open(out, "x", encoding="utf8"), ensure_ascii=False, indent=1); print(os.path.basename(out), len(nb["cells"]), "cells,", f"{os.path.getsize(out) / 1e3:.0f} KB; the new cell stands before the zip cell")

"""
Paper 1: builds the Colab notebook of run 5.12, p1_run512_colab.ipynb ("Run 5.12 - test plan (layer groups)"): where are the sensory, workspace and motor layers in OLMo-2 7B-Instruct and 13B-Instruct? One A100, first the 7B, then the 13B. The two saved J-lens files are uploaded by hand; the notebook waits for them.
Per layer (states h_0 ... h_{N-1}; the last one, z, is read without a lens), on 200 new web texts, positions 16 to 126, separately for every text:
  K        excess kurtosis of the J-lens readout over the vocabulary; K_random = the same for random activations with this layer's mean and covariance (one number per layer)
  A        the first word at t is also the first word at t + 1; A_shuffled = the same with a shuffled partner in the same text; A_logp = the same with log probabilities
  N1, N10  the first word (one of the first ten) is the word that the model itself predicts next; N1_logit = the same for the logit lens
Per pair of layers: CKA of the lens vectors of 2,000 random tokens; per layer: share of the dimensions that hold 90% of the variance of the lens vectors of 10,000 random tokens.
On the 677 first prompts of our experiments: kurtosis and first word for every token and layer.
The definitions are those of run 5.1 (make_exp5_notebook.py, cell 7).      Run it with:  <python> -I scripts/p1_make_run512_notebook.py
"""
import base64, gzip, hashlib, json, os
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); STUD = os.path.dirname(P1); E = os.path.join(STUD, "Exp #5 - J-lens tool"); sha = lambda b: hashlib.sha256(b).hexdigest(); rb = lambda *p: open(os.path.join(*p), "rb").read()
LENS = {"7B": os.path.join(E, "results", "run 5.8", "lens", "exp5-lens-average-f16.npy"), "13B": os.path.join(P1, "results", "run 5.10", "13B", "lens", "p1-run510-13B-J-lens-average-f16.npy")}; plan = os.path.join(P1, "Run 5.12 - test plan (layer groups).md"); PLAN_SHA = sha(rb(plan)) if os.path.exists(plan) else "none"
FILES = {"TEXTS": rb(P1, "data", "p1-run512-texts.npz"), "PROMPTS": rb(P1, "data", "p1-run512-prompts.json")}; LS = {s: (os.path.basename(p), sha(rb(p)), os.path.getsize(p)) for s, p in LENS.items()}

C1 = '''# 1 · GPU, memory, libraries
import torch, importlib.metadata as md, psutil
from packaging.version import Version
assert torch.cuda.is_available(), "No GPU found: Runtime → Change runtime type → A100"
DEVICE = "cuda"; gpu = torch.cuda.get_device_name(0); mem = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f"GPU: {gpu}, {mem:.0f} GB | RAM: {psutil.virtual_memory().total / 1e9:.0f} GB")
assert mem >= 38, "The 13B needs an A100 (40 GB): Runtime → Change runtime type"
tv = Version(md.version("transformers")); print("transformers", tv, "| torch", torch.__version__)
if tv < Version("5.0"):
    !pip -q install -U "transformers>=5.20,<6" accelerate
    raise SystemExit("transformers was upgraded: Runtime → Restart session, then run the notebook from the top.")'''

C2 = ("# @title 2 · Embedded inputs (made on the Mac; do not edit) { display-mode: \"form\" }\nimport io, gzip, base64, hashlib, json, os, time, gc, zipfile\nimport numpy as np\nSHA = " + json.dumps({k: sha(v) for k, v in FILES.items()}) + "\nPLAN_SHA = \"" + PLAN_SHA + "\"\nLENS = " + json.dumps(LS) + "\n_raw = {\n"
      + "".join(f'    "{k}": gzip.decompress(base64.b64decode("{base64.b64encode(gzip.compress(v, 9, mtime=0)).decode()}")),\n' for k, v in FILES.items()) + '''}
for k_, v_ in _raw.items():
    assert hashlib.sha256(v_).hexdigest() == SHA[k_], f"the embedded file {k_} is damaged"
TEXTS = np.load(io.BytesIO(_raw["TEXTS"]))["ids"]; PROMPTS = json.loads(_raw["PROMPTS"].decode()); print(TEXTS.shape, "texts |", len(PROMPTS), "prompts")
print("Please drag these two files into the file panel on the left (folder /content):"); [print("  ", v_[0], f"{v_[2] / 1e9:.2f} GB") for v_ in LENS.values()]''')

C3 = '''# 3 · Settings and tools
from transformers import AutoTokenizer, AutoModelForCausalLM
BASE = os.environ.get("P1_BASE", "/content/P1"); RUN_DIR = f"{BASE}/run5.12"; TEST = "P1_BASE" in os.environ; LIMIT = int(os.environ.get("P1_LIMIT", "0")) or None
SKIP, SEED, RAND_K, N_CKA, N_DIM, CH = 16, 20261227, 512, 2000, 10000, 512
os.makedirs(RUN_DIR, exist_ok=True); VIDX = np.arange(SKIP, TEXTS.shape[1] - 1); T_IDS = TEXTS[:LIMIT]; P_USE = PROMPTS[:LIMIT]; INFO = {"run": "5.12", "inputs_sha256": SHA, "plan_sha256": PLAN_SHA, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "models": {}}

def wait_for(path, size, digest, minutes=60):
    """waits until the uploaded file is complete, then checks it"""
    t0 = time.time(); last = -1
    while not (os.path.exists(path) and os.path.getsize(path) >= size):
        now = os.path.getsize(path) if os.path.exists(path) else 0
        if now != last: print(f"  waiting for {os.path.basename(path)}: {now / 1e6:.0f} of {size / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True); last = now
        if time.time() - t0 > 60 * minutes: raise SystemExit("The lens file did not arrive. Upload it, then run this cell again.")
        time.sleep(5)
    if not TEST:
        time.sleep(3); h_ = hashlib.sha256()
        with open(path, "rb") as f_:
            while c_ := f_.read(1 << 24): h_.update(c_)
        if h_.hexdigest() != digest: raise SystemExit(f"{os.path.basename(path)} is damaged. Delete it in the file panel, upload it again, then run this cell again.")
    print("  lens file complete:", os.path.basename(path), flush=True)

def exkurt(lg):
    c = lg - lg.mean(-1, keepdim=True); s2 = c.pow(2).mean(-1); return c.pow(4).mean(-1) / s2.pow(2) - 3

def states(model, ids):
    """h_0 (after the embedding), h_1 ... h_{N-1} (after block 1 ... N-1) of one text, and the model's own next words"""
    store, L = {}, model.model.layers; first = lambda o: (o[0] if isinstance(o, tuple) else o)[0].detach()
    hs = [model.model.embed_tokens.register_forward_hook(lambda m, a, o: store.__setitem__(0, o[0].detach()))] + [L[i - 1].register_forward_hook(lambda m, a, o, i=i: store.__setitem__(i, first(o))) for i in range(1, len(L))]
    try:
        with torch.no_grad(): out = model(input_ids=ids, use_cache=False)
    finally: [h.remove() for h in hs]
    return store, out.logits[0]

def measure(size):
    name, digest, nbytes = LENS[size]; path = os.environ.get("P1_LENS_" + size, "/content/" + name); t0 = time.time(); mid = f"allenai/OLMo-2-1124-{size}-Instruct"; tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, device_map=DEVICE, dtype=torch.bfloat16); model.eval(); model.requires_grad_(False)
    N, d, V = model.config.num_hidden_layers, model.config.hidden_size, len(tok); assert N == {"7B": 32, "13B": 40}[size] and not model.config.tie_word_embeddings; GF = model.model.norm.weight.float(); W_U = model.lm_head.weight[:V].float(); eps = float(getattr(model.model.norm, "variance_epsilon", 1e-6))
    norm = lambda y: y / torch.sqrt(y.pow(2).mean(-1, keepdim=True) + eps) * GF; print(f"{size}: loaded in {time.time() - t0:.0f} s, {N} blocks x {d}, {V} tokens", flush=True); wait_for(path, nbytes if not TEST else 1, digest); J = np.load(path, mmap_mode="r"); assert J.shape == (N - 1, d, d), J.shape
    # --- the states of all texts
    nt, npos = len(T_IDS), len(VIDX); H = [torch.empty(nt, npos, d, dtype=torch.bfloat16 if not TEST else torch.float32) for _ in range(N)]; PRED = torch.empty(nt, npos, dtype=torch.long); vi = torch.tensor(VIDX, device=DEVICE); t1_ = time.time()
    for s in range(nt):
        st, lg = states(model, torch.tensor(T_IDS[s:s + 1], device=DEVICE, dtype=torch.long)); PRED[s] = lg[vi, :V].float().argmax(-1).cpu()
        for l in range(N): H[l][s] = st[l][vi].cpu()
    # --- the states of our prompts
    off = np.concatenate([[0], np.cumsum([len(x["ids"]) for x in P_USE])]); HP = [torch.empty(int(off[-1]), d, dtype=H[0].dtype) for _ in range(N)]
    for k, x in enumerate(P_USE):
        st, _ = states(model, torch.tensor([x["ids"]], device=DEVICE))
        for l in range(N): HP[l][off[k]:off[k + 1]] = st[l].cpu()
    print(f"{size}: states of {nt} texts and {len(P_USE)} prompts in {time.time() - t1_:.0f} s", flush=True)
    g_ = torch.Generator().manual_seed(SEED); SH = []
    for s in range(nt):                                                   # a shuffled partner in the same text, never the position itself
        while True:
            p_ = torch.randperm(npos, generator=g_)
            if not (p_ == torch.arange(npos)).any(): break
        SH.append(p_)
    SH = torch.stack(SH); INV = SH.argsort(1); gk = torch.Generator().manual_seed(SEED + 3); gc_ = torch.Generator().manual_seed(SEED + 5); perm = torch.randperm(V, generator=gc_); cka_ids, dim_ids = perm[:N_CKA].to(DEVICE), perm[:N_DIM].to(DEVICE)
    keys = ("K", "A_adjacent", "A_shuffled", "logp_adjacent", "logp_shuffled", "N1", "N10", "N1_logit"); R = {k: np.zeros((N, nt), np.float32) for k in keys}; KR = np.zeros(N); DIM = np.zeros(N); TOP1 = np.zeros((N, nt, npos), np.int32); PK = np.zeros((int(off[-1]), N), np.float32); PT = np.zeros((int(off[-1]), N), np.int32); grams = []; pr = PRED.reshape(-1).to(DEVICE); t2 = time.time()
    for l in range(N):
        M = torch.from_numpy(np.array(J[l])).to(DEVICE).float() if l < N - 1 else None; read = lambda h: norm(h @ M.T if M is not None else h) @ W_U.T; h = H[l].reshape(-1, d).to(DEVICE).float(); n = len(h); mu = h.mean(0)
        KR[l] = float(exkurt(read(mu + torch.randn(RAND_K, n, generator=gk).to(DEVICE) @ (h - mu) / (n - 1) ** 0.5)).mean()); kur, t1, hit, tl = [], [], [], []
        for a in range(0, n, CH):
            lg = read(h[a:a + CH]); kur.append(exkurt(lg)); t10 = lg.topk(10, -1).indices; t1.append(t10[:, 0]); hit.append((t10 == pr[a:a + CH, None]).any(-1)); tl.append((norm(h[a:a + CH]) @ W_U.T).argmax(-1)); del lg
        t1 = torch.cat(t1).reshape(nt, npos); left = torch.full_like(t1, -1); left[:, 1:] = t1[:, :-1]; part = t1.gather(1, INV.to(DEVICE)); la, ls = [], []; L_, P_ = left.reshape(-1), part.reshape(-1)
        for a in range(0, n, CH): lp = torch.log_softmax(read(h[a:a + CH]), -1); r_ = torch.arange(len(lp), device=DEVICE); la.append(lp[r_, L_[a:a + CH].clamp(min=0)]); ls.append(lp[r_, P_[a:a + CH]]); del lp
        per = lambda v: v.reshape(nt, npos).float().mean(1).cpu().numpy(); R["K"][l] = per(torch.cat(kur)); R["A_adjacent"][l] = (t1[:, 1:] == t1[:, :-1]).float().mean(1).cpu().numpy(); R["A_shuffled"][l] = (t1 == t1.gather(1, SH.to(DEVICE))).float().mean(1).cpu().numpy(); R["logp_adjacent"][l] = torch.cat(la).reshape(nt, npos)[:, 1:].float().mean(1).cpu().numpy(); R["logp_shuffled"][l] = per(torch.cat(ls)); R["N1"][l] = per((t1.reshape(-1) == pr)); R["N10"][l] = per(torch.cat(hit)); R["N1_logit"][l] = per(torch.cat(tl) == pr); TOP1[l] = t1.cpu().numpy()
        for a in range(0, len(HP[l]), CH): lg = read(HP[l][a:a + CH].to(DEVICE).float()); PK[a:a + CH, l] = exkurt(lg).cpu().numpy(); PT[a:a + CH, l] = lg.argmax(-1).cpu().numpy(); del lg
        vec = lambda i: (W_U[i] * GF) @ M if M is not None else W_U[i] * GF                                                         # the lens vectors of tokens at this layer: J^T (gain x word vector)
        X = vec(cka_ids); X = X - X.mean(0); G_ = X @ X.T; grams.append((G_ / G_.norm()).cpu()); X = vec(dim_ids); X = X - X.mean(0); ev = torch.linalg.eigvalsh((X.T @ X).double()).flip(0).clamp(min=0); DIM[l] = float((torch.cumsum(ev, 0) / ev.sum() < 0.9).sum() + 1) / d; del X, G_, ev, h, M
        if l % 8 == 0 or l == N - 1: print(f"  {size} layer {l}: K {R['K'][l].mean():.2f} (random {KR[l]:.2f}), first word = next word {100 * R['N1'][l].mean():.1f}%, {time.time() - t2:.0f} s", flush=True)
    CKA = np.array([[float((a_ * b_).sum()) for b_ in grams] for a_ in grams], np.float32); np.savez_compressed(f"{RUN_DIR}/p1-run512-{size}.npz", **R, K_random=KR, dim90=DIM, cka=CKA, top1=TOP1, pred=PRED.numpy().astype(np.int32), shuffle=SH.numpy().astype(np.int16), positions=VIDX, prompt_name=np.array([x["name"] for x in P_USE]), prompt_offsets=off, prompt_K=PK, prompt_top1=PT, n_layers=N)
    INFO["models"][size] = dict(model=mid, blocks=N, width=d, texts=nt, prompts=len(P_USE), minutes=round((time.time() - t0) / 60, 1), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if not TEST else 0); json.dump(INFO, open(f"{RUN_DIR}/p1-run512-info.json", "w"), indent=1); print(f"{size}: finished and saved, {INFO['models'][size]['minutes']} min", flush=True)
    if TEST: globals()["LAST"] = dict(model=model, J=J, H=H, HP=HP, norm=norm, W_U=W_U, GF=GF)
    del model, H, HP, grams; gc.collect()
    if not TEST: torch.cuda.empty_cache()
INFO.update(gpu=gpu, transformers=str(tv), torch=torch.__version__)'''
C4 = '''# 4 · The 7B model
measure("7B")'''
C5 = '''# 5 · The 13B model
measure("13B")'''
C6 = '''# 6 · One zip file, then download
INFO["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z"); json.dump(INFO, open(f"{RUN_DIR}/p1-run512-info.json", "w"), indent=1); ZP = f"{BASE}/p1-run512-all.zip"
with zipfile.ZipFile(ZP, "w", zipfile.ZIP_DEFLATED) as z_: [z_.write(os.path.join(RUN_DIR, f_), f_) for f_ in sorted(os.listdir(RUN_DIR))]
print("RUN 5.12 FINISHED |", os.path.getsize(ZP) / 1e6, "MB | SHA-256", hashlib.sha256(open(ZP, "rb").read()).hexdigest())
if not TEST:
    from google.colab import files; files.download(ZP)'''
MD = f"""# Paper 1 · Run 5.12 · Sensory, workspace and motor layers in OLMo-2 7B and 13B

**Plan:** `Run 5.12 - test plan (layer groups).md` (SHA-256 `{PLAN_SHA[:16]}…`).

1. Runtime → Change runtime type → **A100**. 2. Runtime → **Run all**. 3. Drag the two lens files into the file panel on the left. The notebook waits for them.
4. At the end one zip file is downloaded. Then **Runtime → Disconnect and delete runtime**."""
cell = lambda t, k: dict(cell_type=k, metadata={}, source=t.splitlines(True), **({} if k == "markdown" else dict(execution_count=None, outputs=[])))
nb = dict(cells=[cell(MD, "markdown")] + [cell(c, "code") for c in (C1, C2, C3, C4, C5, C6)], metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="A100", machine_shape="hm"), kernelspec=dict(name="python3", display_name="Python 3")), nbformat=4, nbformat_minor=0)
out = os.path.join(P1, "p1_run512_colab.ipynb"); json.dump(nb, open(out, "w", encoding="utf8"), ensure_ascii=False, indent=1); print("written:", os.path.basename(out), f"{os.path.getsize(out) / 1e3:.0f} KB | plan {PLAN_SHA[:16]} | lens files", {k: (v[0], v[1][:16]) for k, v in LS.items()})

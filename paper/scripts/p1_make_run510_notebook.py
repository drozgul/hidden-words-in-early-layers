"""
Paper 1: builds the two Colab notebooks of run 5.10, p1_run510_7B_colab.ipynb and p1_run510_13B_colab.ipynb ("Run 5.10 - test plan").
  7B    the J-lens of run 5.8/5.9 is uploaded (exp5-lens-average-f16.npy); it reads the new facts (own, twin, named twin). Check: the same lists as in run 5.8 for 100 old facts.
        Then the R-lens (Blank, Bhatia, Nanda 2026) is built from the same 64 texts and reads the same prompts: for a later paper, not for paper 1.
  13B   the lens is built from the same 32 texts as in run 5.5, after a numeric check of the calculation; it reads the new facts and the 330 facts of run 5.9; then the blocked cue (test 2 of run 5.9).
The code for reading and blocking comes from run 5.9, the code for the lens from run 5.5. No result is printed, only the checks. The frozen analysis runs on the Mac.
Run it with:  <python> -I scripts/p1_make_run510_notebook.py
"""
import base64, gzip, hashlib, io, json, os
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment")
sha = lambda b: hashlib.sha256(b).hexdigest(); rb = lambda *p: open(os.path.join(*p), "rb").read()
W = np.load(os.path.join(E, "data", "exp5-run59-words.npz")); older = {x["name"]: x for x in json.load(open(os.path.join(E, "data", "exp5-run59-older-facts.json")))["items"]}
b = io.BytesIO(); np.savez_compressed(b, forms=W["forms"], lut=W["lut"], v1_names=W["v1_names"], v1_top25=W["v1_top25"]); WORDS = b.getvalue()
V1 = json.dumps([dict(name=str(n), sentence=older[str(n)]["prompt"]) for n in W["v1_names"]]).encode()
c = np.load(os.path.join(E, "data", "exp5-lens-corpus.npz")); b = io.BytesIO(); np.savez_compressed(b, ids=c["ids"][:32]); CORPUS = b.getvalue(); b = io.BytesIO(); np.savez_compressed(b, ids=c["ids"][:64]); CORPUS64 = b.getvalue()
LENS_SHA = sha(rb(E, "results", "run 5.8", "lens", "exp5-lens-average-f16.npy"))
plan = sorted(f for f in os.listdir(P1) if f.startswith("Run 5.10 - test plan")); PLAN_SHA = sha(rb(P1, plan[-1])) if plan else "none"

C1 = '''# 1 · GPU, memory, libraries
import torch, importlib.metadata as md, psutil
from packaging.version import Version
assert torch.cuda.is_available(), "No GPU found: Runtime → Change runtime type"
DEVICE = "cuda"; gpu = torch.cuda.get_device_name(0)
print(f"GPU: {gpu}, {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB | RAM: {psutil.virtual_memory().total / 1e9:.0f} GB")
tv = Version(md.version("transformers")); print("transformers", tv, "| torch", torch.__version__)
if tv < Version("5.0"):
    !pip -q install -U "transformers>=5.20,<6" accelerate
    raise SystemExit("transformers was upgraded: Runtime → Restart session, then run the notebook from the top.")'''

def c2(size, files):
    return ("# @title 2 · Embedded inputs (made on the Mac; do not edit) { display-mode: \"form\" }\nimport io, gzip, base64, hashlib, json, os, re, time, gc\nimport numpy as np\nSIZE = \"" + size + "\"\nSHA = " + json.dumps({k: sha(v) for k, v in files.items()})
            + "\nPLAN_SHA = \"" + PLAN_SHA + "\"\nLENS_SHA = \"" + LENS_SHA + "\"\n_raw = {\n" + "".join(f'    "{k}": gzip.decompress(base64.b64decode("{base64.b64encode(gzip.compress(v, 9, mtime=0)).decode()}")),\n' for k, v in files.items()) + '''}
for k_, v_ in _raw.items():
    assert hashlib.sha256(v_).hexdigest() == SHA[k_], f"the embedded file {k_} is damaged"
ALL = json.loads(_raw["ALL"].decode())["items"]; V1S = json.loads(_raw["V1"].decode()); WORDS = dict(np.load(io.BytesIO(_raw["WORDS"]))); CORPUS = np.load(io.BytesIO(_raw["CORPUS"]))["ids"] if "CORPUS" in _raw else None
print(SIZE, "|", len(ALL), "facts,", sum(len(x["sentences"]) for x in ALL), "sentences |", len(WORDS["forms"]), "words")''')

C3 = '''# 3 · Settings and the model. "eager" attention: the attention weights can be blocked
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL_ID = f"allenai/OLMo-2-1124-{SIZE}-Instruct"; BASE = os.environ.get("P1_BASE", "/content/P1"); RUN_DIR = f"{BASE}/run5.10-{SIZE}"; LIMIT = int(os.environ.get("P1_LIMIT", "0")) or None; TEST = "P1_BASE" in os.environ
BATCH, N_WRITE, TOP, N_NEAR, SKIP_FIRST, N_TEXTS = 16, 8, 40, 20, 16, int(os.environ.get("P1_TEXTS", "64" if SIZE == "7B" else "32"))
os.makedirs(RUN_DIR, exist_ok=True); INFO = {"run": "5.10", "model": MODEL_ID, "inputs_sha256": SHA, "plan_sha256": PLAN_SHA, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}; CHECKS = {}
if not TEST and SIZE == "13B":
    assert torch.cuda.get_device_properties(0).total_memory / 1e9 >= 38, "The 13B needs an A100 (40 GB): Runtime → Change runtime type"
t0 = time.time(); tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map=DEVICE, attn_implementation="eager", dtype=torch.bfloat16)
model.eval(); model.requires_grad_(False)
N_LAYERS, WIDTH = model.config.num_hidden_layers, model.config.hidden_size; N_SRC = N_LAYERS - 1; BLOCK_FROM = {32: 14, 40: 18}[N_LAYERS]      # the block starts at the same relative depth
assert model.config._attn_implementation == "eager" and not model.config.tie_word_embeddings and N_LAYERS == {"7B": 32, "13B": 40}[SIZE]
BOS, PAD = tok.bos_token_id, tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
assert BOS == tok.convert_tokens_to_ids("<|endoftext|>") == 100257, BOS                      # the start mark, as in runs 5.1 to 5.9
V = len(tok); assert V == len(WORDS["lut"])
GF, W_U = model.model.norm.weight.float(), model.lm_head.weight[:V].float()        # gain of the final norm; the word table
def lin(y):                                                               # the order of the words in softmax(W_U norm(y)); the norm only multiplies by one positive number
    return (y * GF) @ W_U.T
FORMS = [str(f) for f in WORDS["forms"]]; AT = {f: k for k, f in enumerate(FORMS)}; LUT = WORDS["lut"]; TOKENS = {}
for t_, k_ in enumerate(LUT):
    if k_ >= 0: TOKENS.setdefault(int(k_), []).append(t_)
plain = lambda s: re.sub(r"[^a-z]", "", s.lower())
print(f"loaded in {time.time() - t0:.0f} s: {N_LAYERS} blocks x {WIDTH}; the block starts at {BLOCK_FROM}"); INFO.update(gpu=gpu, transformers=str(tv), torch=torch.__version__)'''

LENS7 = '''# 4 · The average J-lens of run 5.8 (64 texts), uploaded and checked
LENS_FILE = os.environ.get("P1_LENS", "/content/exp5-lens-average-f16.npy")
if not os.path.exists(LENS_FILE): raise SystemExit("The lens is missing. Upload exp5-lens-average-f16.npy to /content, then run this cell again.")
if not TEST:
    h_ = hashlib.sha256()
    with open(LENS_FILE, "rb") as f_:
        while c_ := f_.read(1 << 24): h_.update(c_)
    if h_.hexdigest() != LENS_SHA: raise SystemExit(f"The lens file is not complete ({os.path.getsize(LENS_FILE) / 1e6:.0f} MB) or damaged. Wait for the end of the upload, then run this cell again.")
MU = torch.from_numpy(np.load(LENS_FILE)).to(DEVICE).float(); assert MU.shape == (N_SRC, WIDTH, WIDTH), MU.shape
print("lens ready:", tuple(MU.shape))'''

LENS_CODE = '''T_SEQ = CORPUS.shape[1]; VIDX = torch.arange(SKIP_FIRST, T_SEQ - 1, device=DEVICE)
import contextlib, types
def ln_rule(self, x):                                                       # LN-rule: the size of the state is a constant in the backward pass
    t = x.dtype; x = x.to(torch.float32); f = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon).detach(); return (self.weight * (x * f)).to(t)
def mlp_rule(self, x):                                                      # identity rule: act(z) = z * constant; half rule: half of the gradient to each branch of the product. The forward values stay the same
    z, u = self.gate_proj(x), self.up_proj(x); a = self.act_fn(z).detach(); q = z * torch.sigmoid(z).detach(); a_ = a + (q - q.detach()); p = 0.5 * (a_ * u.detach() + a * u); return self.down_proj(a * u.detach() + (p - p.detach()))
class RRules:
    """the backward rules of the R-lens (Blank, Bhatia, Nanda 2026): norms of the residual stream and gated MLPs; attention, q and k norms and all linear layers stay as they are"""
    def __enter__(self):
        assert model.config.hidden_act == "silu"; self.old = [(m, m.forward) for b in model.model.layers for m in (b.post_attention_layernorm, b.post_feedforward_layernorm, b.mlp)]
        for m, _ in self.old: m.forward = types.MethodType(mlp_rule if hasattr(m, "gate_proj") else ln_rule, m)
    def __exit__(self, *e):
        for m, f in self.old: m.forward = f
def lens_graph(ids_row, B):
    cap = {}
    def emb_hook(m, a, out):
        cap[0] = out.detach().requires_grad_(True); return cap[0]
    def blk_hook(i):
        def hook(m, a, out): cap[i] = out[0] if isinstance(out, tuple) else out
        return hook
    hs = [model.model.embed_tokens.register_forward_hook(emb_hook)] + [model.model.layers[i - 1].register_forward_hook(blk_hook(i)) for i in range(1, N_LAYERS)]
    try:
        with torch.enable_grad(): model.model(input_ids=ids_row.expand(B, -1).contiguous(), use_cache=False)
    finally:
        for h in hs: h.remove()
    return cap[N_LAYERS - 1], [cap[i] for i in range(N_SRC)]
def jacobian_text(ids_row, B, rule="J"):
    """J_l = mean over the sources s of the sum over the targets t >= s of dz_t / dh_l,s    (z = the last layer but one; sources and targets: positions 16 to 126)"""
    with (RRules() if rule == "R" else contextlib.nullcontext()): z, srcs = lens_graph(ids_row, B)
    J = torch.zeros(N_SRC, WIDTH, WIDTH); bi = torch.arange(B, device=DEVICE)
    for d0 in range(0, WIDTH, B):
        nb = min(B, WIDTH - d0); cot = torch.zeros_like(z); cot[bi[:nb, None], VIDX[None, :], (d0 + bi[:nb])[:, None]] = 1
        J[:, d0:d0 + nb] = torch.stack([g[:nb][:, VIDX].float().mean(1) for g in torch.autograd.grad(z, srcs, grad_outputs=cot, retain_graph=True)]).cpu()
    return J
# the numeric check: push one state a little along its own gradient and see whether the read-out changes as the gradient says
row_ = torch.tensor(CORPUS[:1], device=DEVICE, dtype=torch.long); ratio_ = []
def z_pushed(l, s, d):
    out_ = {}
    def push(m, a, out):
        h = (out[0] if isinstance(out, tuple) else out).clone(); h[0, s] = (h[0, s].float() + d).to(h.dtype); return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    def grab(m, a, out): out_["z"] = (out[0] if isinstance(out, tuple) else out).float()
    hs = [(model.model.layers[l - 1] if l else model.model.embed_tokens).register_forward_hook(push), model.model.layers[N_LAYERS - 2].register_forward_hook(grab)]
    try:
        with torch.no_grad(): model.model(input_ids=row_, use_cache=False)
    finally:
        for h in hs: h.remove()
    return out_["z"][0]
z_, src_ = lens_graph(row_, 1); torch.manual_seed(510)
for r_ in range(3):
    g_ = torch.nn.functional.normalize(torch.randn(WIDTH, device=DEVICE), dim=0) if r_ else torch.nn.functional.normalize(W_U[int(row_[0, 60])] * GF, dim=0)
    cot = torch.zeros_like(z_); cot[0, VIDX] = g_.to(z_.dtype); G_ = torch.autograd.grad(z_, src_, grad_outputs=cot, retain_graph=True)
    for l in (N_LAYERS // 4, N_LAYERS // 2, 3 * N_LAYERS // 4):
        for s in (30, 70, 110) if T_SEQ > 111 else (SKIP_FIRST, T_SEQ - 3):
            g = G_[l][0, s].float(); eps = 0.05 * float(src_[l][0, s].float().norm()); u = g / g.norm(); zp, zm = z_pushed(l, s, eps * u), z_pushed(l, s, -eps * u)
            ratio_.append(float(((zp - zm)[VIDX].double() @ g_.double()).sum() / (2 * eps * g.norm())))
del z_, src_, G_, cot; gc.collect(); torch.cuda.empty_cache()
CHECKS["lens_numeric_ratio"] = [round(r, 3) for r in ratio_]; CHECKS["lens_numeric_median"] = round(float(np.median(ratio_)), 3)
print("numeric check: measured change / calculated change, middle value", CHECKS["lens_numeric_median"], "| all:", CHECKS["lens_numeric_ratio"])
if not 0.9 <= CHECKS["lens_numeric_median"] <= 1.1: raise SystemExit("THE NUMERIC CHECK FAILED: the lens is not calculated correctly. Stop here (plan, section 7).")
# the R rules must not change what the model calculates, only the way back
if SIZE == "7B":
    with torch.no_grad():
        a_ = lens_graph(row_, 1)[0]
        with RRules(): b_ = lens_graph(row_, 1)[0]
    CHECKS["R_rules_change_the_model"] = float((a_.float() - b_.float()).abs().max() / a_.float().abs().max()); print("R rules: largest change of the model's own numbers:", CHECKS["R_rules_change_the_model"])
    if CHECKS["R_rules_change_the_model"] > 1e-3: raise SystemExit("CHECK FAILED: the R rules change the model. Stop here (plan, section 7).")
RULE = "R" if SIZE == "7B" else "J"
if "LS" not in globals(): LS = dict(done=0, B=(12 if SIZE == "7B" else 6) if not TEST else WIDTH, sum=torch.zeros(N_SRC, WIDTH, WIDTH), half=None, sec=[])      # survives a second run of this cell (it goes on)
while LS["done"] < N_TEXTS:
    t1 = time.time()
    try: J_ = jacobian_text(torch.tensor(CORPUS[LS["done"]:LS["done"] + 1], device=DEVICE, dtype=torch.long), LS["B"], RULE)
    except torch.cuda.OutOfMemoryError: J_ = None
    if J_ is None:
        gc.collect(); torch.cuda.empty_cache(); assert LS["B"] > 1, "out of GPU memory"; LS["B"] //= 2; print("out of GPU memory: now", LS["B"], "backward passes per call"); continue
    assert torch.isfinite(J_).all(); LS["sum"] += J_; LS["done"] += 1; LS["sec"].append(time.time() - t1)
    if LS["done"] == N_TEXTS // 2: LS["half"] = LS["sum"].clone()
    if LS["done"] in (1, 2, 4) or LS["done"] % 4 == 0: print(f"{RULE}-lens: {LS['done']} of {N_TEXTS} texts, {LS['sec'][-1]:.0f} s for the last one, about {(N_TEXTS - LS['done']) * np.mean(LS['sec'][-4:]) / 60:.0f} min left")
A_, B_ = LS["half"].flatten(1), (LS["sum"] - LS["half"]).flatten(1); CHECKS["lens_two_halves_cosine"] = [round(float(torch.nn.functional.cosine_similarity(A_[l], B_[l], dim=0)), 3) for l in range(N_SRC)]; del A_, B_
M_ = LS["sum"] / N_TEXTS; M_ = (M_ / M_.abs().amax((1, 2), keepdim=True)).to(DEVICE).float()          # every layer divided by its largest number: the order of the words does not change
INFO.update(lens_minutes=round(sum(LS["sec"]) / 60, 1), lens_texts=N_TEXTS); print(f"{RULE}-lens ready:", tuple(M_.shape), "in", INFO["lens_minutes"], "min")
if SIZE == "7B": MU_R = M_; MU = MU.to(DEVICE); CHECKS["cosine_R_and_J_lens"] = [round(float(torch.nn.functional.cosine_similarity(MU[l].flatten(), MU_R[l].flatten(), dim=0)), 3) for l in range(N_SRC)]; print("R-lens and J-lens, cosine per layer:", CHECKS["cosine_R_and_J_lens"][::5])
else: MU = M_'''

LENS13 = '''# 4 · The J-lens of the 13B from 32 texts (the recipe and the texts of run 5.5), after a numeric check
''' + LENS_CODE

LENS_R = '''# 10 · The R-lens of the 7B from the same 64 texts, after the numeric check of the lens program (for a later paper). The main file is saved already
MU = MU.cpu(); gc.collect(); torch.cuda.empty_cache()
''' + LENS_CODE

C5 = '''# 5 · Sentences, groups, reading and blocking (the code of run 5.9)
ITEMS = []; FACTS = ALL if SIZE == "13B" else [x for x in ALL if x["set"] == "new"]
if LIMIT: FACTS = FACTS[::max(1, len(FACTS) // LIMIT)][:LIMIT]
for c in range(3):                                                         # 0 own, 1 twin, 2 named twin
    for x in FACTS:
        if c < len(x["sentences"]):
            ids_ = tok.encode(x["sentences"][c].rstrip(" "), add_special_tokens=False); cue_ = x["cue_tokens"][c]; assert len(ids_) == x["n"][c] and cue_[-1] < len(ids_) - 1, x["name"]
            ITEMS.append(dict(name=x["name"], cond=c, ids=[BOS] + ids_, cue=[k + 1 for k in cue_], answers=x["answers"][c], h=AT[plain(x["hidden"])], text=x["sentences"][c]))
N_MAIN = len(ITEMS)
if SIZE == "7B":                                                           # 100 facts of runs 5.7 and 5.8, only for the check
    for x in V1S[:LIMIT]:
        ITEMS.append(dict(name=x["name"], cond=9, ids=[BOS] + tok.encode(x["sentence"].rstrip(" "), add_special_tokens=False), cue=[1], answers=["-"], h=0, text=x["sentence"]))
def groups(rows):
    rows = sorted(rows, key=lambda n: (len(ITEMS[n]["ids"]), n)); return [rows[a:a + BATCH] for a in range(0, len(rows), BATCH)]
H_TOK = [torch.tensor(TOKENS[x["h"]], device=DEVICE) for x in ITEMS]
BLK = {"mask": None, "layers": (0, -1)}; SEE = {"states": None, "att": None}
def att_pre(i):
    def hook(mod, args, kw):
        if BLK["mask"] is not None and BLK["layers"][0] <= i <= BLK["layers"][1]:
            a = kw["attention_mask"]; assert a is not None and a.dim() == 4 and a.is_floating_point() and a.shape[-2:] == BLK["mask"].shape[-2:]
            kw["attention_mask"] = a.masked_fill(BLK["mask"], torch.finfo(a.dtype).min)
        return args, kw
    return hook
def att_post(i):
    def hook(mod, args, out):
        if SEE["att"] is not None: SEE["att"](i, out[1])
    return hook
def state_hook(i):                                                          # h_i = output of block i - 1
    def hook(mod, args, out):
        if SEE["states"] is not None: SEE["states"](i, out[0] if isinstance(out, tuple) else out)
    return hook
for i_, l_ in enumerate(model.model.layers):
    l_.self_attn.register_forward_pre_hook(att_pre(i_), with_kwargs=True); l_.self_attn.register_forward_hook(att_post(i_))
    if i_ + 1 < N_SRC: l_.register_forward_hook(state_hook(i_ + 1))
def forward(rows, seqs, hide=None, layers=(0, -1), states=None, att=None):
    """one pass. hide = per row the token numbers (start mark = 0) that no word after the cue may look at, or None"""
    tm = max(len(s) for s in seqs); ids = torch.tensor([[PAD] * (tm - len(s)) + s for s in seqs], device=DEVICE); mask = torch.tensor([[0] * (tm - len(s)) + [1] * len(s) for s in seqs], device=DEVICE)
    if hide is not None:
        B = torch.zeros(len(rows), 1, tm, tm, dtype=torch.bool)
        for r, (n, s) in enumerate(zip(rows, seqs)):
            if hide[r]:
                o = tm - len(s); B[r, 0, torch.arange(o + ITEMS[n]["cue"][-1] + 1, tm)[:, None], torch.tensor([o + g for g in hide[r]])[None]] = True
        BLK.update(mask=B.to(DEVICE), layers=layers)
    SEE.update(states=states, att=att)
    try:
        with torch.no_grad():
            if states is not None: states(0, model.model.embed_tokens(ids))
            return model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=1).logits[:, -1, :V].float()
    finally:
        BLK["mask"] = None; SEE.update(states=None, att=None)
def write(rows, lg):
    """the model's next 8 tokens, always the most likely one"""
    seqs, new = [list(ITEMS[n]["ids"]) for n in rows], [[] for _ in rows]
    for k in range(N_WRITE):
        for s, w, t in zip(seqs, new, lg.argmax(-1).tolist()): s.append(t); w.append(t)
        if k < N_WRITE - 1: lg = forward(rows, seqs)
    return [tok.decode(w) for w in new]
def place_of(S, toks): return (S > S[:, toks].amax(-1, keepdim=True)).sum(-1) + 1          # place of a word (its best token) in every list
clean = lambda s: " " + re.sub(r"[\\W_]+", " ", s.lower()).strip() + " "
print(len(ITEMS), "sentences")'''

C6 = '''# 6 · The lens at every word of every sentence, and the model's answers
t1 = time.time(); OFF = np.cumsum([0] + [len(x["ids"]) - 1 for x in ITEMS]); T_ = int(OFF[-1])            # the start mark is left out
H = torch.empty(T_, N_SRC, WIDTH, dtype=model.dtype); ANSWER, ATT = [""] * len(ITEMS), [None] * len(ITEMS)
for rows in groups(range(len(ITEMS))):
    seqs = [ITEMS[n]["ids"] for n in rows]; tm = max(len(s) for s in seqs); acc = torch.zeros(len(rows), tm, device=DEVICE)
    def keep(i, h):
        x_ = h.detach().cpu()
        for r, n in enumerate(rows): H[OFF[n]:OFF[n + 1], i] = x_[r, tm - len(seqs[r]) + 1:]
    def look(i, w):                                                         # attention of the words after the cue, for the choice of the control group
        if i >= BLOCK_FROM:
            m = w.float().mean(1)
            for r, n in enumerate(rows): acc[r] += m[r, tm - len(seqs[r]) + ITEMS[n]["cue"][-1] + 1:].sum(0) / (N_LAYERS - BLOCK_FROM)
    lg = forward(rows, seqs, states=keep, att=look)
    for r, (n, w) in enumerate(zip(rows, write(rows, lg))): ANSWER[n], ATT[n] = w, acc[r, tm - len(seqs[r]) + 1:].cpu().numpy().astype(np.float64)
OK = [int(any(clean(a) in clean(ANSWER[n]) for a in x["answers"])) for n, x in enumerate(ITEMS)]
own_ = np.repeat(np.arange(len(ITEMS)), np.diff(OFF))
def read_with(M):
    """the first 40 tokens of the lens at every word and layer, and the place of the hidden word"""
    A, P = np.zeros((T_, N_SRC, TOP), np.int32), np.zeros((T_, N_SRC), np.int32)
    for l in range(N_SRC):
        for a in range(0, T_, 512):
            S = lin(H[a:a + 512, l].to(DEVICE).float() @ M[l].T); A[a:a + 512, l] = S.topk(TOP, -1).indices.cpu().numpy()
            for n in np.unique(own_[a:a + 512]):
                q = np.flatnonzero(own_[a:a + 512] == n); P[a + q, l] = place_of(S[int(q[0]):int(q[-1]) + 1], H_TOK[n]).cpu().numpy()
    return A, P
LISTS, HPLACE = read_with(MU)
if SIZE == "7B":                                                           # the same model and lens as in run 5.8?
    at_ = {x["name"]: n for n, x in enumerate(ITEMS) if x["cond"] == 9}; q_ = [(at_[str(k)], j) for j, k in enumerate(WORDS["v1_names"]) if str(k) in at_]
    CHECKS["same_top25_as_run_5.8"] = float(np.mean([len(set(LISTS[OFF[n + 1] - 1, l, :25].tolist()) & set(WORDS["v1_top25"][j, l].tolist())) / 25 for n, j in q_ for l in range(N_SRC)]))
    print(f"the top-25 lists of {len(q_)} old sentences agree with run 5.8 in {100 * CHECKS['same_top25_as_run_5.8']:.2f}% of the words")
    if CHECKS["same_top25_as_run_5.8"] < 0.97 and not TEST: raise SystemExit("CHECK FAILED: the model or the lens is not the one of run 5.8. Stop here (plan, section 7).")
print(f"read in {(time.time() - t1) / 60:.1f} min")'''

C7 = '''# 7 · The 20 nearest words of every word on the word map (this model's own word table, its middle taken out; as in the addendum of run 5.9)
real_ = np.flatnonzero(LUT >= 0); vec = lambda t: W_U[torch.from_numpy(np.asarray(t)).to(DEVICE)] * GF; mid_ = sum(vec(real_[a:a + 8192]).double().sum(0) for a in range(0, len(real_), 8192)) / len(real_)
sps_ = np.array([t for t in real_ if tok.decode([int(t)])[:1] == " "]); wd_ = np.unique(LUT[sps_]); wi_ = {int(k): i for i, k in enumerate(wd_)}
U_ = torch.zeros(len(wd_), WIDTH, device=DEVICE)
for a in range(0, len(sps_), 8192): U_.index_add_(0, torch.tensor([wi_[int(k)] for k in LUT[sps_[a:a + 8192]]], device=DEVICE), torch.nn.functional.normalize((vec(sps_[a:a + 8192]).double() - mid_).float(), dim=1))
U_ = torch.nn.functional.normalize(U_, dim=1); NEAR20 = np.full((len(FORMS), N_NEAR), -1, np.int32)
for a in range(0, len(wd_), 2048):
    S_ = U_[a:a + 2048] @ U_.T; S_[torch.arange(len(S_)), torch.arange(a, a + len(S_))] = -9; NEAR20[wd_[a:a + 2048]] = wd_[S_.topk(N_NEAR, -1).indices.cpu().numpy()]
del U_, S_; print("nearest to Portugal:", ", ".join(FORMS[k] for k in NEAR20[AT["portugal"]][:12])); print("word map ready:", len(wd_), "words")'''

C8 = '''# 8 · Only on the 13B: the blocked cue (test 2 of run 5.9). From block 18 on no word after the cue can look at the cue; the control hides as many other words
import itertools, math
def control_group(att, cue, seed):
    """the rule of run 5.9: as many tokens as the cue, from the words before it, without the first three tokens; the group whose attention is closest to the cue's"""
    c, n = list(range(3, cue[0])), len(cue)
    if len(c) < n: return None
    if math.comb(len(c), n) <= 20000: G = np.array(list(itertools.combinations(c, n)))
    else:
        r = np.random.default_rng([59, seed]); G = np.unique(np.sort(np.array([r.choice(c, n, replace=False) for _ in range(20000)]), 1), axis=0)
    return [int(k) for k in G[np.argmin(np.abs(att[G].sum(1) - att[cue].sum()))]]
BL = {}
if SIZE == "13B":
    t1 = time.time(); R_ = [n for n in range(N_MAIN) if ITEMS[n]["cond"] == 0]; pos_ = {n: i for i, n in enumerate(R_)}
    CTRL = {n: control_group(ATT[n], [k - 1 for k in ITEMS[n]["cue"]], n) for n in R_}; HID = np.zeros((len(R_), 3, N_SRC), np.int32); ok_, big_ = True, 0.0
    for rows in groups(R_):
        seqs = [ITEMS[n]["ids"] for n in rows]; tm = max(len(s) for s in seqs)
        for c, hide in enumerate((None, [ITEMS[n]["cue"] for n in rows], [[g + 1 for g in CTRL[n]] if CTRL[n] else [] for n in rows])):
            st = {}
            def look(i, w):
                global big_
                if i >= BLOCK_FROM and c == 1:
                    for r, n in enumerate(rows):
                        o = tm - len(seqs[r]); k_ = [o + g for g in hide[r]]; big_ = max(big_, float(w[r][:, k_[-1] + 1:][:, :, k_].max()))
            forward(rows, seqs, hide, (BLOCK_FROM, N_LAYERS - 1), states=lambda i, h: st.__setitem__(i, h[:, -1].float()), att=look)
            S = lin(torch.einsum("lbd,lkd->lbk", torch.stack([st[i] for i in range(N_SRC)]), MU))
            for r, n in enumerate(rows): HID[pos_[n], c] = place_of(S[:, r], H_TOK[n]).cpu().numpy()
        if ok_:                                                             # an empty block changes nothing
            ok_ = bool(torch.equal(forward(rows, seqs), forward(rows, seqs, [[] for _ in rows], (BLOCK_FROM, N_LAYERS - 1))))
    CHECKS.update(block_empty_changes_nothing=ok_, block_largest_blocked_weight=big_, block_none_is_the_reading=float(np.mean((HID[:, 0] <= 10) == (HPLACE[OFF[np.array(R_) + 1] - 1] <= 10))))
    if not (ok_ and big_ == 0): raise SystemExit("CHECK FAILED: the blocking tool does not work as planned. Stop here (plan, section 7).")
    BL = dict(block=HID, block_name=np.array([ITEMS[n]["name"] for n in R_]), block_room=np.array([CTRL[n] is not None for n in R_]), block_att=np.array([[ATT[n][[k - 1 for k in ITEMS[n]["cue"]]].sum(), ATT[n][CTRL[n]].sum() if CTRL[n] else 0] for n in R_]))
    print(f"blocks in {(time.time() - t1) / 60:.1f} min;", {k: v for k, v in CHECKS.items() if k.startswith("block")})'''

C9 = '''# 9 · Save and download. No result is printed
E_ = int(OFF[N_MAIN]); M_ = range(N_MAIN)
np.savez_compressed(f"{RUN_DIR}/p1-run510-{SIZE}.npz", n_layers=N_LAYERS, name=np.array([ITEMS[n]["name"] for n in M_]), cond=np.array([ITEMS[n]["cond"] for n in M_], np.int8), offsets=OFF[:N_MAIN + 1], ok=np.array(OK[:N_MAIN], np.int8), answer=np.array(ANSWER[:N_MAIN]),
                    place=HPLACE[:E_], top=LUT[LISTS[:E_, :, :TOP]].astype(np.int32), top_token=LISTS[:E_, :, :TOP], token_ids=np.concatenate([ITEMS[n]["ids"][1:] for n in M_]).astype(np.int32), forms=WORDS["forms"], near20=NEAR20, map_words=wd_.astype(np.int32), **BL)
INFO.update(finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), checks=CHECKS, sentences=N_MAIN); json.dump(INFO, open(f"{RUN_DIR}/p1-run510-{SIZE}-info.json", "w"), indent=1)
import zipfile
zp_ = f"{RUN_DIR}/p1-run510-{SIZE}-all.zip"
with zipfile.ZipFile(zp_, "w", zipfile.ZIP_STORED) as z_:
    for n_ in (f"p1-run510-{SIZE}.npz", f"p1-run510-{SIZE}-info.json"): z_.write(f"{RUN_DIR}/{n_}", n_)
print(f"saved {zp_} ({os.path.getsize(zp_) / 1e6:.0f} MB), SHA-256 {hashlib.sha256(open(zp_, 'rb').read()).hexdigest()}"); print("checks:", CHECKS)
try:
    from google.colab import files; files.download(zp_)
except ImportError: pass
print("Saved.")'''

C9R = '''# 11 · Only on the 7B: the R-lens reads the same prompts (the states are still in memory); second file
LISTS_R, PLACE_R = read_with(MU_R); np.savez_compressed(f"{RUN_DIR}/p1-run510-{SIZE}-Rlens.npz", top_R=LUT[LISTS_R[:E_]].astype(np.int32), place_R=PLACE_R[:E_], top_token_R=LISTS_R[:E_])
INFO.update(finished_R=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks=CHECKS); json.dump(INFO, open(f"{RUN_DIR}/p1-run510-{SIZE}-R-info.json", "w"), indent=1); zr_ = f"{RUN_DIR}/p1-run510-{SIZE}-R-all.zip"
with zipfile.ZipFile(zr_, "w", zipfile.ZIP_STORED) as z_:
    for n_ in (f"p1-run510-{SIZE}-Rlens.npz", f"p1-run510-{SIZE}-R-info.json"): z_.write(f"{RUN_DIR}/{n_}", n_)
print(f"saved {zr_} ({os.path.getsize(zr_) / 1e6:.0f} MB), SHA-256 {hashlib.sha256(open(zr_, 'rb').read()).hexdigest()}")
try:
    from google.colab import files; files.download(zr_)
except ImportError: pass'''

C10 = '''# 12 · Save the lens that was built here, so that it is never paid for twice
LF_ = f"{RUN_DIR}/p1-run510-{SIZE}-{RULE}-lens-average-f16.npy"; np.save(LF_, (MU_R if SIZE == "7B" else MU).cpu().numpy().astype(np.float16)); print(f"{LF_} ({os.path.getsize(LF_) / 1e9:.2f} GB), SHA-256 {hashlib.sha256(open(LF_, 'rb').read()).hexdigest()}")
try:
    from google.colab import files; files.download(LF_)
except ImportError: pass
print("ALL DONE. When both downloads have finished: Runtime → Disconnect and delete runtime.")'''

for size in ("7B", "13B"):
    files = {"ALL": rb(P1, "data", "p1-run510-all.json"), "V1": V1, "WORDS": WORDS, "CORPUS": CORPUS if size == "13B" else CORPUS64}
    intro = f"# Paper 1 · Run 5.10 · {size}\n\n**Plan:** `{plan[-1] if plan else 'none'}` (SHA-256 `{PLAN_SHA[:16]}…`).\n\n" + ("**Before the start:** upload `exp5-lens-average-f16.npy` (1.04 GB) into `/content`. First the J-lens reads the prompts (paper 1, about 20 minutes) and the main file is saved. Then the R-lens is built from 64 texts (later paper): about 65 minutes on an A100, about 4 hours on an L4.\n\n" if size == "7B" else "**Needs an A100 (40 GB).** The lens is built here, about 80 minutes; everything else takes about 20 minutes.\n\n") + "No result is printed, only the checks. **When finished: Runtime → Disconnect and delete runtime.**"
    cells = [("markdown", intro)] + [("code", s) for s in (C1, c2(size, files), C3, LENS7 if size == "7B" else LENS13, C5, C6, C7, C8, C9, *((LENS_R, C9R) if size == "7B" else ()), C10)]
    for k, s in cells:
        if k == "code": compile(s.replace("!pip", "#pip"), "<cell>", "exec")
    nb = {"cells": [dict(cell_type=k, metadata={}, source=s.splitlines(keepends=True), **({} if k == "markdown" else dict(outputs=[], execution_count=None))) for k, s in cells], "metadata": {"accelerator": "GPU", "colab": {"gpuType": "A100", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    out = os.path.join(P1, f"p1_run510_{size}_colab.ipynb"); json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1); print(os.path.basename(out), f"{os.path.getsize(out) / 1e6:.1f} MB; code SHA-256", sha("\n".join(s for k, s in cells if k == "code").encode())[:16])

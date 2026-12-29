"""
Builds the Colab notebook exp5_run59_colab.ipynb (Exp #5, run 5.9: finding the hidden word by layer 15, and blocking its way to the last word). See "Exp5 - Run 5.9 preregistration.md".
The lens is NOT built again: results/run 5.8/lens/exp5-lens-average-f16.npy is uploaded to /content before the start.
Run it with:   python3 scripts/make_exp5_run59_notebook.py
"""
import base64
import gzip
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E = os.path.dirname(HERE)
rb = lambda *p: open(os.path.join(E, *p), "rb").read()
FILES = {"FACTS": rb("data", "exp5-run59-facts.json"), "OLDER": rb("data", "exp5-run59-older-facts.json"), "WORDS": rb("data", "exp5-run59-words.npz"), "ANALYZE": rb("scripts", "exp5_run59_analyze.py")}
sha = lambda b: hashlib.sha256(b).hexdigest()
PREREG = sha(rb("Exp5 - Run 5.9 preregistration.md"))
LENS_SHA = sha(rb("results", "run 5.8", "lens", "exp5-lens-average-f16.npy"))

MD = f"""# Experiment 5 · Run 5.9 · Finding the hidden word by layer 15, and blocking its way to the last word (OLMo-2-7B-Instruct)

**Preregistration:** `Exp5 - Run 5.9 preregistration.md` (SHA-256 `{PREREG[:16]}…`).

1. **Before the start:** upload `exp5-lens-average-f16.npy` (1.04 GB, the average J-lens of run 5.8) into `/content`.
2. **Reading:** the lens at every word of every prompt, layers 0 to 30. Facts, their twins, and the older facts.
3. **Blocking:** from layer 14 on, no word after the cue can look at the cue; the control block hides as many other words. The words that the model writes itself are readers, too.
4. **No result is printed here,** only the validity checks V1 and V3. The frozen analysis runs on the Mac.

**GPU:** an L4 is enough. **Results:** `/content/Exp5/run5.9`, one zip at the end. **When finished: Runtime → Disconnect and delete runtime.**"""

C1 = '''# 1 · Check the GPU, memory and libraries
import torch, importlib.metadata as md, psutil
from packaging.version import Version

assert torch.cuda.is_available(), "No GPU found: Runtime → Change runtime type → L4 GPU"
DEVICE = "cuda"
gpu = torch.cuda.get_device_name(0)
print(f"GPU: {gpu}, {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB | RAM: {psutil.virtual_memory().total / 1e9:.0f} GB")
tv = Version(md.version("transformers"))
print("transformers", tv, "| torch", torch.__version__, "(tested on the Mac with transformers 5.27)")
if tv < Version("5.0"):
    !pip -q install -U "transformers>=5.20,<6" accelerate
    raise SystemExit("transformers was upgraded: Runtime → Restart session, then run the notebook from the top.")'''

C2 = "# @title 2 · Embedded inputs (made on the Mac; do not edit) { display-mode: \"form\" }\nimport io, gzip, base64, hashlib, json, importlib.util, os\nimport numpy as np\n\nSHA = " + json.dumps({k: sha(v) for k, v in FILES.items()}) + "\nPREREG_SHA = \"" + PREREG + "\"\nLENS_SHA = \"" + LENS_SHA + "\"\n_raw = {\n" + "".join(
    f'    "{k}": gzip.decompress(base64.b64decode("{base64.b64encode(gzip.compress(v, 9, mtime=0)).decode()}")),\n' for k, v in FILES.items()) + '''}
for k_, v_ in _raw.items():
    assert hashlib.sha256(v_).hexdigest() == SHA[k_], f"the embedded file {k_} is damaged"
FACTS, OLDER = (json.loads(_raw[k_].decode())["items"] for k_ in ("FACTS", "OLDER"))
WORDS = dict(np.load(io.BytesIO(_raw["WORDS"])))
print(len(FACTS), "new facts with their twins |", len(OLDER), "older facts |", len(WORDS["forms"]), "words | rules and analysis", SHA["ANALYZE"][:16])'''

C3 = '''# 3 · Settings
import time, gc
MODEL_ID  = "allenai/OLMo-2-1124-7B-Instruct"
BASE      = os.environ.get("EXP5_BASE", "/content/Exp5")
RUN_DIR   = f"{BASE}/run5.9"
LENS_FILE = os.environ.get("EXP5_LENS", "/content/exp5-lens-average-f16.npy")
LIMIT     = int(os.environ.get("EXP5_ITEM_LIMIT", "0")) or None        # only for the test on the Mac
BATCH, N_WRITE, TOP, LOGIT_LAYERS = 16, 8, 40, 16
os.makedirs(RUN_DIR, exist_ok=True)
open(f"{RUN_DIR}/exp5_run59_analyze.py", "wb").write(_raw["ANALYZE"])
_sp = importlib.util.spec_from_file_location("an", f"{RUN_DIR}/exp5_run59_analyze.py")
an = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(an)      # the fixed rules: finder, rivals, control group
RULES = an.Rules(WORDS)
if LIMIT:
    FACTS, OLDER = FACTS[::max(1, len(FACTS) // LIMIT)][:LIMIT], OLDER[::max(1, len(OLDER) // LIMIT)][:LIMIT]
INFO = {"run": "run5.9", "model": MODEL_ID, "inputs_sha256": SHA, "prereg_sha256": PREREG_SHA, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
print("results go to", RUN_DIR)'''

C4 = '''# 4 · Load OLMo 2 7B Instruct. "eager" attention: the attention weights can be seen and blocked
from transformers import AutoTokenizer, AutoModelForCausalLM
t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map=DEVICE, attn_implementation="eager", **({"dtype": torch.bfloat16} if tv >= Version("4.56") else {"torch_dtype": torch.bfloat16}))
model.eval(); model.requires_grad_(False)
N_LAYERS, WIDTH, N_SRC = model.config.num_hidden_layers, model.config.hidden_size, 31
assert N_LAYERS == 32 and model.config._attn_implementation == "eager" and not model.config.tie_word_embeddings
BOS, PAD = tok.bos_token_id, tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
V = len(tok)                                                              # rows of the output matrix beyond this are padding, never ranked
assert V == len(WORDS["lut"])
GF, W_U = model.model.norm.weight.float(), model.lm_head.weight[:V].float()        # gain of the final norm; the word table
print(f"loaded in {time.time() - t0:.0f} s: {N_LAYERS} blocks x {WIDTH} numbers; {V} words")
INFO.update(gpu=gpu, transformers=str(tv), torch=torch.__version__)'''

C5 = '''# 5 · The average J-lens of run 5.8 (64 texts), uploaded and checked
if not os.path.exists(LENS_FILE):
    raise SystemExit(f"The lens is missing. Upload exp5-lens-average-f16.npy to {os.path.dirname(LENS_FILE)}, then run this cell again.")
if os.environ.get("EXP5_LENS_SHA") != "skip":
    h_ = hashlib.sha256()
    with open(LENS_FILE, "rb") as f_:
        while c_ := f_.read(1 << 24):
            h_.update(c_)
    if h_.hexdigest() != LENS_SHA:
        raise SystemExit(f"The lens file is not complete ({os.path.getsize(LENS_FILE) / 1e6:.0f} MB) or damaged. Wait for the end of the upload, then run this cell again.")
MU = torch.from_numpy(np.load(LENS_FILE)).to(DEVICE).float()                       # layers 0-30; every layer divided by its largest number (the order of the words does not change)
assert MU.shape == (N_SRC, WIDTH, WIDTH), MU.shape
def lin(y):                                                               # words: softmax(W_U norm(y)); the norm multiplies everything by one positive number, so the order is that of (y * gain) W_U
    return (y * GF) @ W_U.T
print("lens ready:", tuple(MU.shape))'''

C6 = '''# 6 · Prompts, batches, and the blocking tool
ITEMS = []
for kind_, src_ in ((0, FACTS), (2, OLDER), (1, FACTS)):                    # 0 = new fact, 2 = older fact, 1 = twin of a new fact
    for x in src_:
        p_, c_, a_ = (x["twin"], x["twin_cue_tokens"], [x["twin_target"]] + x["twin_also"]) if kind_ == 1 else (x["prompt"], x["cue_tokens"], [x["target"]] + x["also"])
        ids_ = tok.encode(p_.rstrip(" "), add_special_tokens=False)
        assert len(ids_) == (x["twin_n"] if kind_ == 1 else x["n"]) and c_[-1] < len(ids_) - 1, x["name"]
        ITEMS.append(dict(name=x["name"], kind=kind_, prompt=p_, ids=[BOS] + ids_, cue=[c + 1 for c in c_], answers=a_, h=RULES.at[an.plain(x["intermediates"][0])], x=x))
N_FACT = sum(x["kind"] != 1 for x in ITEMS)                                  # facts first, then the twins
def groups(rows):
    rows = sorted(rows, key=lambda n: (len(ITEMS[n]["ids"]), n))
    return [rows[a:a + BATCH] for a in range(0, len(rows), BATCH)]
FB, TB = groups(range(N_FACT)), groups(range(N_FACT, len(ITEMS)))              # fixed groups: the same sentences always run together, so the rounding is the same in every condition
H_TOK = [torch.tensor(RULES.tokens_of[x["h"]], device=DEVICE) for x in ITEMS]  # the hidden word = all tokens with its letters
def first_ids(words):                                                       # the first token of each accepted answer, with and without a space
    return sorted({e_[0] for w_ in words for v_ in (" " + w_, w_) for e_ in [tok.encode(v_, add_special_tokens=False)] if e_})
A_TOK = [torch.tensor(first_ids(x["answers"]), device=DEVICE) for x in ITEMS]

BLK = {"mask": None, "layers": (0, -1)}                                       # what is blocked now: mask[row, 1, reader, hidden word], and in which of the model's blocks
SEE = {"states": None, "att": None, "max": 0.0}                               # what is recorded now
PUSH = {"v": None}                                                          # the direction test (cell 10)
def att_pre(i):
    def hook(mod, args, kw):
        if BLK["mask"] is not None and BLK["layers"][0] <= i <= BLK["layers"][1]:
            a = kw["attention_mask"]
            assert a is not None and a.dim() == 4 and a.is_floating_point() and a.shape[-2:] == BLK["mask"].shape[-2:]
            kw["attention_mask"] = a.masked_fill(BLK["mask"], torch.finfo(a.dtype).min)
        return args, kw
    return hook
def att_post(i):
    def hook(mod, args, out):
        if SEE["att"] is not None:
            SEE["att"](i, out[1])
    return hook
def state_hook(i):                                                          # h_i = output of block i - 1
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        if PUSH["v"] is not None and 8 <= i <= 21:                          # at the cue, one direction is set to its usual size
            v, mu, m = PUSH["v"][:, i - 8].float(), PUSH["mu"][:, i - 8], PUSH["mask"]
            s = (h.float() * v[:, None]).sum(-1)
            h = torch.where(m[..., None], (h.float() + ((mu[:, None] - s)[..., None] * v[:, None])).to(h.dtype), h)
            out = (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        if SEE["states"] is not None:
            SEE["states"](i, h)
        return out
    return hook
for i_, l_ in enumerate(model.model.layers):
    l_.self_attn.register_forward_pre_hook(att_pre(i_), with_kwargs=True)
    l_.self_attn.register_forward_hook(att_post(i_))
    if i_ + 1 < N_SRC:
        l_.register_forward_hook(state_hook(i_ + 1))

def forward(rows, seqs, hide=None, readers="all", layers=(0, -1), states=None, att=None):
    """one pass. hide = per row the token numbers (with the start mark = 0) that are hidden, or None; readers: all words after the cue, or only the last word of the prompt"""
    tm = max(len(s) for s in seqs)
    ids = torch.tensor([[PAD] * (tm - len(s)) + s for s in seqs], device=DEVICE)
    mask = torch.tensor([[0] * (tm - len(s)) + [1] * len(s) for s in seqs], device=DEVICE)
    if hide is not None:                                                    # also with nothing to hide: then the tool runs with an empty mask (V3)
        B = torch.zeros(len(rows), 1, tm, tm, dtype=torch.bool)
        for r, (n, s) in enumerate(zip(rows, seqs)):
            if hide[r]:
                o = tm - len(s)
                q = [o + len(ITEMS[n]["ids"]) - 1] if readers == "last" else list(range(o + ITEMS[n]["cue"][-1] + 1, tm))
                B[r, 0, torch.tensor(q)[:, None], torch.tensor([o + g for g in hide[r]])[None]] = True
        BLK.update(mask=B.to(DEVICE), layers=layers)
    SEE.update(states=states, att=att)
    try:
        with torch.no_grad():
            if states is not None:
                states(0, model.model.embed_tokens(ids))
            return model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=1).logits[:, -1, :V].float()
    finally:
        BLK["mask"] = None
        SEE.update(states=None, att=None)

def write(rows, first_logits, hide=None, layers=(0, -1)):
    """the model's next 8 tokens, always the most likely one; the block goes on for the written words"""
    seqs, new, lg = [list(ITEMS[n]["ids"]) for n in rows], [[] for _ in rows], first_logits
    for k in range(N_WRITE):
        for s, w, t in zip(seqs, new, lg.argmax(-1).tolist()):
            s.append(t); w.append(t)
        if k < N_WRITE - 1:
            lg = forward(rows, seqs, hide, "all", layers)
    return [tok.decode(w) for w in new]

def place_of(S, toks):
    """place of a word (its best token) in every list: S = lists x words"""
    return (S > S[:, toks].amax(-1, keepdim=True)).sum(-1) + 1
print(f"{len(ITEMS)} prompts in {len(FB)} + {len(TB)} groups; {sum(len(x['ids']) - 1 for x in ITEMS)} words of prompts")'''

C7 = '''# 7 · V3: does the blocking tool do what it should? (12 groups of facts, the cue block)
ok_, big_, before_ = True, 0.0, True
for rows in FB[::max(1, len(FB) // 12)][:12]:
    seqs, store = [ITEMS[n]["ids"] for n in rows], {}
    keep = lambda d: (lambda i, h: d.__setitem__(i, h.clone()))
    a_, b_, c_ = {}, {}, {}
    la = forward(rows, seqs, states=keep(a_))
    lb = forward(rows, seqs, hide=[[] for _ in rows], layers=(14, 31), states=keep(b_))
    ok_ &= bool(torch.equal(la, lb)) and all(torch.equal(a_[i], b_[i]) for i in a_)
    hide = [ITEMS[n]["cue"] for n in rows]
    tm = max(len(s) for s in seqs)
    def look(i, w, seqs=seqs):
        global big_
        if i >= 14:
            t_ = w.shape[-1]
            for r, n in enumerate(rows):
                o = t_ - len(seqs[r]); c = [o + g for g in hide[r]]
                big_ = max(big_, float(w[r][:, c[-1] + 1:][:, :, c].max()))
    forward(rows, seqs, hide, "all", (14, 31), states=keep(c_), att=look)
    for r, n in enumerate(rows):
        o = tm - len(seqs[r]); e = o + ITEMS[n]["cue"][-1] + 1                    # from the start mark on (the filler in front of short sentences is never looked at)
        before_ &= all(torch.equal(a_[i][r, o:e], c_[i][r, o:e]) for i in a_) and all(torch.equal(a_[i][r], c_[i][r]) for i in range(15))
    longer = [list(s) + [int(t)] * 3 for s, t in zip(seqs, la.argmax(-1))]         # three written words more: they cannot look at the cue either
    forward(rows, longer, hide, "all", (14, 31), att=lambda i, w: look(i, w, longer))
CHECKS = {"V3_identical_without_block": ok_, "V3_largest_blocked_weight": big_, "V3_words_before_unchanged": before_}
print(CHECKS)
if not (ok_ and big_ == 0 and before_):
    raise SystemExit("V3 FAILED: the blocking tool does not work as planned. Stop here (plan, section 11).")'''

C8 = '''# 8 · The lens at every word of every prompt, no block (one reading for all tests); attention of the later words; the model's answers
t1 = time.time()
OFF = np.cumsum([0] + [len(x["ids"]) - 1 for x in ITEMS])                       # the start mark is left out
H = torch.empty(int(OFF[-1]), N_SRC, WIDTH, dtype=model.dtype)
ATT, ANSWER, P0 = [None] * len(ITEMS), [""] * len(ITEMS), np.zeros(len(ITEMS), np.float32)
for rows in FB + TB:
    seqs = [ITEMS[n]["ids"] for n in rows]
    tm = max(len(s) for s in seqs)
    acc = torch.zeros(len(rows), tm, device=DEVICE)
    def look(i, w):
        if i >= an.BLOCK_FROM:
            m = w.float().mean(1)                                               # mean over the heads: rows x readers x looked-at words
            for r, n in enumerate(rows):
                acc[r] += m[r, tm - len(seqs[r]) + ITEMS[n]["cue"][-1] + 1:].sum(0) / (N_LAYERS - an.BLOCK_FROM)
    def keep(i, h):
        x_ = h.detach().cpu()
        for r, n in enumerate(rows):
            H[OFF[n]:OFF[n + 1], i] = x_[r, tm - len(seqs[r]) + 1:]
    lg = forward(rows, seqs, states=keep, att=look)
    pr = lg.softmax(-1)
    for r, (n, w) in enumerate(zip(rows, write(rows, lg))):
        ATT[n], ANSWER[n], P0[n] = acc[r, tm - len(seqs[r]) + 1:].cpu().numpy().astype(np.float64), w, float(pr[r, A_TOK[n]].sum())
OK = [an.is_right(ANSWER[n], x["answers"]) for n, x in enumerate(ITEMS)]
T_ = int(OFF[-1])
LISTS, LISTG, HPLACE = np.zeros((T_, N_SRC, TOP), np.int32), np.zeros((T_, LOGIT_LAYERS, TOP), np.int32), np.zeros((T_, N_SRC), np.int32)
own_ = np.repeat(np.arange(len(ITEMS)), np.diff(OFF))
for l in range(N_SRC):
    for a in range(0, T_, 512):
        h = H[a:a + 512, l].to(DEVICE).float()
        S = lin(h @ MU[l].T)
        LISTS[a:a + 512, l] = S.topk(TOP, -1).indices.cpu().numpy()
        for n in np.unique(own_[a:a + 512]):
            q = np.flatnonzero(own_[a:a + 512] == n)
            HPLACE[a + q, l] = place_of(S[int(q[0]):int(q[-1]) + 1], H_TOK[n]).cpu().numpy()
        if l < LOGIT_LAYERS:
            LISTG[a:a + 512, l] = lin(h).topk(TOP, -1).indices.cpu().numpy()
# the trace at the last word, layer 15: in how many older facts with the same last word does the same word stand further back?
last_ = OFF[1:] - 1
S = lin(H[torch.from_numpy(last_), 15].to(DEVICE).float() @ MU[15].T)
PL = torch.empty(len(ITEMS), V, dtype=torch.int32, device=DEVICE)
for a in range(0, len(ITEMS), 64):
    o_ = S[a:a + 64].argsort(-1, descending=True)
    PL[a:a + 64].scatter_(1, o_, torch.arange(1, V + 1, device=DEVICE, dtype=torch.int32).expand_as(o_))
LAST15 = np.zeros((len(ITEMS), 2), np.int64)
for n, x in enumerate(ITEMS):
    ref = [m for m, y in enumerate(ITEMS) if y["kind"] == 2 and m != n and y["ids"][-1] == x["ids"][-1]]
    LAST15[n, 0] = int(PL[n, H_TOK[n]].min())
    if len(ref) >= 2:
        sh = (PL[ref] > PL[n]).float().mean(0)
        LAST15[n, 1] = min(int(((sh > sh[t]) | ((sh == sh[t]) & (PL[n] < PL[n, t]))).sum()) + 1 for t in H_TOK[n].tolist())
del S, PL
# V1: the same model and lens as in run 5.8
at_ = {x["name"]: n for n, x in enumerate(ITEMS) if x["kind"] == 2}
v1 = [(at_[str(k)], q) for q, k in enumerate(WORDS["v1_names"]) if str(k) in at_]
same = [len(set(LISTS[last_[n], l, :25].tolist()) & set(WORDS["v1_top25"][q, l].tolist())) / 25 for n, q in v1 for l in range(N_SRC)]
CHECKS.update(V1_same_top25=float(np.mean(same)) if same else 0.0, V1_n=len(v1), V2_expected=[float(v) for v in WORDS["v2_expected"]])
np.savez_compressed(f"{RUN_DIR}/exp5-run5.9-reading.npz", name=np.array([x["name"] for x in ITEMS]), kind=np.array([x["kind"] for x in ITEMS], np.int8), offsets=OFF, token_ids=np.concatenate([x["ids"][1:] for x in ITEMS]).astype(np.int32),
                    top_lens=LISTS, top_logit=LISTG, hid_place=HPLACE, answer=np.array(ANSWER), answer_ok=np.array(OK, np.int8), p_right=P0, last15=LAST15, att=np.concatenate(ATT).astype(np.float32))
print(f"read in {(time.time() - t1) / 60:.1f} min; V1: the top-25 lists of {len(v1)} older facts agree with run 5.8 in {100 * CHECKS['V1_same_top25']:.2f}% of the words")
if CHECKS["V1_same_top25"] < 0.97 and os.environ.get("EXP5_LENS_SHA") != "skip":
    raise SystemExit("V1 FAILED: the model or the lens is not the one of run 5.8. Stop here (plan, section 11).")'''

C9 = '''# 9 · The blocks. The same groups of sentences as in cell 8, so everything that is not blocked is bit for bit the same
t1 = time.time()
CTRL = [an.control_group(ATT[n], [c - 1 for c in ITEMS[n]["cue"]], n) for n in range(N_FACT)]             # by rule; None = too few other words before the end of the cue
FIRST = [RULES.first(RULES.score(LISTS[OFF[n]:OFF[n + 1]], ITEMS[n]["prompt"])) for n in range(N_FACT)]       # the finder's first 10 words
W_TOK = [[torch.tensor(RULES.tokens_of[k], device=DEVICE) for k in f] for f in FIRST]
GROUP = {"cue": [ITEMS[n]["cue"] for n in range(N_FACT)], "control": [[g + 1 for g in c] if c else [] for c in CTRL], "start": [[0, 1, 2, 3] if ITEMS[n]["cue"][0] > 3 else [] for n in range(N_FACT)]}
f_ = an.BLOCK_FROM
COND = [("none", None, (0, -1), "all"), (f"cue {f_}-31 all", "cue", (f_, 31), "all"), (f"control {f_}-31 all", "control", (f_, 31), "all"), ("cue 0-31 all", "cue", (0, 31), "all"), (f"start {f_}-31 all", "start", (f_, 31), "all")]
N_ANS = len(COND)                                                          # these are also written out (8 tokens)
COND += [(f"{g} {a}-{z} {rd}", g, (a, z), rd) for a, z in an.WINDOWS for g in ("cue", "control") for rd in ("all", "last")]
HID = np.zeros((N_FACT, len(COND), N_SRC), np.int32); RIV = np.full((N_FACT, 3, N_SRC, 10), an.NEVER, np.int32)
PR = np.zeros((N_FACT, len(COND)), np.float32); ANS = np.full((N_FACT, N_ANS), "", dtype=object); LOG0 = 0
for rows in FB:
    seqs = [ITEMS[n]["ids"] for n in rows]
    for c, (name, g, lay, rd) in enumerate(COND):
        st = {}
        hide = None if g is None else [GROUP[g][n] for n in rows]
        lg = forward(rows, seqs, hide, rd, lay, states=lambda i, h: st.__setitem__(i, h[:, -1].float()))
        p = lg.softmax(-1)
        S = lin(torch.einsum("lbd,lkd->lbk", torch.stack([st[i] for i in range(N_SRC)]), MU))                 # layers x rows x words
        for r, n in enumerate(rows):
            HID[n, c] = place_of(S[:, r], H_TOK[n]).cpu().numpy()
            PR[n, c] = float(p[r, A_TOK[n]].sum())
            if c < 3:
                for k, t in enumerate(W_TOK[n]):
                    RIV[n, c, :, k] = place_of(S[:, r], t).cpu().numpy()
        if c < N_ANS:
            for n, w in zip(rows, write(rows, lg, hide, lay)):
                ANS[n, c] = w
CHECKS["none_is_the_reading"] = float(np.mean((HID[:, 0] <= 10) == (HPLACE[last_[:N_FACT]] <= 10)))
CHECKS["none_same_answers"] = float(np.mean([ANS[n, 0] == ANSWER[n] for n in range(N_FACT)]))
print(f"{len(COND)} conditions x {N_FACT} facts in {(time.time() - t1) / 60:.1f} min; without a block, the top 10 is the reading's in {100 * CHECKS['none_is_the_reading']:.2f}% and the answers in {100 * CHECKS['none_same_answers']:.1f}%")'''

C10 = '''# 10 · Exploratory: at the cue, only ONE direction is set to its usual size (layers 8-21): the hidden word's, or that of another word that is equally far forward there
t1 = time.time()
cue_rows = np.concatenate([OFF[n] + np.array(ITEMS[n]["cue"]) - 1 for n in range(N_FACT)])
MEAN = torch.stack([H[torch.from_numpy(cue_rows), i].to(DEVICE).float().mean(0) for i in range(8, 22)])            # the usual state at a cue word, layers 8-21
DIR_T, DIR_OK = np.zeros((N_FACT, 2), np.int64), np.zeros(N_FACT, np.int8)
for n in range(N_FACT):
    m = LISTS[OFF[n] + np.array(ITEMS[n]["cue"]) - 1][:, 8:22]                                                # cue words x layers x first 40
    k = RULES.lut[m]; pl = np.broadcast_to(np.arange(1, TOP + 1), k.shape)
    ban = {an.plain(q)[:4] for q in __import__("re").findall(r"[A-Za-z]+", ITEMS[n]["prompt"])}
    best = {}
    for w, p, t in zip(k.ravel(), pl.ravel(), m.ravel()):
        if w >= 0 and (w not in best or p < best[w][0]):
            best[w] = (int(p), int(t))
    h = ITEMS[n]["h"]
    other = [(abs(best[w][0] - best[h][0]), best[w][0], w) for w in best if w != h and RULES.whole[w] and RULES.forms[w][:4] not in ban] if h in best else []
    if other:
        DIR_T[n], DIR_OK[n] = (best[h][1], best[min(other)[2]][1]), 1
DIR_H, DIR_P = np.full((N_FACT, 2, N_SRC), an.NEVER, np.int32), np.zeros((N_FACT, 2), np.float32)
for rows in FB:
    if not DIR_OK[rows].any():
        continue
    seqs = [ITEMS[n]["ids"] for n in rows]
    tm = max(len(s) for s in seqs)
    M = torch.zeros(len(rows), tm, dtype=torch.bool)
    for r, n in enumerate(rows):
        if DIR_OK[n]:
            M[r, [tm - len(seqs[r]) + c for c in ITEMS[n]["cue"]]] = True
    for w in (0, 1):
        v = torch.einsum("bk,lkd->bld", W_U[torch.from_numpy(DIR_T[rows, w]).to(DEVICE)] * GF, MU[8:22])          # the word's J-lens vector in every layer
        v = v / v.norm(dim=-1, keepdim=True)
        PUSH.update(v=v, mu=(v * MEAN[None]).sum(-1), mask=M.to(DEVICE))
        st = {}
        try:
            lg = forward(rows, seqs, states=lambda i, h: st.__setitem__(i, h[:, -1].float()))
        finally:
            PUSH["v"] = None
        S, p = lin(torch.einsum("lbd,lkd->lbk", torch.stack([st[i] for i in range(N_SRC)]), MU)), lg.softmax(-1)
        for r, n in enumerate(rows):
            if DIR_OK[n]:
                DIR_H[n, w], DIR_P[n, w] = place_of(S[:, r], H_TOK[n]).cpu().numpy(), float(p[r, A_TOK[n]].sum())
print(f"direction test on {int(DIR_OK.sum())} facts in {(time.time() - t1) / 60:.1f} min")'''

C11 = '''# 11 · Save. No result is printed
cat = lambda n, g: float(ATT[n][[c - 1 for c in g]].sum()) if g else 0.0
np.savez_compressed(f"{RUN_DIR}/exp5-run5.9-blocks.npz", name=np.array([ITEMS[n]["name"] for n in range(N_FACT)]), cond=np.array([c[0] for c in COND]), answer_cond=np.array([c[0] for c in COND[:N_ANS]]),
                    room=np.array([c is not None for c in CTRL]), control=np.array([json.dumps(c) for c in CTRL]), att=np.array([[cat(n, GROUP["cue"][n]), cat(n, GROUP["control"][n])] for n in range(N_FACT)]),
                    hid=HID, riv=RIV, riv_word=np.array([json.dumps([RULES.forms[k] for k in f]) for f in FIRST]), p_right=PR, answer=ANS.astype(str),
                    dir_ok=DIR_OK, dir_hid=DIR_H, dir_p=DIR_P, dir_word=np.array([[tok.decode([int(t)]) for t in q] for q in DIR_T]))
CHECKS["n_items"] = len(ITEMS)
json.dump(CHECKS, open(f"{RUN_DIR}/exp5-run5.9-checks.json", "w"), indent=1)
INFO.update(finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"), gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1), checks=CHECKS)
json.dump(INFO, open(f"{RUN_DIR}/exp5-run5.9-info.json", "w"), indent=1)
print("saved:", sorted(os.listdir(RUN_DIR))); print(CHECKS)'''

C12 = '''# 12 · One zip with the results, and its download
import zipfile
names_ = sorted(n_ for n_ in os.listdir(RUN_DIR) if n_.endswith((".json", ".npz", ".py")))
zpath = f"{RUN_DIR}/exp5-run5.9-all.zip"
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    for n_ in names_:
        z.write(f"{RUN_DIR}/{n_}", n_)
print(f"saved {zpath} ({os.path.getsize(zpath) / 1e6:.0f} MB)")
print("zip SHA-256", hashlib.sha256(open(zpath, "rb").read()).hexdigest())
try:
    from google.colab import files
    files.download(zpath)
except ImportError:
    pass
print("ALL DONE. When the download has finished: Runtime → Disconnect and delete runtime.")'''

cells = [("markdown", MD)] + [("code", c) for c in (C1, C2, C3, C4, C5, C6, C7, C8, C9, C10, C11, C12)]
nb = {"cells": [dict(cell_type=k, metadata={}, source=s.splitlines(keepends=True), **({} if k == "markdown" else dict(outputs=[], execution_count=None))) for k, s in cells],
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(E, "exp5_run59_colab.ipynb")
json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
print(f"{out}: {len(cells)} cells, {os.path.getsize(out) / 1e6:.1f} MB; code cells SHA-256 {sha(chr(10).join(s for k, s in cells if k == 'code').encode())[:16]}")

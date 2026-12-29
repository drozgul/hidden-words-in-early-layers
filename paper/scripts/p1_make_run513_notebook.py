"""
Paper 1, run 5.13 (region search): writes p1_run513_colab.ipynb. The notebook reads the first and the second prompt of all 677 facts with OLMo-2 7B and 13B and saves, for every token and every layer, the exact place of all hidden words and one-word answers of the topic in the list of the J-lens (100,278 tokens). Base: the notebook of run 5.12 (loading of the model, lens files from the Google Drive).
Run it with:  <python> -I scripts/p1_make_run513_notebook.py "<plan file>"
"""
import base64, gzip, hashlib, json, os, re, sys
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PLAN = os.path.join(P1, sys.argv[1]); sha = lambda b: hashlib.sha256(b).hexdigest(); plan_sha = sha(open(PLAN, "rb").read())
IT = json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]; z = np.load(os.path.join(P1, "results", "run 5.10", "13B", "p1-run510-13B.npz")); F = [str(f) for f in z["forms"]]; num = {f: i for i, f in enumerate(F)}; lut = np.load(os.path.join(os.path.dirname(P1), "Exp #5 - J-lens tool", "data", "exp5-run59-words.npz"))["lut"]; ids, off, row = z["token_ids"], z["offsets"], {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; plain = lambda s: re.sub(r"[^a-z]", "", s.lower())
one = lambda x, c: sorted({num[str(q).strip().lower()] for q in x["answers"][c] if re.fullmatch(r"[A-Za-z]+", str(q).strip()) and str(q).strip().lower() in num}); fam = {}
for x in IT:
    for c in (0, 1): fam.setdefault((x["family"], c), set()).update([num[plain(x["hidden"])], *one(x, c)])
words = sorted(set().union(*fam.values())); at = {w: i for i, w in enumerate(words)}; P = []
for x in IT:
    for c in (0, 1): i = row[x["name"], c]; t = [int(k) for k in ids[off[i]:off[i + 1]]]; assert len(t) == x["n"][c] and max(x["cue_tokens"][c]) < len(t); P.append(dict(n=x["name"], c=c, ids=t, cue=x["cue_tokens"][c], w=[at[k] for k in sorted(fam[x["family"], c])], h=at[num[plain(x["hidden"])]], a=[at[k] for k in one(x, c)]))
D = dict(prompts=P, words=[F[w] for w in words], tokens=[[int(t) for t in np.flatnonzero(lut == w)] for w in words]); assert all(D["tokens"]) and len(lut) == 100278; raw = json.dumps(D, separators=(",", ":")).encode(); npairs = sum(len(p["ids"]) * len(p["w"]) for p in P); print(len(P), "prompts,", sum(len(p["ids"]) for p in P), "tokens,", len(words), "words,", npairs, "pairs of token and word; 13B about", round(npairs * 39 * 4 / 1e6), "MB")
old = json.load(open(os.path.join(P1, "p1_run512_colab (Drive).ipynb"), encoding="utf8")); C = ["".join(c["source"]) for c in old["cells"]]; LENS = re.search(r"^LENS = .*$", C[2], re.M).group(0); f3 = C[3]; wait_for = f3[f3.index("def wait_for("):f3.index("def exkurt(")]; states = f3[f3.index("def states("):f3.index("def measure(")]
cells = [("markdown", f"""# Paper 1 · Run 5.13 · How wide must the search be? (region search, OLMo-2 7B and 13B)

**Plan:** `{os.path.basename(PLAN)}` (SHA-256 `{plan_sha[:16]}…`).

1. Runtime → Change runtime type → **A100**. 2. Runtime → **Run all**. 3. Allow the access to the Google Drive (the two lens files are in the folder New).
4. At the end one zip file is downloaded. Then **Runtime → Disconnect and delete runtime**."""), ("code", C[1]), ("code", f"""# @title 2 · Embedded inputs (made on the Mac; do not edit) {{ display-mode: "form" }}
import io, gzip, base64, hashlib, json, os, time, gc, zipfile
import numpy as np
INPUT_SHA = "{sha(raw)}"; PLAN_SHA = "{plan_sha}"
{LENS}
_raw = gzip.decompress(base64.b64decode("{base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()}"))
assert hashlib.sha256(_raw).hexdigest() == INPUT_SHA, "the embedded inputs are damaged"
D = json.loads(_raw.decode()); PROMPTS, WORDS, WTOK = D["prompts"], D["words"], D["tokens"]; print(len(PROMPTS), "prompts |", len(WORDS), "words")"""),
("code", f"""# 3 · Settings and tools
from transformers import AutoTokenizer, AutoModelForCausalLM
BASE = os.environ.get("P1_BASE", "/content/P1"); RUN_DIR = f"{{BASE}}/run5.13"; TEST = "P1_BASE" in os.environ; LIMIT = int(os.environ.get("P1_LIMIT", "0")) or None; AT, TOP, CH = (1, 10, 40, 100, 1000), 100, 256
os.makedirs(RUN_DIR, exist_ok=True); P_USE = PROMPTS[:LIMIT]; INFO = {{"run": "5.13", "inputs_sha256": INPUT_SHA, "plan_sha256": PLAN_SHA, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "models": {{}}}}

{wait_for}{states}def measure(size):
    name, digest, nbytes = LENS[size]; path = os.environ.get("P1_LENS_" + size, "/content/" + name); t0 = time.time(); mid = f"allenai/OLMo-2-1124-{{size}}-Instruct"; tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, device_map=DEVICE, dtype=torch.bfloat16); model.eval(); model.requires_grad_(False)
    N, d, V = model.config.num_hidden_layers, model.config.hidden_size, len(tok); assert N == {{"7B": 32, "13B": 40}}[size] and not model.config.tie_word_embeddings and V == 100278 and tok.convert_tokens_to_ids("<|endoftext|>") == 100257; GF = model.model.norm.weight.float(); W_U = model.lm_head.weight[:V].float(); eps = float(getattr(model.model.norm, "variance_epsilon", 1e-6))
    norm = lambda y: y / torch.sqrt(y.pow(2).mean(-1, keepdim=True) + eps) * GF; print(f"{{size}}: loaded in {{time.time() - t0:.0f}} s, {{N}} blocks x {{d}}, {{V}} tokens", flush=True); wait_for(path, nbytes if not TEST else 1, digest); J = np.load(path, mmap_mode="r"); assert J.shape == (N - 1, d, d), J.shape
    # 1. the states of all prompts (start mark + prompt), without the start mark: tokens x layers 0 ... N-2 x width
    off = np.cumsum([0] + [len(p["ids"]) for p in P_USE]); T = int(off[-1]); H = torch.zeros((T, N - 1, d), dtype=W_U.dtype if TEST else torch.bfloat16); t1 = time.time()
    for i, p in enumerate(P_USE):
        st, _ = states(model, torch.tensor([[100257] + p["ids"]], device=DEVICE)); H[off[i]:off[i + 1]] = torch.stack([st[l][1:] for l in range(N - 1)], 1).to(H.dtype).cpu()
        if i % 200 == 0: print(f"  prompt {{i}} of {{len(P_USE)}}, {{time.time() - t1:.0f}} s", flush=True)
    # 2. which word is looked up at which token: the hidden words and one-word answers of the topic
    pt = np.concatenate([np.repeat(np.arange(off[i], off[i + 1]), len(p["w"])) for i, p in enumerate(P_USE)]); pw = np.concatenate([np.tile(p["w"], len(p["ids"])) for p in P_USE]); order = np.argsort(pt, kind="stable"); assert (order == np.arange(len(pt))).all(); cut = np.searchsorted(pt, np.arange(0, T + CH, CH)); ptc, pwc = torch.from_numpy(pt).to(DEVICE), torch.from_numpy(pw).to(DEVICE)
    m_ = max(map(len, WTOK)); WT = torch.tensor([w + [w[0]] * (m_ - len(w)) for w in WTOK], device=DEVICE); rows = np.array(sorted({{int(off[i]) + t for i, p in enumerate(P_USE) for t in [*p["cue"], len(p["ids"]) - 1]}})); isrow = np.zeros(T, bool); isrow[rows] = True; where = np.cumsum(isrow) - 1
    place = np.zeros((N - 1, len(pt)), np.uint32); own = np.zeros((N - 1, T, 2), np.float32); stat = np.zeros((N - 1, T, 2 + len(AT)), np.float32); first = np.zeros((N - 1, len(rows), TOP), np.int32); hid = torch.tensor(np.repeat([p["h"] for p in P_USE], np.diff(off)), device=DEVICE); an1 = torch.tensor(np.repeat([p["a"][0] if p["a"] else -1 for p in P_USE], np.diff(off)), device=DEVICE); t1 = time.time()
    # 3. the J-lens list of every token in every layer: place = 1 + number of tokens with a higher value than the best token of the word (as in run 5.10)
    with torch.no_grad():
        for l in range(N - 1):
            M = torch.from_numpy(np.array(J[l])).to(DEVICE).float()
            for k, a in enumerate(range(0, T, CH)):
                b = min(a + CH, T); S = norm(H[a:b, l].to(DEVICE).float() @ M.T) @ W_U.T; up = S.sort(-1).values; best = S[:, WT].amax(-1); pl = V - torch.searchsorted(up, best.contiguous(), right=True) + 1; q = slice(int(cut[k]), int(cut[k + 1])); place[l, q] = pl[ptc[q] - a, pwc[q]].cpu().numpy(); r = torch.arange(b - a, device=DEVICE)
                own[l, a:b, 0] = best[r, hid[a:b]].cpu().numpy(); own[l, a:b, 1] = torch.where(an1[a:b] >= 0, best[r, an1[a:b].clamp(min=0)], torch.nan).cpu().numpy(); stat[l, a:b] = torch.cat([S.mean(-1, keepdim=True), S.std(-1, keepdim=True), up[:, [V - x for x in AT]]], -1).cpu().numpy()
                g = np.flatnonzero(isrow[a:b])
                if len(g): first[l, where[a + g]] = S[torch.from_numpy(g).to(DEVICE)].topk(TOP).indices.cpu().numpy()
            if l % 5 == 0 or l == N - 2: print(f"  layer {{l}} of {{N - 2}}, {{time.time() - t1:.0f}} s", flush=True)
    np.savez_compressed(f"{{RUN_DIR}}/p1-run513-{{size}}.npz", name=np.array([p["n"] for p in P_USE]), cond=np.array([p["c"] for p in P_USE], np.int8), offsets=off, token_ids=np.concatenate([p["ids"] for p in P_USE]).astype(np.int32), words=np.array(WORDS), pair_token=pt.astype(np.uint32), pair_word=pw.astype(np.uint16), place=place, own_value=own.astype(np.float16), stats=stat.astype(np.float16), stats_names=np.array(["mean", "sd"] + [f"value at place {{x}}" for x in AT]), first_rows=rows, first_tokens=first)
    INFO["models"][size] = dict(tokens=T, pairs=len(pt), seconds=round(time.time() - t0), gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if DEVICE == "cuda" else 0); print(size, "done:", INFO["models"][size], flush=True); del model, H, W_U; gc.collect()
    if DEVICE == "cuda": torch.cuda.empty_cache()
"""), ("code", C[4]), ("code", '# 4 · The 7B model\nmeasure("7B")'), ("code", '# 5 · The 13B model\nmeasure("13B")'), ("code", C[7].replace("run512", "run513").replace("RUN 5.12", "RUN 5.13"))]
nb = dict(nbformat=4, nbformat_minor=5, metadata=dict(accelerator="GPU", colab=dict(gpuType="A100", provenance=[]), kernelspec=dict(name="python3", display_name="Python 3")), cells=[dict(cell_type=t, id=f"run513-{i}", metadata={}, source=s.splitlines(True), **({} if t == "markdown" else dict(execution_count=None, outputs=[]))) for i, (t, s) in enumerate(cells)])
for t, s in cells:
    if t == "code": compile("\n".join("pass" if q.lstrip().startswith("!") else q for q in s.replace("    !pip", "    pass #").split("\n")), "cell", "exec")
assert "5.12" not in cells[-1][1]; out = os.path.join(P1, "p1_run513_colab.ipynb"); json.dump(nb, open(out, "w", encoding="utf8"), indent=1, ensure_ascii=False); print(os.path.basename(out), f"{os.path.getsize(out) / 1e6:.2f} MB | inputs {sha(raw)[:16]} | plan {plan_sha[:16]}")

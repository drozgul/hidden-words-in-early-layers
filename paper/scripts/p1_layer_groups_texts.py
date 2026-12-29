"""
Paper 1, run 5.12 (layer groups: sensory, workspace, motor), inputs: 200 new web texts (C4 validation file 0, documents from number 30,000 on; the lens texts, the token counts and the field texts of earlier runs came from documents before 20,000 or are left out by number), each start mark + first 127 tokens, and the 677 first prompts of both experiments with the places of the name.
Writes data/p1-run512-texts.npz and data/p1-run512-prompts.json.      Run it with:  <python> -I scripts/p1_layer_groups_texts.py
"""
import gzip, hashlib, json, os
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); STUD = os.path.dirname(P1); E = os.path.join(STUD, "Exp #5 - J-lens tool"); tk = Tokenizer.from_file(os.path.join(STUD, "OLMo-2-7B tokenizer", "tokenizer.json")); BOS = 100257; START, WANT, LEN = 30000, 200, 128
F = np.load(os.path.join(E, "data", "exp5-field-corpus.npz")); used = {tuple(r[1:33].tolist()) for k in F.files if F[k].ndim == 2 and F[k].shape[1] == LEN for r in F[k]}; L = np.load(os.path.join(E, "data", "exp5-lens-corpus.npz")); used |= {tuple(r[1:33].tolist()) for k in L.files if L[k].ndim == 2 and L[k].shape[1] == LEN for r in L[k]}
ids, docs, skipped = [], [], 0
with gzip.open(os.path.join(E, "data", "raw-c4", "en", "c4-validation.00000-of-00008.json.gz"), "rt", encoding="utf8") as f:
    for n, line in enumerate(f):
        if n < START: continue
        t = tk.encode(json.loads(line)["text"], add_special_tokens=False).ids[:LEN - 1]
        if len(t) < LEN - 1: continue
        if tuple(t[:32]) in used: skipped += 1; continue
        ids.append([BOS] + t); docs.append(n)
        if len(ids) == WANT: break
ids = np.array(ids, np.int32); assert ids.shape == (WANT, LEN); np.savez_compressed(os.path.join(P1, "data", "p1-run512-texts.npz"), ids=ids, doc=np.array(docs)); print("texts:", ids.shape, "documents", docs[0], "to", docs[-1], "| left out because used before:", skipped, "| first words:", [tk.decode(r[1:9].tolist()) for r in ids[:3]])
X = json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]; out = []
for x in X: t = tk.encode(x["sentences"][0].rstrip(" "), add_special_tokens=False).ids; assert len(t) == x["n"][0]; out.append(dict(name=x["name"], topic=x["family"], set=x["set"], ids=[BOS] + t, cue=[k + 1 for k in x["cue_tokens"][0]]))
p = os.path.join(P1, "data", "p1-run512-prompts.json"); json.dump(out, open(p, "w", encoding="utf8"), ensure_ascii=False, separators=(",", ":")); print("prompts:", len(out), "| tokens:", sum(len(x["ids"]) for x in out)); [print(os.path.basename(q), hashlib.sha256(open(q, "rb").read()).hexdigest()[:16], os.path.getsize(q)) for q in (os.path.join(P1, "data", "p1-run512-texts.npz"), p)]

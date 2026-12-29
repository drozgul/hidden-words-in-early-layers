"""
Exp #5: prepares the text inputs from one public file of ordinary web text (C4, English, validation shard 0 of 8,
allenai/c4 on Hugging Face). The reference code says only "generic web-text corpus"; C4 is part of OLMo-2's training mix.

Writes into data/:
  exp5-lens-corpus.npz          64 sequences x 128 tokens: start-of-text token + the first 127 tokens of the first
                                64 documents (in file order) that have at least 127 tokens.
                                Sequences 0-31 build the lens, 32-63 are held out (workspace band, lens quality).
  exp5-baseline-token-counts.npz  token counts of the next documents, until 1,000,000 tokens: they define the
                                "average word + jitter" baseline b ~ N(mu, Sigma) of input embeddings (deck A1).
  exp5-word-freq.csv            whole-word, case-insensitive counts of every list word in the whole shard
                                (the log-frequency covariate of T5.3).
  exp5-corpus-report.txt        what was done, with SHA-256 of the shard and of each output.

Run it with:   <python> -I scripts/exp5_prepare_corpus.py <empty folder for the download>
"""
import csv
import gzip
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter

import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
EXP5 = os.path.dirname(HERE)
DATA = os.path.join(EXP5, "data")
RAW_DIR = sys.argv[1]
MODEL_ID = "allenai/OLMo-2-1124-7B-Instruct"
REPO, FILE = "allenai/c4", "en/c4-validation.00000-of-00008.json.gz"
N_SEQ, SEQ_LEN, N_BASE = 64, 128, 1_000_000

def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

path = hf_hub_download(REPO, FILE, repo_type="dataset", local_dir=RAW_DIR)
shard_sha = sha(path)
docs = [json.loads(l)["text"] for l in gzip.open(path, "rt", encoding="utf-8")]
print(f"{len(docs):,} documents in {FILE} ({os.path.getsize(path) / 1e6:.1f} MB)")

tok = AutoTokenizer.from_pretrained(MODEL_ID)
BOS = tok.bos_token_id
seqs, seq_docs, i = [], [], 0
while len(seqs) < N_SEQ:
    ids = tok(docs[i], add_special_tokens=False)["input_ids"]
    if len(ids) >= SEQ_LEN - 1:
        seqs.append([BOS] + ids[:SEQ_LEN - 1])
        seq_docs.append(i)
    i += 1
first_after = i
seqs = np.array(seqs, dtype=np.int32)
assert seqs.shape == (N_SEQ, SEQ_LEN) and (seqs[:, 0] == BOS).all() and (seqs[:, 1:] != BOS).all()

counts, n_tok, j = Counter(), 0, first_after
while n_tok < N_BASE:
    ids = tok(docs[j], add_special_tokens=False)["input_ids"]
    counts.update(ids)
    n_tok += len(ids)
    j += 1
cid = np.array(sorted(counts), dtype=np.int32)
cnt = np.array([counts[k] for k in cid], dtype=np.int64)
print(f"lens corpus: documents {seq_docs[0]}-{seq_docs[-1]} (64 of the first {first_after}); "
      f"baseline: documents {first_after}-{j - 1}, {n_tok:,} tokens, {len(cid):,} distinct")

words = [r["word"] for r in csv.DictReader(open(os.path.join(DATA, "exp5-words.csv")))]
text = "\n".join(docs).lower()
n_words_total = len(re.findall(r"[a-z]+", text))
freq = {w: len(re.findall(r"\b" + re.escape(w.lower()) + r"\b", text)) for w in words}

out_corpus = os.path.join(DATA, "exp5-lens-corpus.npz")
np.savez_compressed(out_corpus, ids=seqs, doc_index=np.array(seq_docs), build=np.arange(32), heldout=np.arange(32, 64))
out_counts = os.path.join(DATA, "exp5-baseline-token-counts.npz")
np.savez_compressed(out_counts, token_id=cid, count=cnt, doc_first=first_after, doc_last=j - 1)
out_freq = os.path.join(DATA, "exp5-word-freq.csv")
with open(out_freq, "w", newline="") as fh:
    wr = csv.writer(fh)
    wr.writerow(["word", "count_c4_val0", "log10_count_plus1", "per_million_words"])
    for w in words:
        wr.writerow([w, freq[w], f"{np.log10(freq[w] + 1):.4f}", f"{freq[w] / n_words_total * 1e6:.3f}"])

lo = sorted(words, key=lambda w: freq[w])[:5]
report = f"""Exp #5 corpus preparation (scripts/exp5_prepare_corpus.py)
Source: huggingface.co/datasets/{REPO}, file {FILE}
  SHA-256 {shard_sha}; {len(docs):,} documents; {n_words_total:,} words (letters-only count)
Tokenizer: {MODEL_ID} (start-of-text token id {BOS}, added by hand; the tokenizer does not add it)
Lens corpus: {N_SEQ} sequences x {SEQ_LEN} tokens = start-of-text + first 127 tokens of the first {N_SEQ} documents
  with >= 127 tokens (document numbers {seq_docs[0]}-{seq_docs[-1]}); 0-31 build the lens, 32-63 are held out.
Baseline token counts: documents {first_after}-{j - 1} in file order, {n_tok:,} tokens, {len(cid):,} distinct token ids.
Word frequency: whole-word, case-insensitive counts over the whole shard; rarest: {', '.join(f'{w} {freq[w]}' for w in lo)}.
Outputs (SHA-256):
  exp5-lens-corpus.npz            {sha(out_corpus)}
  exp5-baseline-token-counts.npz  {sha(out_counts)}
  exp5-word-freq.csv              {sha(out_freq)}
"""
open(os.path.join(DATA, "exp5-corpus-report.txt"), "w").write(report)
print(report)
print("example lens sequence 0:", repr(tok.decode(seqs[0][:40])), "...")

"""
Paper 1 (27 Dec 2026; idea of the author: the reader can choose every token): scores for the words at EVERY token and EVERY layer of 24 prompts, for the page "Words from 0 to 100". 20 prompts: the first 20 of the random order (S01 to S20). 4 prompts were chosen as special cases: S27 Elon Musk (layer 0), S43 party balloons (only in the periphery), S55 Merlot (layer 3), S60 Swan Lake (hint from a word of the question).
Only words that were not scored before are given to the judge (Claude Sonnet 5.6, same instructions, blind as before). Words at the name and at the last token keep the mean of both judges.
Run it with:  <python> -I scripts/p1_related_tokens.py prepare|check
"""
import glob, importlib.util, json, os, sys
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sp = importlib.util.spec_from_file_location("r", os.path.join(P1, "scripts", "p1_related_0_100.py")); r = importlib.util.module_from_spec(sp); sp.loader.exec_module(r); OUT = os.path.join(r.OUT, "all tokens"); PICK = [f"S{i:02d}" for i in range(1, 21)] + ["S27", "S43", "S55", "S60"]; PER = 4
def prepare():
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); S = {e["id"]: e for e in json.load(open(os.path.join(r.OUT, "lists.json"), encoding="utf8"))}; memo, Z, L, B = {}, {}, [], []; os.makedirs(OUT, exist_ok=True)
    for m in ("7B", "13B"): q = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); Z[m] = {k: q[k] for k in ("name", "cond", "offsets", "top_token", "token_ids", "place")}; Z[m]["row"] = {str(n): i for i, (n, c) in enumerate(zip(q["name"], q["cond"])) if c == 0}
    def words(ids):
        out, seen = [], set()
        for p, k in enumerate(ids):
            k = int(k); s = memo.setdefault(k, tk.decode([k])); w = s.strip(); key = w.lower() if w else repr(s)
            if key not in seen: seen.add(key); out.append((key, w or repr(s), p + 1))
        return out
    for i in PICK:
        e = S[i]; x = dict(id=i, name=e["name"], cue=e["cue"], models={}); W = {}
        for m in Z:
            j = Z[m]["row"][e["name"]]; a, b = int(Z[m]["offsets"][j]), int(Z[m]["offsets"][j + 1]); T = Z[m]["top_token"]; x["tokens"] = [tk.decode([int(t)]) for t in Z[m]["token_ids"][a + 1:b]]; x["models"][m] = dict(lists=[[words(T[t, l, :10]) for l in range(T.shape[1])] for t in range(a + 1, b)], place=[[int(v) for v in Z[m]["place"][t]] for t in range(a + 1, b)])      # without the start token
            for t in x["models"][m]["lists"]:
                for l in t:
                    for k, w, _ in l:
                        if r.judged(w) and k not in e["number"]: W[k] = w
        keys = sorted(W); x["number"] = {k: n + 1 for n, k in enumerate(keys)}; L.append(x); B.append(dict(id=i, sentence=e["text"], blocks={f"block {b // r.BLOCK + 1}": {str(n + 1): W[keys[n]] for n in range(b, min(b + r.BLOCK, len(keys)))} for b in range(0, len(keys), r.BLOCK)}))
    json.dump(L, open(os.path.join(OUT, "lists.json"), "x", encoding="utf8"), ensure_ascii=False)
    order = sorted(B, key=lambda s: -sum(len(v) for v in s["blocks"].values())); n_ = -(-len(B) // PER); G = [order[k::n_] for k in range(n_)]
    for k, g in enumerate(G): json.dump(g, open(os.path.join(OUT, f"judge-tokens-{k + 1:02d}.json"), "x", encoding="utf8"), ensure_ascii=False, indent=0)
    print(len(L), "prompts;", sum(len(x["number"]) for x in L), "new words;", [sum(len(v) for s in g for v in s["blocks"].values()) for g in G], "per list")
def check():
    for f in sorted(glob.glob(os.path.join(OUT, "judge-tokens-*.json"))):
        a = f.replace("judge-tokens-", "judge-sonnet-tokens-")
        if not os.path.exists(a): print(os.path.basename(f), "not there yet"); continue
        A = json.load(open(a, encoding="utf8"))["answers"]; bad = []
        for s in json.load(open(f, encoding="utf8")):
            for b, ws in s["blocks"].items():
                q = dict(v.split(":") for v in A.get(s["id"], {}).get(b, "").split()); miss = [k for k in ws if k not in q]; odd = [k for k, v in q.items() if k not in ws or not (v == "N" or (v.isdigit() and 0 <= int(v) <= 100))]
                if miss or odd: bad.append((s["id"], b, "missing", miss[:6], "wrong", odd[:6]))
        print(os.path.basename(f), "complete" if not bad else bad)
if __name__ == "__main__": {"prepare": prepare, "check": check}[sys.argv[1]]()

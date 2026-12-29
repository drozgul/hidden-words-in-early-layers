"""
Paper 1 (27 Dec 2026, exploratory; idea of the investigator): are the words that the J-lens shows AT THE NAME related to the prompt? Two judges (Claude Fable 5.2 and Claude Sonnet 5.6) give every word a score from 0 to 100, with the unchanged instructions of run 5.7. Plan: "Words at the name, 0 to 100 - plan (frozen).md".
  prepare   60 new prompts that both models completed correctly (seed 20261227); lists: name, places 1-10, all layers | name, places 11-40, layers 6-10 (7B) and 7-12 (13B) | last token of the prompt, places 1-10, all layers; 10 words from prompts of other topics mixed in as control words
            writes judge-instructions.txt, judge-batch-01.json ... (what a judge sees) and lists.json (never shown to a judge)
  check     looks for missing or impossible answers of the judges
Run it with:  <python> -I scripts/p1_related_0_100.py prepare|check
"""
import glob, importlib.util, json, os, re, sys, types
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = os.path.join(P1, "results", "words at the name 0 to 100"); EARLY = {"7B": range(6, 11), "13B": range(7, 13)}; SEED, N, PER, BLOCK, NCTRL = 20261227, 60, 10, 40, 10
def instructions():
    s = open(os.path.join(os.path.dirname(P1), "Exp #5 - J-lens tool", "scripts", "exp5_run57_judge.py"), encoding="utf8").read(); return re.search(r'INSTRUCTIONS = """(.*?)"""', s, re.S).group(1)
judged = lambda w: bool(re.search(r"[^\W\d_]", w)) and not re.fullmatch(r"[A-Za-z]", w) and not (w.startswith("<|") and w.endswith("|>"))      # signs, numbers and single letters have no meaning and are not given to the judges
def prepare():
    from tokenizers import Tokenizer
    an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")) if x["set"] != "old59"}; Z, memo = {}, {}
    for m in ("7B", "13B"): q = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); Z[m] = {k: q[k] for k in ("name", "cond", "ok", "offsets", "top_token", "place")}; Z[m]["row"] = {str(n): i for i, (n, c, o) in enumerate(zip(q["name"], q["cond"], q["ok"])) if c == 0 and o == 1}
    def words(ids):                                                        # tokens with the same letters are one word; the first place counts
        out, seen = [], set()
        for p, k in enumerate(ids):
            k = int(k); s = memo.setdefault(k, tk.decode([k])); w = s.strip(); key = w.lower() if w else repr(s)
            if key not in seen: seen.add(key); out.append((key, w or repr(s), p + 1))
        return out
    both = sorted(n for n in items if all(n in Z[m]["row"] for m in Z)); pick = [both[k] for k in np.random.default_rng(SEED).choice(len(both), N, replace=False)]; S = []
    for n in pick:
        x = items[n]; e = dict(name=n, cue=x["cue"].strip(), topic=x["family"], hidden=x["hidden"].strip(), text=x["sentences"][0].strip(), models={})
        for m in Z:
            i = Z[m]["row"][n]; a, b = int(Z[m]["offsets"][i]), int(Z[m]["offsets"][i + 1]); t = a + max(x["cue_tokens"][0]); L = Z[m]["top_token"].shape[1]
            e["models"][m] = dict(name=[words(Z[m]["top_token"][t, l, :10]) for l in range(L)], last=[words(Z[m]["top_token"][b - 1, l, :10]) for l in range(L)], periphery={l: [w for w in words(Z[m]["top_token"][t, l, :40]) if w[2] > 10] for l in EARLY[m]}, place_name=[int(v) for v in Z[m]["place"][t]], place_last=[int(v) for v in Z[m]["place"][b - 1]])
        S.append(e)
    pool = lambda e: {k: w for m in e["models"].values() for ls in (m["name"], m["last"], m["periphery"].values()) for l in ls for k, w, _ in l if judged(w)}; W = [pool(e) for e in S]; rng = np.random.default_rng([SEED, 2]); os.makedirs(OUT, exist_ok=True); batch, tot = [], 0
    for i, e in enumerate(S):
        far = sorted({(k, w) for j, f in enumerate(S) if f["topic"] != e["topic"] for m in f["models"].values() for l in m["name"] for k, w, _ in l if judged(w) and k not in W[i]}); c = [far[q] for q in rng.choice(len(far), NCTRL, replace=False)]; e["control"] = [k for k, _ in c]; sh = {**W[i], **dict(c)}; keys = sorted(sh); e["number"] = {k: j + 1 for j, k in enumerate(keys)}; e["id"] = f"S{i + 1:02d}"; tot += len(keys)
        batch.append(dict(id=e["id"], sentence=e["text"], blocks={f"block {b // BLOCK + 1}": {str(j + 1): sh[keys[j]] for j in range(b, min(b + BLOCK, len(keys)))} for b in range(0, len(keys), BLOCK)}))
    json.dump(S, open(os.path.join(OUT, "lists.json"), "x", encoding="utf8"), ensure_ascii=False); open(os.path.join(OUT, "judge-instructions.txt"), "x", encoding="utf8").write(instructions())
    for b in range(0, N, PER): json.dump(batch[b:b + PER], open(os.path.join(OUT, f"judge-batch-{b // PER + 1:02d}.json"), "x", encoding="utf8"), ensure_ascii=False, indent=0)
    print(len(both), "prompts to choose from;", N, "chosen;", tot, "words to score,", [sum(len(v) for s in batch[b:b + PER] for v in s["blocks"].values()) for b in range(0, N, PER)], "per batch; topics:", len({e["topic"] for e in S})); print("sample:", batch[0]["sentence"], list(batch[0]["blocks"]["block 2"].items())[:14])
def check():
    for j in ("fable", "sonnet"):
        for f in sorted(glob.glob(os.path.join(OUT, "judge-batch-*.json"))):
            a = os.path.join(OUT, os.path.basename(f).replace("judge-", f"judge-{j}-"))
            if not os.path.exists(a): print(j, os.path.basename(f), "not there yet"); continue
            A = json.load(open(a, encoding="utf8"))["answers"]; bad = []
            for s in json.load(open(f, encoding="utf8")):
                for b, ws in s["blocks"].items():
                    r = dict(q.split(":") for q in A.get(s["id"], {}).get(b, "").split()); miss = [k for k in ws if k not in r]; odd = [k for k, v in r.items() if k not in ws or not (v == "N" or (v.isdigit() and 0 <= int(v) <= 100))]
                    if miss or odd: bad.append((s["id"], b, "missing", miss[:6], "wrong", odd[:6]))
            print(j, os.path.basename(f), "complete" if not bad else bad)
if __name__ == "__main__": {"prepare": prepare, "check": check}[sys.argv[1]]()

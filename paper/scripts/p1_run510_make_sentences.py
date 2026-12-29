"""
Paper 1, run 5.10: builds the new two-step facts from scripts/p1_run510_facts_1..5.txt and checks every rule that a program can check (26 Dec 2026, before any freeze).
Three sentences per fact, always with the same cue:
  own    the question needs the hidden word
  twin   the question does not need it
  named  the twin with the KIND of the hidden word named in front ("For that country, ..."), still not needed: is naming the kind enough to send the word on?
Rules as in run 5.9 (same functions): the hidden word is one token, letters only; no form of it in any sentence; it is no answer; the cue stands once in each sentence and is
not from run 5.9, where the effect was first seen (a cue from an older run, which never had a twin, is allowed and marked 'older_cue'); last word "is" or "the"; no answer stands in its own sentence; the cue stands at a similar place in own and twin.
Run it with:  <python> -I scripts/p1_run510_make_sentences.py       Writes: data/p1-run510-facts.json, data/p1-run510-report.txt, data/p1-run510-for-review.txt
"""
import collections, glob, json, os, re, sys
from transformers import AutoTokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); STUD = os.path.dirname(P1); E = os.path.join(STUD, "first-experiment"); OLD = os.path.join(E, "scripts")
os.makedirs(os.path.join(P1, "data"), exist_ok=True)
tok = AutoTokenizer.from_pretrained(os.path.join(STUD, "OLMo-2-7B tokenizer"))
s57 = open(os.path.join(OLD, "exp5_run57_make_sentences.py")).read(); exec(s57[s57.index("def rows(block, n):"):s57.index("def load(name):")])
s59 = open(os.path.join(OLD, "exp5_run59_make_sentences.py")).read(); exec(s59[s59.index("SMALL = {"):s59.index("old = []")])
old, n59 = [], 0
for f in ("exp5-run59-facts.json", "exp5-run54-twostep-new.json", "exp5-run57-twostep-new2.json", "exp5-run58-twostep-new3.json"):
    for x in json.load(open(os.path.join(E, "data", f)))["items"]:
        old += [(x["prompt"], x["intermediates"])] + ([(x["twin"], x["intermediates"])] if "twin" in x else [])
    n59 = n59 or len(old)                                                      # the first n59 sentences are those of run 5.9
for f in glob.glob(os.path.join(E, "data", "paper-evals", "**", "*.json"), recursive=True):
    d = json.load(open(f)); d = d["items"] if isinstance(d, dict) and "items" in d else d
    old += [(x["prompt"], x.get("intermediates") or []) for x in d if isinstance(x, dict) and "prompt" in x]
old_text = [" " + " ".join(words(p)) + " " for p, _ in old]; old_set = [set(t.split()) for t in old_text]; old_hid = [{str(y).lower() for y in h} for _, h in old]

items, out, soft, seen, family = [], [], [], {}, None
PARTS = ["corrected"] if os.path.exists(os.path.join(P1, "scripts", "p1_run510_facts_corrected.txt")) else [1, 2, 3, 4, 5]                    # after the two independent readers: the corrected file only
for part in PARTS:
    for n, line in enumerate(open(os.path.join(P1, "scripts", f"p1_run510_facts_{part}.txt"), encoding="utf8"), 1):
        line = line.strip()
        if not line or line.startswith("#"): continue
        if line.startswith("=="): family = line[2:].strip(); continue
        c = [x.strip() for x in line.split("|")]; where = f"{part}:{n} {c[0]} / {c[2] if len(c) > 2 else ''}"
        if len(c) not in (9, 11): out.append((where, f"{len(c)} columns")); continue
        old_name, flags = (c[9], [k.strip() for k in c[10].split(",") if k.strip()]) if len(c) == 11 else (None, []); c = c[:9]
        h, kd, cue, p, a, also, q, b, also_b = c
        P, Q = "Fact: " + p + " ", "Fact: " + q + " "; K = f"Fact: For that {kd}, " + q[0].lower() + q[1:] + " "; bad = []
        if not (h.isalpha() and len(h) >= 3): bad.append("hidden word: letters, at least 3")
        for nm, text, ans, more in (("own", P, a, also), ("twin", Q, b, also_b)):
            r = check(text, ans, [h])
            if r: bad.append(f"{nm}: {r}")
            w = words(text); fo = [x for x in w if is_form(x, h)]
            if fo: bad.append(f"{nm}: form of the hidden word: {fo}")
            if w[-1] not in ("is", "the"): bad.append(f"{nm}: last word '{w[-1]}'")
            if text.count(cue) != 1: bad.append(f"{nm}: cue stands {text.count(cue)} times")
            ins = [x for x in words(ans) if x in w and x not in SMALL]
            if ins: bad.append(f"{nm}: answer in the sentence: {ins}")
            if any(is_form(x, h) and len(x) >= 4 for x in words(ans + " " + more)): bad.append(f"{nm}: answer looks like the hidden word: {ans}")
        cw = " ".join(words(cue))
        if cw in seen: bad.append(f"cue twice in this file: {seen[cw]}")
        seen[cw] = where
        hit = [old[k][0].strip() for k, t in enumerate(old_text) if f" {cw} " in t]
        hit59 = [old[k][0].strip() for k in range(n59) if f" {cw} " in old_text[k]]
        if hit59: bad.append(f"cue used in run 5.9: {hit59[0][:80]}")
        else:
            big = [x for x in words(cue) if x not in SMALL and len(x) > 3]
            same = [old[k][0].strip() for k in range(n59) if h.lower() in old_hid[k] and any(x in old_set[k] for x in big)]
            if same: bad.append(f"run 5.9 has the same hidden word with part of the cue: {same[0][:80]}")
        if bad: out.append((where, "; ".join(bad))); continue
        (n1, i1), (n2, i2), (n3, i3) = spans(P, cue), spans(Q, cue), spans(K, cue)
        if abs(i1[0] - i2[0]) > 4: soft.append((where, f"place of the cue: {i1[0]} own, {i2[0]} twin"))
        items.append(dict(name=old_name or f"p510-{len(items):03d}-{h.lower()}", flags=flags, family=family, kind=kd, hidden=h, cue=cue, own=P, own_answer=a, own_also=[x.strip() for x in also.split(",") if x.strip()], twin=Q, twin_answer=b,
                          twin_also=[x.strip() for x in also_b.split(",") if x.strip()], named=K, own_n=n1, own_cue=i1, twin_n=n2, twin_cue=i2, named_n=n3, named_cue=i3, older_cue=bool(hit), kind_in_own=kd in words(P), kind_in_twin=kd in words(Q)))
json.dump({"items": items}, open(os.path.join(P1, "data", "p1-run510-facts.json"), "w"), indent=0, ensure_ascii=False)
rep = [f"{len(items)} facts pass the program checks, {len(out)} do not.", "topics: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(x["family"] for x in items).most_common()),
       f"cue from an older run (5.4 to 5.8 or the paper's sentences): {sum(x['older_cue'] for x in items)} | different hidden words: {len({x['hidden'] for x in items})} | kind named in the own question: {sum(x['kind_in_own'] for x in items)} | in the twin: {sum(x['kind_in_twin'] for x in items)}",
       "mean tokens before the cue: own {:.1f}, twin {:.1f}; after the cue: own {:.1f}, twin {:.1f}".format(*(sum(f(x) for x in items) / len(items) for f in (lambda x: x["own_cue"][0], lambda x: x["twin_cue"][0], lambda x: x["own_n"] - x["own_cue"][-1] - 1, lambda x: x["twin_n"] - x["twin_cue"][-1] - 1))),
       "", "OUT:"] + [f"  {w}: {r}" for w, r in out] + ["", "CUE PLACE DIFFERS (kept, reported):"] + [f"  {w}: {r}" for w, r in soft]
open(os.path.join(P1, "data", "p1-run510-report.txt"), "w").write("\n".join(rep)); print("\n".join(rep)[:7500])
if PARTS != ["corrected"]:
  with open(os.path.join(P1, "data", "p1-run510-for-review-2.txt"), "w") as f:                       # facts 273 and later; the first 273 are in p1-run510-for-review.txt
    for x in items[273:]: f.write(f"{x['name']} | hidden: {x['hidden']} ({x['kind']}) | cue: {x['cue']}\n  OWN  {x['own'][6:].strip()} -> {x['own_answer']}" + (f" (also {', '.join(x['own_also'])})" if x["own_also"] else "") + f"\n  TWIN {x['twin'][6:].strip()} -> {x['twin_answer']}" + (f" (also {', '.join(x['twin_also'])})" if x["twin_also"] else "") + "\n")

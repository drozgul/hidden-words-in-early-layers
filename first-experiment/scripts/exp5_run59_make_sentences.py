"""
Exp #5 run 5.9: NEW two-step facts, each with a twin (the same cue in another question that does not need the hidden word). Written on 22 December 2026, before the freeze.
Input  : scripts/exp5_run59_facts.txt, one fact per line:
         hidden word | cue | sentence | answer | other accepted answers (comma) | twin | the twin's answer | other accepted answers of the twin | flags (pointer, direct, city)
         "== topic" starts a topic (the same labels as in runs 5.7 and 5.8, so that families are resampled together).
Output : data/exp5-run59-facts.json, data/exp5-run59-sentences-for-review.txt, data/exp5-run59-sentences-report.txt
Rules (plan, section 4), checked here by program: the hidden word is one token, letters only, at least 3; no form of it in the sentence or in the twin; it is not an
answer; the cue stands exactly once in both; the cue is new; the last word is "is" or "the"; no answer stands in its own sentence; enough other tokens before the end of
the cue for the control block; the cue stands at a similar place in both. What no program can check (true? does the cue decide?) is read by Claude and by the CV chat.
Run it with:   <python> -I scripts/exp5_run59_make_sentences.py "<folder with the OLMo-2 tokenizer>" [list]
"""
import collections
import glob
import hashlib
import json
import os
import re
import sys

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
tok = AutoTokenizer.from_pretrained(sys.argv[1])
src57 = open(os.path.join(HERE, "exp5_run57_make_sentences.py")).read()
exec(src57[src57.index("def rows(block, n):"):src57.index("def load(name):")])                # rows, spell, single_ids, check: exactly run 5.7's
SMALL = {"the", "a", "an", "of", "in", "on", "at", "and", "to", "for", "with", "by", "from", "is", "are", "was", "that", "who", "his", "her", "its"}


def n_tok(text):
    return len(tok.encode(text, add_special_tokens=False))


def words(text):
    return [w for w in re.findall(r"[^\W_]+", text.lower())]


def is_form(w, h):
    """w looks like a form of the hidden word h (same first letters, or one inside the other)."""
    w, h = w.lower(), h.lower()
    if len(w) < 3:
        return False
    k = min(4, len(h))
    return w == h or (len(w) >= 3 and (h in w or (len(w) >= 4 and w in h))) or (len(h) >= 4 and w[:k] == h[:k])


def spans(prompt, cue):
    """tokens of the prompt; which of them belong to the cue."""
    text = prompt.rstrip(" ")
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    i = text.index(cue)
    j = i + len(cue)
    idx = [k for k, (a, b) in enumerate(e["offset_mapping"]) if b > i and a < j and text[a:b].strip()]
    return len(e["input_ids"]), list(range(idx[0], idx[-1] + 1))                              # one unbroken piece: also the blank tokens before numbers


old = []                                                                                  # every earlier prompt with a hidden word: (prompt, hidden words)
for f in ("exp5-run54-twostep-new.json", "exp5-run57-twostep-new2.json", "exp5-run58-twostep-new3.json"):
    old += [(x["prompt"], x["intermediates"]) for x in json.load(open(os.path.join(DATA, f)))["items"]]
for f in glob.glob(os.path.join(DATA, "paper-evals", "**", "*.json"), recursive=True):
    d = json.load(open(f))
    d = d["items"] if isinstance(d, dict) and "items" in d else d
    old += [(x["prompt"], x.get("intermediates") or []) for x in d if isinstance(x, dict) and "prompt" in x]
old_text = [" " + " ".join(words(p)) + " " for p, _ in old]
old_set = [set(t.split()) for t in old_text]
old_hid = [{str(y).lower() for y in hh} for _, hh in old]

items, problems, family = [], [], None
for n, line in enumerate(open(os.path.join(HERE, "exp5_run59_facts.txt")), 1):
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    if line.startswith("=="):
        family = line[2:].strip()
        continue
    c = [x.strip() for x in line.split("|")]
    c += [""] * (9 - len(c))
    if len(c) != 9:
        problems.append((n, line[:60], f"{len(c)} columns"))
        continue
    h, cue, p, a, also, q, b, also_b, flags = c
    P, Q = "Fact: " + p + " ", "Fact: " + q + " "
    bad, note = [], []
    if not (h.isalpha() and len(h) >= 3):
        bad.append("hidden word: letters, at least 3")
    for name, text, ans, more in (("sentence", P, a, also), ("twin", Q, b, also_b)):
        r = check(text, ans, [h])
        if r:
            bad.append(f"{name}: {r}")
        w = words(text)
        forms = [x for x in w if is_form(x, h)]
        if forms:
            bad.append(f"{name}: form of the hidden word: {forms}")
        if w[-1] not in ("is", "the"):
            bad.append(f"{name}: last word '{w[-1]}'")
        if text.count(cue) != 1:
            bad.append(f"{name}: cue stands {text.count(cue)} times")
        inside = [x for x in words(ans) if x in w and x not in SMALL]
        if inside:
            bad.append(f"{name}: answer in the sentence: {inside}")
        if any(is_form(x, h) and len(x) >= 4 for x in words(ans + " " + more)):
            bad.append(f"{name}: answer looks like the hidden word: {ans}")
    if any("cue stands" in x for x in bad):
        problems.append((n, h, "; ".join(bad)))
        continue
    cw = " ".join(words(cue))
    hits = [old[k][0].strip() for k, t in enumerate(old_text) if f" {cw} " in t]
    if hits:
        bad.append(f"cue used before: {hits[0][:90]}")
    else:
        big = [x for x in words(cue) if x not in SMALL and len(x) > 3]
        same = [old[k][0].strip() for k in range(len(old)) if h.lower() in old_hid[k] and any(x in old_set[k] for x in big)]
        if same:
            bad.append(f"same hidden word with part of the cue: {same[0][:100]}")
    (np_, ip), (nq, iq) = spans(P, cue), spans(Q, cue)
    if ip[0] - 3 < len(ip):
        bad.append(f"only {ip[0] - 3} tokens before the cue for a control block of {len(ip)}")
    if abs(ip[0] - iq[0]) > 4:
        bad.append(f"place of the cue: token {ip[0]} in the sentence, {iq[0]} in the twin")
    items.append({"name": "", "prompt": P, "target": a, "intermediates": [h], "family": family, "also": [x.strip() for x in also.split(",") if x.strip()], "cue": cue,
                  "twin": Q, "twin_target": b, "twin_also": [x.strip() for x in also_b.split(",") if x.strip()], "n": np_, "cue_tokens": ip, "twin_n": nq, "twin_cue_tokens": iq,
                  "second_pointer": int("pointer" in flags), "direct": int("direct" in flags), "city": int("city" in flags)})
    if bad:
        problems.append((n, h, "; ".join(bad)))
cnt = collections.Counter()
for x in items:
    k = x["intermediates"][0].lower()
    cnt[k] += 1
    x["name"] = f"twostep4-{k}" + (f"-{cnt[k]}" if cnt[k] > 1 else "")
for t, k in collections.Counter(x["prompt"] for x in items).items():
    if k > 1:
        problems.append((0, t, "the same sentence twice"))
for t, k in collections.Counter(x["cue"].lower() for x in items).items():
    if k > 1:
        problems.append((0, t, f"cue used {k} times"))
print(len(items), "facts;", len(problems), "with a problem;", len(cnt), "different hidden words;", len({x["family"] for x in items}), "topics")
for q in problems:
    print("  line %s | %s | %s" % q)
if problems and "force" not in sys.argv:
    print("nothing written")
    sys.exit(1)
m = lambda v: sum(v) / len(v)
PLACES = ("africa", "americas-oceania", "asia", "europe", "middle-east", "us-cities", "us-states", "world-cities")
rep = ["flags: " + ", ".join(f"{k} {sum(x[k] for x in items)}" for k in ("second_pointer", "direct", "city")) + f"; places {sum(x['family'] in PLACES for x in items)} of {len(items)}",
       f"{len(items)} new facts, each with a twin; {len(cnt)} different hidden words; topics: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(x['family'] for x in items).items()),
       "tokens (sentence / twin): all %.1f / %.1f; before the cue %.1f / %.1f; cue %.1f / %.1f; after the cue %.1f / %.1f" % (
           m([x["n"] for x in items]), m([x["twin_n"] for x in items]), m([x["cue_tokens"][0] for x in items]), m([x["twin_cue_tokens"][0] for x in items]),
           m([len(x["cue_tokens"]) for x in items]), m([len(x["twin_cue_tokens"]) for x in items]),
           m([x["n"] - 1 - x["cue_tokens"][-1] for x in items]), m([x["twin_n"] - 1 - x["twin_cue_tokens"][-1] for x in items])),
       "last word: " + str(collections.Counter(words(x["prompt"])[-1] for x in items)) + "; twins " + str(collections.Counter(words(x["twin"])[-1] for x in items))]
json.dump({"items": items}, open(os.path.join(DATA, "exp5-run59-facts.json"), "w"), indent=1, ensure_ascii=False)
rep.append("SHA-256 of exp5-run59-facts.json: " + hashlib.sha256(open(os.path.join(DATA, "exp5-run59-facts.json"), "rb").read()).hexdigest())
open(os.path.join(DATA, "exp5-run59-sentences-report.txt"), "w").write("\n".join(rep) + "\n")
out = []
for x in items:
    alt = lambda v: f" (or {', '.join(v)})" if v else ""
    out.append(f"{x['name']}  [{x['family']}]  hidden: {x['intermediates'][0]}  cue: {x['cue']}\n   {x['prompt'][6:].strip()} -> {x['target']}{alt(x['also'])}\n   twin: {x['twin'][6:].strip()} -> {x['twin_target']}{alt(x['twin_also'])}")
open(os.path.join(DATA, "exp5-run59-sentences-for-review.txt"), "w").write("\n".join(out) + "\n")
print("\n".join(rep))

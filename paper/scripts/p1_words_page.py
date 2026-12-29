"""
Paper 1 (27 Dec 2026): builds the page "Words from 0 to 100": all 60 prompts. 24 of them: every token, every layer (wish of the author); the other 36 (added on 28 Dec 2026): the last piece of the cue and the last token, the only tokens with scores there. "name" is called "cue" on the page since 28 Dec 2026. Scores: words at the last piece of the name and at the last token = mean of both judges; words at the other tokens = Sonnet alone (p1_related_tokens.py). Kinds of words: rules of p1_related_0_100_analyze.py.
Explicit, hateful and political words are not shown (they are counted in the numbers); the same filter as on the other pages.
Run it with:  <python> -I scripts/p1_words_page.py [test|preview]      Writes "Words from 0 to 100.html" and web/words-from-0-to-100/ (index.html + data.json, for a website or an artifact)
"""
import glob, json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); PREV = "preview" in sys.argv[1:]; TEST = "test" in sys.argv[1:] or PREV; C = os.path.join(P1, "results", "cache"); F = os.path.join(P1, "results", "words at the name 0 to 100"); rd = lambda p: json.load(open(p, encoding="utf8")); R = {r["id"]: r for r in rd(os.path.join(C, "scores-test.json") if TEST else os.path.join(F, "scores.json"))}; O = rd(os.path.join(C, "related-test.json") if TEST else os.path.join(P1, "figures", "p1-related-0-100.json")); X = rd(os.path.join(F, "all tokens", "lists.json")); A = {}
for f in glob.glob(os.path.join(F, "all tokens", "judge-sonnet-tokens-*.json")):
    for i, b in rd(f)["answers"].items(): A[i] = dict(q.split(":") for v in b.values() for q in v.split())
SAFE = re.compile(r"trumpet|bombay|massachus|jewel|skill|grape|drape|scrap|cocktail|cockpit|peacock|heroine|\b(?:es|sus|wes|middle)sex|^\W*(?:mass|class|glass|brass|grass|bass|pass)\W*$|encompass|surpass|fiberglass|class$", re.I); EXPL = re.compile(r"(?<![a-z])(?:cum|ass|tits?|anal|dick|cock)(?![a-z])|sex|porn|fuck|shit|nude|naked|erotic|fetish|milf|boob|whore|slut|bitch|\brap(?:e|es|ed|ist)\b|nigg|negro|penis|vagin|orgas|horny|sperm|prostitut|incest|douche|pimp|badass", re.I); SENS = re.compile(r"nazi|hitler|jihad|terror|gay|lesbian|homosex|slave|enslav|kill|murder|suicid|genocid|jew|muslim|islam|arab\b|racis|racist|drug|cocaine|heroin|cannabis|marijuana|savage|freak|brutal|assault|assass|sucker|massac|onslaught|weapon|\bguns?\b|bomb|trump|biden|obama|clinton|barack|putin|damn", re.I)
def offensive(k, v):                                                       # explicit words are never shown; words about religion, politics or violence only if the judges called them related to the prompt
    return False if SAFE.search(k) else bool(EXPL.search(k)) or bool(SENS.search(k)) and not (v is not None and v >= 45)
an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); items = {x["name"]: x for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))}; MAP, miss, memo = {}, 0, {}
for m in ("7B", "13B"): q = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); f = [str(w) for w in q["forms"]]; nn = q["near20"][:, :10]; NP_ = np.load(os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")); MAP[m] = dict(top=NP_["top_token"], ids=NP_["token_ids"], place=NP_["place"], off=NP_["offsets"], row={str(n): i for i, (n, c) in enumerate(zip(NP_["name"], NP_["cond"])) if c == 0}, num={w: i for i, w in enumerate(f)}, near={f[i]: [f[k] for k in nn[i]] for i in np.flatnonzero(nn[:, 0] >= 0)})
def variant(k, hid): z = re.sub(r"[\W\d_]", "", k.lower()); h_ = re.sub(r"[\W\d_]", "", hid.lower()); return bool(z) and (z == h_ or (len(z) >= 4 and (z[:4] == h_[:4] or h_.endswith(z))) or (len(z) >= 3 and h_.startswith(z)))      # as in p1_related_kinds.py
half = lambda v: None if v is None else int(v) if v == int(v) else v
def pack(x):
    global miss
    r = R[x["id"]]; hid = an.plain(r["hidden"]).lower(); txt = r["text"].lower(); toks = [t.strip().lower() for t in x["tokens"]]; new = A.get(x["id"], {}); num, W, M = {}, [], {}
    def score(k):
        global miss
        if k in r["by word"]: return r["by word"][k]
        if k in x["number"]:
            v = new.get(str(x["number"][k])); miss += v is None; return None if v in (None, "N") else float(v)
        return None                                                        # signs, numbers and single letters
    def maker(m):                                                          # one function per model, each with its own word map (before 27 December, 19:20, the 7B words were colored with the map of the 13B)
        n_, near = MAP[m]["num"], MAP[m]["near"]; pw = {v for w in re.findall("[a-z]+", txt) for v in (w, w + "s", w.rstrip("s")) if v in n_}; roots = {w[:4] for w in toks_all if w.isalpha() and w in n_}; ban = lambda k: k != hid and (k in pw or (k.isalpha() and k[:4] in roots and k in n_) or k in toks_all); step = lambda k: k in near and not ban(k) and k[:4] != hid[:4]; pl = lambda k: step(k) and hid in near[k]
        return lambda k: 0 if k == hid else 3 if ban(k) else 1 if pl(k) else 2 if step(k) and any(pl(y) for y in near[k]) else 6 if variant(k, hid) else 5 if (score(k) or 0) >= 45 else 4      # 5 satellite, 6 another form of the hidden word
    toks_all = [tk.decode([int(t)]).strip().lower() for t in tk.encode(r["text"]).ids]; kinds = {m: maker(m) for m in MAP}; NAME_ = {"Sun": (0,), "planet": (1,), "moon": (2,), "prompt": (3,), "form": (6,), "other": (4, 5, 6), "off the map": (4, 5, 6)}
    for m in MAP:                                                          # check: the same kinds as in the analysis of the paper
        for w in ("name", "last"):
            for l in r["models"][m][w]:
                for z in l: assert kinds[m](z[0]) in NAME_[z[4]], (r["cue"], m, z, kinds[m](z[0]))
    def ix(k, w):
        if k not in num: num[k] = len(W); W.append([w, half(score(k)), kinds["7B"](k), kinds["13B"](k)])
        return num[k]
    ok = lambda k: not offensive(k, score(k)) or k == hid or k in toks
    def region(m):                                                         # hidden word, planets and moons on the places 11 to 40, every token and layer (word map only, no scores)
        i = MAP[m]["row"][x["name"]]; a, b = int(MAP[m]["off"][i]), int(MAP[m]["off"][i + 1]); out = {}
        for t in range(a + 1, b):
            if x["models"][m]["lists"][t - a - 1] is None: continue
            for l in range(MAP[m]["top"].shape[1]):
                e, seen = [], set()
                for p_, k in enumerate(MAP[m]["top"][t, l, :40]):
                    w = memo.setdefault(int(k), tk.decode([int(k)])).strip(); q_ = w.lower()
                    if q_ in seen or not w: continue
                    seen.add(q_)
                    if p_ >= 10 and ok(q_) and kinds[m](q_) in (0, 1, 2, 6): e.append([w, kinds[m](q_), p_ + 1])
                if e: out.setdefault(t - a - 1, {})[l] = e
        return out
    for m in MAP: M[m] = dict(l=[[[ix(k, w) for k, w, _ in l if ok(k)] for l in t] if t is not None else [] for t in x["models"][m]["lists"]], p=x["models"][m]["place"], o={l: [ix(z[0], z[1]) for z in v if z[3] is not None and ok(z[0])] for l, v in r["models"][m]["periphery"].items()}, q=region(m))
    c = items[x["name"]]["cue_tokens"][0]; n = [min(c) - 1, max(c) - 1]; assert [q[7] <= 10 for q in M["7B"]["p"]] and M["7B"]["p"][n[1]] == r["models"]["7B"]["place"]["name"] and M["13B"]["p"][-1] == r["models"]["13B"]["place"]["last"]; z_ = dict(c=x["cue"], h=r["hidden"], t=x["tokens"], n=n, w=W, m=M)
    if x.get("two"):                                                       # a = the two tokens that can be opened; g = "only a planet" for the strips of the other tokens
        z_["a"] = [n[1], len(x["tokens"]) - 1]
        for m in MAP: i = MAP[m]["row"][x["name"]]; a_, b_ = int(MAP[m]["off"][i]), int(MAP[m]["off"][i + 1]); M[m]["g"] = ["".join("1" if any(kinds[m](memo.setdefault(int(k), tk.decode([int(k)])).strip().lower()) == 1 for k in MAP[m]["top"][t, l, :10]) else "0" for l in range(MAP[m]["top"].shape[1])) for t in range(a_ + 1, b_)]
    return z_      # the start token is left out
TEXT = {re.sub(r"\s+", " ", re.sub(r"^Fact: ", "", x["sentences"][0])).strip(): n for n, x in items.items()}
def other(r):                                                              # one of the 36 prompts without scores at every token: the same record as in lists.json, with words only at two tokens
    n = TEXT[re.sub(r"\s+", " ", re.sub(r"^Fact: ", "", r["text"])).strip()]; c = max(items[n]["cue_tokens"][0]) - 1; o = dict(id=r["id"], name=n, cue=r["cue"], number={}, models={}, two=True)
    for m in MAP: i = MAP[m]["row"][n]; a, b = int(MAP[m]["off"][i]), int(MAP[m]["off"][i + 1]); T_ = b - a - 1; N_ = MAP[m]["top"].shape[1]; o["tokens"] = [tk.decode([int(t)]) for t in MAP[m]["ids"][a + 1:b]]; W_ = {c: r["models"][m]["name"], T_ - 1: r["models"][m]["last"]}; o["models"][m] = dict(lists=[[[z[:3] for z in l] for l in W_[t]] if t in W_ else None for t in range(T_)], place=MAP[m]["place"][a + 1:b, :N_].tolist())
    return o
for x in X:                                                                # check with the 24 prompts: this way gives the same tokens, places and words
    o = other(R[x["id"]]); assert o["name"] == x["name"] and o["tokens"] == x["tokens"]
    for m in MAP:
        assert [[min(v, 41) for v in q] for q in o["models"][m]["place"]] == [[min(v, 41) for v in q] for q in x["models"][m]["place"]], (x["cue"], m)
        for t, l in enumerate(o["models"][m]["lists"]): assert l is None or [[z[0] for z in q] for q in l] == [[z[0] for z in q] for q in x["models"][m]["lists"][t]], (x["cue"], m, t)
S = [pack(x) for x in X]; lead = next(i for i, s in enumerate(S) if s["c"] == os.environ.get("P1_LEAD", "Red Sox")); S = [S[lead]] + S[:lead] + S[lead + 1:]; have = {x["id"] for x in X}; S += sorted((pack(other(r)) for r in R.values() if r["id"] not in have), key=lambda q: q["c"].lower()); assert len(S) == 60 and len({q["c"] for q in S}) == 60
f1 = lambda v: f"{v[0]:.1f} ({v[1]:.1f} to {v[2]:.1f})"; pi = lambda v: f"{100 * v[0]:.0f}% ({100 * v[1]:.0f} to {100 * v[2]:.0f})"; KD = rd(os.path.join(P1, "figures", "p1-related-kinds.json")); [O[m].__setitem__("satellites", KD[m]["first 40 words"]["satellite"]["share"]) for m in MAP]; a, b = O["7B"], O["13B"]; k1, k2 = "1. related words among ten, name, early", "1. related words among ten, last, early"; two = lambda t, k, f: [t, f(a[k]), f(b[k])]
T = [["All 60 prompts, early layers", "7B (layers 6 to 10)", "13B (layers 7 to 12)"], two("Related words among ten, at the cue", k1, f1), two("Related words among ten, at the last word", k2, f1), ["Planets that the judges call related (all layers)", pi(a["2. planet, all layers"]["related"]), pi(b["2. planet, all layers"]["related"])], ["Moons that the judges call related (all layers)", pi(a["2. moon, all layers"]["related"]), pi(b["2. moon, all layers"]["related"])], two("Related words that are satellites (first 40 words at the cue)", "satellites", lambda v: f"{v[0]:.0f}% ({v[1]:.0f} to {v[2]:.0f})"), ["Control words that the judges call related", pi(O["control words related"]), "same words"], two("Related words in the center (places 1 to 10)", "3. share related, center", pi), two("Related words in the periphery (places 11 to 40)", "3. share related, periphery", pi), two("No related word in the center: the periphery shows one", "4. periphery contains a related word", pi)]
D = dict(s=S, early={m: O[m]["early layers"] for m in MAP}, third={"7B": 11, "13B": 13}, curve={m: {w: [round(v["close"] + v["medium"], 2) for v in O[m]["by layer"][w]] for w in ("name", "last")} for m in MAP}, table=T); tx = os.path.join(P1, "scripts", "p1_words_page_texts.json"); TX = rd(tx) if os.path.exists(tx) else {}; h = open(os.path.join(P1, "scripts", "p1_words_page.html"), encoding="utf8").read()
if PREV: TX = dict(H1="Preview: words from 0 to 100", LEAD="The second judge (Fable) is still working. Until then, all scores come from one judge (Sonnet), and the numbers will change a little.", H2="All 60 prompts together", WHY="<p>The text follows when both judges are finished.</p>", FOOT="Preview, 27 December 2026. Models: OLMo-2-7B-Instruct and OLMo-2-13B-Instruct.")
for k in ("H1", "LEAD", "H2", "WHY", "FOOT"): assert h.count(f"<!--{k}-->") == 1; h = h.replace(f"<!--{k}-->", TX.get(k, f"[{k}: text follows]"))
js = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"); assert h.count("/*DATA*/") == 1; out = os.path.join(P1, "Words from 0 to 100 - PREVIEW (all tokens).html") if PREV else os.path.join(C, "words-test.html") if TEST else os.path.join(P1, "Words from 0 to 100.html"); open(out, "w", encoding="utf8").write(h.replace("/*DATA*/", js))
if not TEST: w = os.path.join(P1, "web", "words-from-0-to-100"); os.makedirs(w, exist_ok=True); open(os.path.join(w, "data.json"), "w", encoding="utf8").write(js.replace("<\\/", "</")); q = "<script>\nconst D=/*DATA*/;"; assert h.count(q) == 1; open(os.path.join(w, "index.html"), "w", encoding="utf8").write(h.replace(q, '<script type="module">\nconst D=await fetch("data.json").then(r=>r.json());'))
print(os.path.basename(out), f"{os.path.getsize(out) / 1e6:.2f} MB | words without a score so far: {miss}")

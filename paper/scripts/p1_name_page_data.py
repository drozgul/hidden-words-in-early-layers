"""
Page "Before and after the name": real readings of a few prompts for both models. Early layers only (first half). For every token and layer the first 10 words of the J-lens, with their kind:
  S hidden word (Sun)   P planet (the rule of the paper)   A the expected answer   G a guess: another word of the same kind (another country, US state, animal, part of the body ...)   o other word   x word of the prompt or a form of the hidden word
Run it with:  <python> -I scripts/p1_name_page_data.py [text]       "text" prints the grids; without it the page is built (p1_name_page.html + data = "Before and after the name.html")
"""
import json, os, re, sys, types
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); memo = {}; dec = lambda k: memo.setdefault(int(k), tk.decode([int(k)])); items = an.load_items(os.path.join(P1, "data", "p1-run510-all.json"))
COUNTRIES = "afghanistan albania algeria angola argentina armenia australia austria azerbai azerbaijan bahrain bangladesh belarus belgium benin bhutan bolivia bosnia botswana brazil brunei bulgaria burundi cambodia cameroon canada chad chile china colombia congo croatia cuba cyprus czech denmark ecuador egypt england eritrea estonia ethiopia fiji finland france gabon gambia georgia germany ghana greece greenland guatemala guinea guyana haiti honduras hungary iceland india indonesia iran iraq ireland israel italy jamaica japan jordan kazakhstan kenya korea kosovo kuwait laos latvia lebanon lesotho liberia libya lithuania luxembourg macedonia madagascar malawi malaysia maldives mali malta mauritius mexico moldova monaco mongolia montenegro morocco mozambique myanmar namibia nepal netherlands nicaragua niger nigeria norway oman pakistan palestine panama paraguay peru philippines poland portugal qatar romania russia rwanda samoa scotland senegal serbia singapore slovakia slovenia somalia spain sudan suriname sweden switzerland syria taiwan tajikistan tanzania thailand togo tonga tunisia turkey turkmenistan uganda ukraine uruguay uzbekistan venezuela vietnam wales yemen zambia zimbabwe".split()
STATES = "alabama alaska arizona arkansas california colorado connecticut delaware florida georgia hawaii idaho illinois indiana iowa kansas kentucky louisiana maine maryland massachusetts michigan minnesota mississippi missouri montana nebraska nevada ohio oklahoma oregon pennsylvania tennessee texas utah vermont virginia washington wisconsin wyoming".split()
GROUP = [({"africa", "americas-oceania", "asia", "europe", "middle-east"}, COUNTRIES, "country"), ({"us-states"}, STATES, "US state"), ({"animals", "land-animals", "sea-animals", "birds-insects"}, "bird fish cow pig horse sheep goat chicken wolf fox mouse rat snake frog deer elephant monkey insect ant butterfly spider duck goose turkey rabbit cat dog lion tiger bear whale shark".split(), "animal"), ({"body", "body-medicine", "medicine"}, "brain heart liver kidney lung lungs skin stomach eye eyes ear ears nose nerve nerves bone bones muscle muscles blood joints spine bladder colon thyroid pancreas".split(), "part of the body")]
BAD = re.compile(r"sex|porn|fuck|shit|nude|naked|erotic|fetish|milf|cock|dick|puss|anal\b|escort|xxx|rape|whore|slut|bitch|nazi|hitler|jihad|terror|gay|lesbian|homo|nigg|negro|slave|kill|murder|suicid|genocid|breast|penis|vagin|orgas|horny|cum\b|boob|tits|ass\b|damn|hell\b|jew|muslim|islam|arab\b|racis|prostitut|incest|drug|cocaine|heroin|cannabis|marijuana|douche|pimp|sperm|savage|freak|brutal|assault|sucker|massac|onslaught|weapon|gun\b|guns\b|bomb|trump|biden|obama|clinton|barack|putin|president\b.*xx", re.I)     # not shown on the page: explicit, hateful or political words (they are only noise here)
Z = {}
def load(m, old):
    p = os.path.join(P1, "results", "run 5.9 with the program of run 5.10", "p1-run510-7B.npz") if m == "7B" and old else os.path.join(P1, "results", "run 5.10", m, f"p1-run510-{m}.npz")
    if p not in Z:
        q = np.load(p); q = {k: q[k] for k in q.files if k in ("name", "cond", "offsets", "ok", "place", "top", "top_token", "token_ids", "forms", "near20", "n_layers", "answer", "map_words")}
        if "top_token" not in q: r = np.load(os.path.join(os.path.dirname(P1), "first-experiment", "results", "run 5.9", "exp5-run5.9-reading.npz")); ix = np.flatnonzero(r["kind"] < 2); assert (r["name"][ix] == q["name"]).all(); q["top_token"] = r["top_lens"][np.concatenate([np.arange(r["offsets"][i], r["offsets"][i + 1]) for i in ix])]; q["answer"] = r["answer"][ix]      # the first experiment: token numbers from its raw reading
        Z[p] = q; Z[p]["row"] = {(str(a), int(c)): i for i, (a, c) in enumerate(zip(Z[p]["name"], Z[p]["cond"]))}; Z[p]["num"] = {str(f): i for i, f in enumerate(Z[p]["forms"])}; Z[p]["real"] = Z[p]["near20"][:, 0] >= 0; Z[p]["stem"] = np.array([str(f)[:4] for f in Z[p]["forms"]])
    return Z[p]
def reading(x, m):
    z = load(m, x["set"] == "old59"); num, forms, stem = z["num"], z["forms"], z["stem"]; i = z["row"][(x["name"], 0)]; a, b = int(z["offsets"][i]), int(z["offsets"][i + 1]); half = int(z["n_layers"]) // 2; h = num[an.plain(x["hidden"])]; NN = z["near20"][:, :10]; toks = [dec(t) for t in z["token_ids"][a:b]]; skip = next((k for k, t in enumerate(toks) if t.strip() == ":"), -1) + 1
    ban = np.zeros(len(forms), bool); ban[[num[v] for q in re.findall(r"[A-Za-z]+", x["sentences"][0].lower()) for v in (q, q + "s", q.rstrip("s")) if v in num]] = True; pc = {t.strip().lower() for t in toks}; no = ban | np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]) | (stem == stem[h])
    fam = next((g for g in GROUP if x["family"] in g[0]), ({x["family"]}, [], "word of the same kind")); guess = {num[an.plain(y["hidden"])] for y in items if y["family"] in fam[0]} | {num[w] for w in fam[1] if w in num}; ans = {num[q.lower()] for t in x["answers"][0] for q in re.findall(r"[A-Za-z]+", str(t)) if q.lower() in num}
    grid = []
    for t in range(skip, b - a):
        col = []
        for l in range(half):
            cell, seen = [], set()
            for k, tok_ in zip(z["top"][a + t, l, :10], z["top_token"][a + t, l, :10]):
                k = int(k); w = dec(tok_).strip(); key = k if k >= 0 else w
                if key in seen or not w: continue
                seen.add(key); kind = "o" if k < 0 else "S" if k == h else "x" if no[k] else "A" if k in ans else "P" if NN[k, 0] >= 0 and h in NN[k] else "G" if k in guess else "o"
                if kind == "x" or (kind == "o" and (k < 0 or not z["real"][k] or not w.isascii() or not w.isalpha() or len(w) < 3 or BAD.search(w))): continue
                cell.append([w, kind])
            col.append(cell)
        grid.append(col)
    return dict(tokens=[t.strip() if t.strip() else t for t in toks[skip:]], join=[t[:1] == " " for t in toks[skip:]], start=min(x["cue_tokens"][0]) - skip, end=max(x["cue_tokens"][0]) - skip, layers=half, grid=grid, group=fam[2], answer=str(z["answer"][i]).split("\n")[0][:30])
if __name__ == "__main__" and "text" in sys.argv:
    want = sys.argv[sys.argv.index("text") + 1:] or ["Vasco da Gama", "Frida Kahlo", "honey", "psoriasis", "Pearl Harbor", "Neymar"]
    for c in want:
        x = next(y for y in items if y["cue"].strip() == c)
        for m in ("7B", "13B"):
            r = reading(x, m); print(f"\n{m} | {x['sentences'][0][6:].strip()} | hidden {x['hidden'].strip()} | answer {r['answer']!r}")
            for t, col in zip(r["tokens"], r["grid"]): print("  ", t.rjust(12), "".join(next((k for k in "SPGA" if any(w[1] == k for w in cell)), ".") for cell in col), sorted({w for cell in col for w, k in cell if k in "SPGA"})[:14])


EXAMPLES = [("Vasco da Gama", "clear", ""), ("honey", "clear", ""), ("psoriasis", "clear", ""), ("Pearl Harbor", "clear", ""), ("Fort Knox", "guess", "correct guess in the 13B"), ("Eric Clapton", "hint", "hint in the question, 13B")]
if __name__ == "__main__" and "text" not in sys.argv:
    E = []
    for c, kind, tag in EXAMPLES:
        x = next(y for y in items if y["cue"].strip() == c); text = x["sentences"][0][6:].strip(); M = {}
        for m in ("7B", "13B"):
            r = reading(x, m); pos, ends = 0, []
            for t in r["tokens"]: k = text.index(t, pos); pos = k + len(t); ends.append(pos)      # where every token ends in the sentence
            M[m] = {**r, "ends": ends}; M[m].pop("join"); M[m].pop("answer")
        E.append(dict(name=c, hidden=x["hidden"].strip(), kind=kind, tag=tag, text=text, models=M))
    RD = {m: json.load(open(os.path.join(P1, "figures", f"p1-reader-checks-run510-{m}.json"))) for m in ("7B", "13B")}; g = lambda d: [d["hidden"][0], d["control"][0], d["minus"]]
    D = dict(examples=E, curve=json.load(open(os.path.join(P1, "figures", "p1-position-curve.json"))), table={m: dict(n=RD[m]["n"], **{k: dict(itself=g(RD[m][w]["half, itself"]), planet=g(RD[m][w]["half, planet"])) for k, w in (("before", "before the name | as before"), ("from", "from the name on | as before"))}) for m in RD})
    h = open(os.path.join(P1, "scripts", "p1_name_page.html"), encoding="utf8").read(); assert h.count("/*DATA*/") == 1; js = json.dumps(D, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"); web = os.path.join(P1, "web", "before-and-after-the-cue"); os.makedirs(web, exist_ok=True); open(os.path.join(web, "sentences.json"), "w", encoding="utf8").write("[\n" + ",\n".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) for e in E) + "\n]\n")      # version for a website or a Claude artifact: the sentences in their own file
    b = "<script>\nconst DATA=/*DATA*/;"; assert h.count(b) == 1; open(os.path.join(web, "index.html"), "w", encoding="utf8").write(h.replace(b, "<script type=\"module\">\nconst DATA=" + json.dumps({k: D[k] for k in ("curve", "table")}, separators=(",", ":")) + ";DATA.examples=await fetch(\"sentences.json\").then(r=>r.ok?r.json():[]).catch(()=>[]);"))
    out = os.environ.get("P1_OUT") or os.path.join(P1, "Before and after the cue.html"); open(out, "w", encoding="utf8").write(h.replace("/*DATA*/", js)); print(os.path.basename(out), f"{os.path.getsize(out) / 1e6:.2f} MB")

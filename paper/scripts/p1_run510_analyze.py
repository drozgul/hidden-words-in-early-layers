"""
Paper 1, run 5.10: the fixed rules and the analysis ("Run 5.10 - test plan (DRAFT 3)"). Main analysis: the J-lens. The same program reads the R-lens for the later paper (reader "R").
Reads   data/p1-run510-all.json                       the prompts (made before the freeze)
        <run folder>/p1-run510-<model>.npz            what the lens shows, from the notebook (model = 7B or 13B)
Words   shown = in the top 10 at some token of the prompt; early = first half of the layers (7B: 0-15, 13B: 0-19); first third = 7B 0-10, 13B 0-12
        planet = a shown word that has the hidden word among its 10 nearest words on the word map of the model. Left out: words of the prompt, pieces of them (same first 4 letters), other forms of the hidden word
        control words = the hidden words of the other right facts of the same topic, counted in the same way in the same prompt
Main tests (facts whose own prompt is answered right without help):
  1  hidden word itself, early: minus control words          pass: at least 30 points and the 99% interval above 0
  2  planet, early: minus control words                      pass: at least 20 points and the 99% interval above 0
  3  itself or planet, first third: minus control words      pass: at least 20 points and the 99% interval above 0
  4  (arrives own - arrives twin) - (at the name own - twin)  pass: at least 20 points and the 99% interval above 0       (test A of DRAFT 2)
  5  at the name, own - twin                                 pass: the 95% interval inside -10 to +10 points              (test B)
  6  hidden word arrives - share of its planets that arrive  pass: at least 20 points and the 99% interval above 0       (test C; hidden word and a planet at the name)
For the later R-lens paper (7B only): R1 hidden word itself, first third, R-lens minus J-lens: at least 5 points and the 99% interval above 0;  R2 test 2 with the R-lens
Intervals: bootstrap over topics, 10,000 draws, paired within the fact.
Run it with:  <python> -I scripts/p1_run510_analyze.py <model> "<run folder>" [data/p1-run510-all.json] [R]
"""
import json, os, re, sys
import numpy as np

SHOWN, MIN_N = 10, 100
PLACES = ("africa", "americas-oceania", "asia", "europe", "middle-east", "us-cities", "us-states", "world-cities")
OWN, TWIN, NAMED = 0, 1, 2


def halves(n): return slice(0, n // 2), slice(n // 2, n - 1)                                     # first half (states 0 to n/2 - 1); second half (n/2 to n - 2, the last layer that the lens reads)
def third(n): return slice(0, round(n / 3))                                                       # 7B: layers 0 to 10; 13B: layers 0 to 12
def plain(s): return re.sub(r"[^a-z]", "", s.lower())


def interval(v, topic, level, seed=510, draws=10000):
    v, topic = np.asarray(v, float), np.asarray(topic)
    if len(v) == 0: return [float("nan")] * 3
    T = np.unique(topic); s = np.array([[v[topic == t].sum(), (topic == t).sum()] for t in T], float)
    q = np.random.default_rng([seed, len(v)]).integers(0, len(T), (draws, len(T))); b = s[q, 0].sum(1) / s[q, 1].sum(1); a = (100 - level) / 2
    return [round(100 * float(k), 1) for k in (v.mean(), np.percentile(b, a), np.percentile(b, 100 - a))]


def facts_table(z, items, decode, reader=""):
    """one row per fact answered right. decode: token number -> its letters (for the pieces of the prompt)"""
    n = int(z["n_layers"]); first, second = halves(n); forms = [str(f) for f in z["forms"]]; num = {f: i for i, f in enumerate(forms)}; stem = np.array([f[:4] for f in forms]); NN = z["near20"][:, :10]; on_map = NN[:, 0] >= 0
    row = {(str(m), int(c)): i for i, (m, c) in enumerate(zip(z["name"], z["cond"]))}; off, place, top = z["offsets"], z["place" + reader], z["top" + reader][:, :, :SHOWN]; rows = []
    for x in items:
        if (x["name"], OWN) not in row or z["ok"][row[(x["name"], OWN)]] != 1: continue
        h = num[plain(x["hidden"])]; d = dict(name=x["name"], topic=x["family"], set=x["set"], older_cue=x.get("older_cue", False), flags=[k for k in x.get("flags", []) if k in ("direct", "pointer", "twin_needs")], h=h)
        ans = np.zeros(len(forms), bool); ans[[num[q.lower()] for a in x["answers"] for t in a for q in re.findall(r"[A-Za-z]+", str(t)) if q.lower() in num]] = True
        for c in range(len(x["sentences"])):
            i = row[(x["name"], c)]; a, b = off[i], off[i + 1]; cue = x["cue_tokens"][c]; P, L = place[a:b], top[a:b]; ban = np.zeros(len(forms), bool)
            for q in re.findall(r"[A-Za-z]+", x["sentences"][c].lower()):
                for v in (q, q + "s", q.rstrip("s")):
                    if v in num: ban[num[v]] = True
            pc = {decode(int(t)).strip().lower() for t in z["token_ids"][a:b]}; ban |= np.isin(stem, [w[:4] for w in pc if w.isalpha() and w in num]); ban[h] = False; no = ban | (stem == stem[h])
            e = {}
            for lab, ly in (("half", first), ("third", third(n))):
                w = np.unique(L[:, ly]); w = w[w >= 0]; src = w[~no[w] & on_map[w]]; near = np.unique(NN[src]); e[lab] = (set(w[~ban[w]].tolist()), set(near[(near >= 0) & ~ban[near]].tolist()))
            e["last"] = bool((P[-1][first] <= SHOWN).any())
            up = np.unique(L[cue][:, first]); up = up[up >= 0]; up = up[~no[up] & on_map[up] & ~ans[up]]; last = set(L[-1][second].ravel().tolist()); isp = (NN[up] == h).any(1) if len(up) else np.zeros(0, bool)
            d[c] = dict(ok=int(z["ok"][i]), up=bool((P[cue][:, first] <= SHOWN).any()), arr=bool((P[-1][second] <= SHOWN).any()), planets=[int(k) in last for k in up[isp]], other=[int(k) in last for k in up[~isp]], early=e, cue_by_layer=(P[cue] <= SHOWN).any(0), last_by_layer=P[-1] <= SHOWN)
        rows.append(d)
    return rows


def early(rows, c, lab):
    """per fact: itself, planet, either for the hidden word, and the mean over the control words of the same topic"""
    t = np.array([d["topic"] for d in rows]); H = np.array([d["h"] for d in rows]); out = np.full((len(rows), 2, 3), np.nan)
    for i, d in enumerate(rows):
        s, p = d[c]["early"][lab]; f = lambda k: (k in s, k in p, k in s or k in p); out[i, 0] = f(int(H[i])); ctl = [int(H[j]) for j in np.flatnonzero((t == t[i]) & (H != H[i]))]
        if ctl: out[i, 1] = np.mean([f(k) for k in ctl], 0)
    return out, t


def analyse(rows, say):
    t = np.array([d["topic"] for d in rows]); g = lambda c, k: np.array([bool(d[c][k]) for d in rows], float); R = {"n": len(rows), "topics": int(len(np.unique(t)))}; enough = len(rows) >= MIN_N
    if len(rows) == 0: return R
    f = lambda v: f"{v[0]:+.1f} ({v[1]:+.1f} to {v[2]:+.1f})"; h = lambda v: f"{v[0]:.1f}% ({v[1]:.1f} to {v[2]:.1f})"; mark = lambda b: ("PASS" if b else "NOT PASSED") if enough else "NOT INTERPRETED (too few facts)"; say(f"  {R['n']} facts, {R['topics']} topics")
    E = {(lab, c): early(rows, c, lab)[0] for lab in ("half", "third") for c in (OWN, TWIN)}
    for lab in ("half", "third"):
        for k, w in enumerate(("itself", "planet", "either")):
            v = E[lab, OWN]; ok = ~np.isnan(v[:, 1, k]); R[f"{lab}, {w}"] = dict(hidden=interval(v[:, 0, k], t, 95), control=interval(v[ok, 1, k], t[ok], 95), minus=interval((v[:, 0, k] - v[:, 1, k])[ok], t[ok], 99), not_needed=interval(E[lab, TWIN][:, 0, k], t, 95), n_control=int(ok.sum()))
    R["half, itself at the last token"] = interval([d[OWN]["early"]["last"] for d in rows], t, 95)
    v = E["half", OWN]; q = (v[:, 0, 0] == 0) & ~np.isnan(v[:, 1, 1]); R["not shown itself: planet"] = dict(n=int(q.sum()), hidden=interval(v[q, 0, 1], t[q], 95), control=interval(v[q, 1, 1], t[q], 95), minus=interval((v[:, 0, 1] - v[:, 1, 1])[q], t[q], 95))
    up, arr = np.stack([g(OWN, "up"), g(TWIN, "up")], 1), np.stack([g(OWN, "arr"), g(TWIN, "arr")], 1)
    for k, w in (("at the name, needed", up[:, 0]), ("at the name, not needed", up[:, 1]), ("last token, needed", arr[:, 0]), ("last token, not needed", arr[:, 1]), ("last token, difference", arr[:, 0] - arr[:, 1])): R[k] = interval(w, t, 95)
    S = [d for d in rows if d[OWN]["up"] and d[OWN]["planets"] and d[OWN]["other"]]; ts = np.array([d["topic"] for d in S]); pl = np.array([d[OWN]["arr"] for d in S], float); mo = np.array([np.mean(d[OWN]["planets"]) for d in S], float)
    T4, T5, T6 = interval((arr[:, 0] - arr[:, 1]) - (up[:, 0] - up[:, 1]), t, 99), interval(up[:, 0] - up[:, 1], t, 95), interval(pl - mo, ts, 99); T1, T2, T3 = R["half, itself"]["minus"], R["half, planet"]["minus"], R["third, either"]["minus"]
    ok = lambda v, bar: bool(enough and v[0] >= bar and v[1] > 0); P = [ok(T1, 30), ok(T2, 20), ok(T3, 20), ok(T4, 20), bool(enough and T5[1] > -10 and T5[2] < 10), bool(ok(T6, 20) and len(S) >= MIN_N // 2)]; R["tests"], R["pass"] = [T1, T2, T3, T4, T5, T6], P; R["test 6"] = dict(n=len(S), hidden=interval(pl, ts, 95), planets=interval(mo, ts, 95))
    say(f"  TEST 1  hidden word itself, early:        {h(R['half, itself']['hidden'])}, control words {h(R['half, itself']['control'])}, {f(T1)}   {mark(P[0])}"); say(f"  TEST 2  planet, early:                    {h(R['half, planet']['hidden'])}, control words {h(R['half, planet']['control'])}, {f(T2)}   {mark(P[1])}"); say(f"  TEST 3  itself or planet, first third:    {h(R['third, either']['hidden'])}, control words {h(R['third, either']['control'])}, {f(T3)}   {mark(P[2])}")
    say(f"  TEST 4  the need matters more at the end: at the name {R['at the name, needed'][0]:.1f}% and {R['at the name, not needed'][0]:.1f}%, last token {R['last token, needed'][0]:.1f}% and {R['last token, not needed'][0]:.1f}%, {f(T4)}   {mark(P[3])}"); say(f"  TEST 5  at the name equally often:        {f(T5)}   {mark(P[4])}")
    say(f"  TEST 6  hidden word against its planets, n {len(S)}: {R['test 6']['hidden'][0]:.1f}% and {R['test 6']['planets'][0]:.1f}%, {f(T6)}   {mark(P[5])}")
    say(f"  itself or planet, early: {h(R['half, either']['hidden'])}, control words {h(R['half, either']['control'])}; not needed {h(R['half, either']['not_needed'])} | itself at the last token, early: {h(R['half, itself at the last token'])}")
    r = R["not shown itself: planet"]; say(f"  hidden word not shown itself, n {r['n']}: a planet in {h(r['hidden'])}, control words {h(r['control'])}")
    N = [d for d in rows if NAMED in d]
    if N:
        tn = np.array([d["topic"] for d in N]); a, u = (np.array([[d[c][k] for c in (OWN, TWIN, NAMED)] for d in N], float) for k in ("arr", "up")); R["named twin"] = dict(n=len(N), at_the_name=interval(u[:, 2], tn, 95), last_token=interval(a[:, 2], tn, 95), minus_plain_twin=interval(a[:, 2] - a[:, 1], tn, 95), own_minus_named=interval(a[:, 0] - a[:, 2], tn, 95)); say(f"  named twin: last token {h(R['named twin']['last_token'])}; named - plain twin {f(R['named twin']['minus_plain_twin'])}; own - named twin {f(R['named twin']['own_minus_named'])}")
    for c, lab in ((OWN, "needed"), (TWIN, "not needed")): Q = [d for d in rows if d[c]["other"]]; R[f"other words at the name, {lab}: arrive"] = interval([np.mean(d[c]["other"]) for d in Q], [d["topic"] for d in Q], 95); R[f"a planet at the name, {lab}"] = interval([bool(d[c]["planets"]) for d in rows], t, 95)
    R["by layer"] = {f"{w}, {lab}": [round(100 * float(k), 1) for k in np.mean([d[c][w] for d in rows], 0)] for c, lab in ((OWN, "needed"), (TWIN, "not needed")) for w in ("cue_by_layer", "last_by_layer")}
    return R


def load_items(path): return json.load(open(path, encoding="utf8"))["items"]


def main(model, run, path, reader="", decode=None):
    if decode is None:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "OLMo-2-7B tokenizer", "tokenizer.json")); decode = lambda k: tk.decode([k])             # the same tokenizer for both models
    items = load_items(path); z = {k: v for k, v in np.load(os.path.join(run, f"p1-run510-{model}.npz")).items()}; out, lines = {}, []; tag = "-R" if reader else ""

    def say(s=""): lines.append(s); print(s)
    rows = facts_table(z, items, decode, "_R" if reader else ""); n = int(z["n_layers"]); say(f"RUN 5.10 · OLMo-2-{model}-Instruct · {'R-lens (for the later paper)' if reader else 'J-lens'} · {n} layers · first half: layers 0 to {n // 2 - 1}, first third: layers 0 to {round(n / 3) - 1}"); asked = {(str(a), int(c)) for a, c in zip(z["name"], z["cond"])}; cnt = {s: sum(x["set"] == s and (x["name"], OWN) in asked for x in items) for s in ("new", "old59")}
    say(f"asked: {cnt['new']} new facts, {cnt['old59']} facts of run 5.9; own prompt answered right: {len(rows)}\n\nMAIN RESULT"); out["main"] = analyse(rows, say)
    for lab, keep in (("new facts only", lambda d: d["set"] == "new"), ("facts of run 5.9 only", lambda d: d["set"] == "old59"), ("without names from older runs", lambda d: not d["older_cue"]), ("without the flags direct, pointer and twin_needs", lambda d: not d["flags"]), ("twin answered right, too", lambda d: d[TWIN]["ok"]), ("places", lambda d: d["topic"] in PLACES), ("all other topics", lambda d: d["topic"] not in PLACES), ("at the name in both prompts", lambda d: d[OWN]["up"] and d[TWIN]["up"])):
        S = [d for d in rows if keep(d)]
        if S and len(S) < len(rows): say(f"\n{lab.upper()} (description)"); out[lab] = analyse(S, say)
    if "block" in z and not reader:
        at = {str(m): i for i, m in enumerate(z["block_name"])}; B = z["block"]; second = halves(n)[1]; use = [(d, at[d["name"]]) for d in rows if d["name"] in at and z["block_room"][at[d["name"]]]]; hit = np.array([(B[i][:, second] <= SHOWN).any(1) for _, i in use], bool).reshape(-1, 3); base = hit[:, 0]; t = np.array([d["topic"] for d, _ in use], str)[base]; lost = 1.0 - hit[base][:, 1:3]
        out["block"] = dict(n=int(base.sum()), cue=interval(lost[:, 0], t, 95), control=interval(lost[:, 1], t, 95), difference=interval(lost[:, 0] - lost[:, 1], t, 99)); say(f"\nBLOCKED NAME (repeats test 2 of run 5.9; description), n {int(base.sum())}: hidden word lost at the last token {out['block']['cue'][0]:.1f}%, control {out['block']['control'][0]:.1f}%, difference {out['block']['difference']}")
    if reader:                                                               # for the later paper: the R-lens against the J-lens in the same prompts
        rj = facts_table(z, items, decode, ""); assert [d["name"] for d in rj] == [d["name"] for d in rows]; out["R minus J"] = {}; say("\nR-LENS MINUS J-LENS, same prompts (points, 99% interval)")
        for lab, name in (("third", "first third"), ("half", "first half")):
            (vr, t), (vj, _) = early(rows, OWN, lab), early(rj, OWN, lab)
            for k, w in enumerate(("itself", "planet", "either")): d = interval(vr[:, 0, k] - vj[:, 0, k], t, 99); q = ~np.isnan(vr[:, 1, k]); c = interval((vr[:, 1, k] - vj[:, 1, k])[q], t[q], 99); out["R minus J"][f"{lab}, {w}"] = dict(hidden=d, control=c); say(f"  {name}, {w}: hidden word {d[0]:+.1f} ({d[1]:+.1f} to {d[2]:+.1f}), control words {c[0]:+.1f} ({c[1]:+.1f} to {c[2]:+.1f})")
        d = out["R minus J"]["third, itself"]["hidden"]; out["pass R1"], out["pass R2"] = bool(len(rows) >= MIN_N and d[0] >= 5 and d[1] > 0), out["main"]["pass"][1] if len(rows) else False; say(f"  TEST R1  the R-lens shows the hidden word itself more often in the first third: {'PASS' if out['pass R1'] else 'NOT PASSED'}\n  TEST R2  planets, early, with the R-lens (test 2): {'PASS' if out['pass R2'] else 'NOT PASSED'}")
    json.dump(out, open(os.path.join(run, f"p1-run510-{model}{tag}-tests.json"), "w"), indent=1); open(os.path.join(run, f"p1-run510-{model}{tag}-analysis.txt"), "w").write("\n".join(lines) + "\n")
    return out


if __name__ == "__main__":
    A = [a for a in sys.argv[1:] if a != "R"]; main(A[0], A[1], A[2] if len(A) > 2 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "p1-run510-all.json"), "R" if "R" in sys.argv[1:] else "")

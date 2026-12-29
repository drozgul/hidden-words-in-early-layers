"""
Exp #5 run 5.9 ("Exp5 - Run 5.9 preregistration.md"): the fixed rules (the finder, the rivals, the control group) and the analysis. The notebook imports the rules from this file, so
the run and the analysis use the same code.
Files of the run (in its folder):   exp5-run5.9-reading.npz   the average J-lens at every word of every prompt, layers 0-30, first 40 tokens; the logit lens, layers 0-15; the answers
                                    exp5-run5.9-blocks.npz    places of the hidden word and of the finder's first 10 words at the last word under every block; the answers under the blocks
                                    exp5-run5.9-checks.json   V1, V3
Made before the freeze (data/):     exp5-run59-facts.json, exp5-run59-older-facts.json, exp5-run59-words.npz (words, rarity weights, thesaurus)
Run it with:   <python> -I scripts/exp5_run59_analyze.py "<folder of the run>" "<output folder>" ["<data folder>"]
"""
import itertools
import json
import os
import re
import sys

import numpy as np

N_OLD = 389                                            # older facts behind the rarity weights
LAST_LAYERS = (2, 5, 8, 10, 12, 15, 20, 30)            # the finder is fixed at layers 0-15; the others are descriptions (0-10 is the named one)
TOP = 40
ARRIVE = slice(16, 31)                                 # "arrives": top 10 at the last word in some layer 16-30
SHOWN = 10
NEVER = 10 ** 6
BLOCK_FROM = 14                                        # the block: attention of the model's blocks 14-31 (block 14 turns the state of layer 14 into that of layer 15)
PLACES = ("africa", "americas-oceania", "asia", "europe", "middle-east", "us-cities", "us-states", "world-cities")      # all other topics are "the rest"
WINDOWS = [(a, a + 3) for a in range(0, 32, 4)] + [(14, 21)]


# ------------------------------------------------------------------------------------------------------------------------------------------------ the rules
def plain(s):
    return re.sub(r"[^a-z]", "", s.lower())


def token_form(text):
    """the letters of a token in lower case; "" for tokens with other characters than letters or with fewer than 3 letters"""
    w = plain(text) if re.fullmatch(r"\s?[A-Za-z]+", text) else ""
    return w if len(w) >= 3 else ""


def clean_answer(s):
    return " " + re.sub(r"[\W_]+", " ", s.lower()).strip() + " "


def is_right(written, answers):
    """right = one of the accepted answers stands in the model's next 8 tokens (as in runs 5.4 to 5.8)"""
    return int(any(clean_answer(a) in clean_answer(written) for a in answers))


class Rules:
    """words = data/exp5-run59-words.npz: forms (the words), lut (token -> word, -1 = none), whole (a token with these letters begins with a space), df_lens (older facts in whose lists a
    word appears, per last layer), near_of / near (tokens of the prompts and their 40 nearest real words in the plain word table, its middle taken out: the thesaurus of test 1a), near_old (its first version, with filler
    tokens), df_thes, df_thes_cue, df_thes_old (the same counts for the three thesaurus lists)"""

    def __init__(self, words):
        self.forms = [str(x) for x in words["forms"]]
        self.at = {w: k for k, w in enumerate(self.forms)}
        self.lut, self.whole, self.df = words["lut"], words["whole"], words["df_lens"]
        self.near, self.near_old = ({int(t): n for t, n in zip(words["near_of"], words[k])} if k in words else {} for k in ("near", "near_old"))
        self.df_thes = {k: words[n] for k, n in (("all", "df_thes"), ("cue", "df_thes_cue"), ("old", "df_thes_old")) if n in words}
        self.tokens_of = {}
        for t, k in enumerate(self.lut):
            if k >= 0:
                self.tokens_of.setdefault(int(k), []).append(t)

    def _ban(self, W, prompt):
        for q in re.findall(r"[A-Za-z]+", prompt):                                      # words of the prompt, their plural and singular
            q = q.lower()
            for v in (q, q + "s", q.rstrip("s")):
                if v in self.at:
                    W[self.at[v]] = 0
        return W

    def weights(self, lists, prompt):
        """steps 1, 2 and 4: lists = tokens of the prompt x layers x 40 token ids; every word gets the sum of 1/place"""
        k = self.lut[lists]
        w = np.broadcast_to(1 / np.arange(1, lists.shape[-1] + 1), k.shape)
        return self._ban(np.bincount(k[k >= 0], w[k >= 0], minlength=len(self.forms)), prompt)

    def score(self, lists, prompt, last=15, df=None):
        """step 3: times how rare the word is in the older facts' lists"""
        df = self.df[:, LAST_LAYERS.index(last)] if df is None else df
        return self.weights(lists[:, :last + 1], prompt) * np.log(N_OLD / np.maximum(df, 1))

    def thesaurus_weights(self, ids, prompt, which="all", cue=()):
        near = self.near_old if which == "old" else self.near
        W = np.zeros(len(self.forms))
        for t in ([ids[c] for c in cue] if which == "cue" else ids):
            k = self.lut[near[int(t)]]
            np.add.at(W, k[k >= 0], (1 / np.arange(1, len(k) + 1))[k >= 0])
        return self._ban(W, prompt)

    def thesaurus(self, ids, prompt, which="all", cue=()):
        """the same rule with the 40 nearest words of every word of the prompt in the plain word table instead of the lens; which = all (test 1a), cue (only the cue's words) or old"""
        return self.thesaurus_weights(ids, prompt, which, cue) * np.log(N_OLD / np.maximum(self.df_thes[which], 1))

    def place(self, X, word):
        """step 5: the place of a word in the finder's list"""
        k = self.at.get(plain(word))
        return int((X > X[k]).sum()) + 1 if k is not None and X[k] > 0 else NEVER

    def first(self, X, n=10):
        o = np.argsort(-X, kind="stable")[:n]
        return [int(k) for k in o if X[k] > 0]

    def rivals(self, first, x):
        """test 3: the other words among the first 10, without the answers, pieces of words, and words with the same first 4 letters as the hidden word, an answer or a word of the prompt"""
        h = x["intermediates"][0]
        ban = {plain(q)[:4] for t in [x["prompt"], h, x["target"]] + list(x.get("also", [])) for q in re.findall(r"[^\W\d_]+", t)}
        return [k for k in first if k != self.at.get(plain(h)) and self.whole[k] and self.forms[k][:4] not in ban]


def control_group(att, cue, seed):
    """the group of words that is hidden in the control block. att = attention that every token of the prompt gets from the words after the cue (mean over the heads and the blocks 14-31, summed
    over these words, no block); cue = the cue's tokens. As many tokens as the cue, from the words before it, without "Fact:" and the first word (tokens 0-2); the group whose attention is
    closest to the cue's. More than 20,000 possible groups: 20,000 drawn with a fixed seed. None if there are too few words."""
    c = list(range(3, cue[0]))
    n = len(cue)
    if len(c) < n:
        return None
    import math
    if math.comb(len(c), n) <= 20000:
        G = np.array(list(itertools.combinations(c, n)))
    else:
        r = np.random.default_rng([59, seed])
        G = np.unique(np.sort(np.array([r.choice(c, n, replace=False) for _ in range(20000)]), axis=1), axis=0)
    return [int(k) for k in G[np.argmin(np.abs(att[G].sum(1) - att[cue].sum()))]]


# --------------------------------------------------------------------------------------------------------------------------------------------- the statistics
def interval(d, topic, seed, draws=8000, level=98.75):
    """mean of d with its interval: the topics are drawn again with replacement"""
    d = np.asarray(d, float)
    if len(d) == 0:
        return float("nan"), float("nan"), float("nan")
    t = np.unique(np.asarray(topic), return_inverse=True)[1]
    n = int(t.max()) + 1
    B = np.random.default_rng([5959, seed]).multinomial(n, np.ones(n) / n, draws)[:, t].astype(float)
    ok = B.sum(1) > 0
    b = (B[ok] * d).sum(1) / B[ok].sum(1)
    q = (100 - level) / 2
    return 100 * d.mean(), 100 * np.percentile(b, q), 100 * np.percentile(b, 100 - q)


def main(run, out, data):
    os.makedirs(out, exist_ok=True)
    L, RES = [], {}

    def say(s=""):
        L.append(s)
        print(s)

    js = lambda f: json.load(open(os.path.join(data, f)))["items"]
    F = {x["name"]: x for x in js("exp5-run59-facts.json")}
    O = {x["name"]: x for x in js("exp5-run59-older-facts.json")}
    R = Rules(dict(np.load(os.path.join(data, "exp5-run59-words.npz"))))
    r, b = (dict(np.load(os.path.join(run, f"exp5-run5.9-{k}.npz"))) for k in ("reading", "blocks"))
    checks = json.load(open(os.path.join(run, "exp5-run5.9-checks.json")))
    names, kind, off, top, topg, ids = [str(x) for x in r["name"]], r["kind"], r["offsets"], r["top_lens"], r["top_logit"], r["token_ids"]
    S = []                                                                               # one row per prompt: 0 = new fact, 1 = twin, 2 = older fact
    for i, n in enumerate(names):
        x = dict(F.get(n) or O[n])
        if kind[i] == 1:
            x["own_prompt"], x["prompt"], x["target"], x["also"] = x["prompt"], x["twin"], x["twin_target"], x["twin_also"]
        m, t = top[off[i]:off[i + 1]], ids[off[i]:off[i + 1]]
        h = x["intermediates"][0]
        X = R.score(m, x["prompt"])
        first = R.first(X)
        s = dict(name=n, kind=int(kind[i]), topic=x["family"], x=x, h=h, k=R.at.get(plain(h)), ok=int(r["answer_ok"][i]), X=X, first=first, place=R.place(X, h),
                 by_last={L_: R.place(R.score(m, x["prompt"], L_), h) for L_ in LAST_LAYERS}, thes=R.place(R.thesaurus(t, x["prompt"]), h),
                 thes2={k: R.place(R.thesaurus(t, x["prompt"], k, x["cue_tokens"]), h) for k in ("cue", "old")} if kind[i] != 1 else {}, written=str(r["answer"][i]), logit_lists=topg[off[i]:off[i + 1]])
        w = R.lut[m[:, :, :SHOWN]]                                                       # tokens x layers x first 10, as words
        s["arrives"] = bool((w[-1, ARRIVE] == s["k"]).any()) if s["k"] is not None else False
        s["rivals"] = R.rivals(first, x)
        s["riv_arrive"] = [bool((w[-1, ARRIVE] == q).any()) for q in s["rivals"]]
        s["lit"] = [float((w[:, 20:27] == q).any(2).sum(0).mean()) for q in [s["k"] if s["k"] is not None else -9] + s["rivals"]]
        S.append(s)
    new, twin, old = ([s for s in S if s["kind"] == k] for k in (0, 1, 2))
    right = [s for s in new if s["ok"]]
    say(f"RUN 5.9 · {len(new)} new facts ({len(right)} answered right: {100 * len(right) / len(new):.0f}%), {len(twin)} twins ({np.mean([s['ok'] for s in twin]) * 100:.0f}% answered right), "
        f"{len(old)} older facts ({sum(s['ok'] for s in old)} answered right again)")

    # --------------------------------------------------------------------------------------------------- validity
    say("\nVALIDITY (if one fails, the tests it belongs to are not interpreted)")
    V = {"V1": checks["V1_same_top25"] >= 0.97}
    say(f"  V1 same model and lens: top-25 lists at the last word of {checks['V1_n']} older facts agree with run 5.8 in {100 * checks['V1_same_top25']:.2f}% of the words (needed 97%): {'ok' if V['V1'] else 'FAILED'}")
    hit = lambda v: 100 * np.mean([p <= 10 for p in v])
    v2 = [hit([s["place"] for s in old if s["x"]["run"] == q]) for q in ("5.7", "5.8")]
    V["V2"] = abs(v2[0] - checks["V2_expected"][0]) <= 2 and abs(v2[1] - checks["V2_expected"][1]) <= 2
    say(f"  V2 the finder on the older facts: first 10 in {v2[0]:.1f}% (run 5.7) and {v2[1]:.1f}% (run 5.8); pilot {checks['V2_expected'][0]:.1f}% and {checks['V2_expected'][1]:.1f}%, +-2 points: {'ok' if V['V2'] else 'FAILED'}")
    V["V3"] = bool(checks["V3_identical_without_block"] and checks["V3_largest_blocked_weight"] == 0 and checks["V3_words_before_unchanged"])
    say(f"  V3 the blocking tool: empty block identical {checks['V3_identical_without_block']}; largest blocked weight {checks['V3_largest_blocked_weight']}; words before the readers unchanged "
        f"{checks['V3_words_before_unchanged']}: {'ok' if V['V3'] else 'FAILED'}")

    # --------------------------------------------------------------------------------------------------- the blocks: one row per fact (new and older)
    by = {(s["name"], s["kind"] != 1): s for s in S if s["kind"] != 1}
    C = {str(c): j for j, c in enumerate(b["cond"])}
    A = {str(c): j for j, c in enumerate(b["answer_cond"])}
    B = []
    for i, n in enumerate(str(x) for x in b["name"]):
        s = by[(n, True)]
        best = b["hid"][i][:, ARRIVE].min(1)                                             # best place at the last word in layers 16-30, per condition
        acc = [s["x"]["target"]] + list(s["x"]["also"])
        B.append(dict(s=s, room=bool(b["room"][i]), best=best, p=b["p_right"][i], keeps={c: is_right(str(b["answer"][i, j]), acc) for c, j in A.items()}, riv=b["riv"][i][:, ARRIVE].min(1), row=i))
    main_, ctrl = f"cue {BLOCK_FROM}-31 all", f"control {BLOCK_FROM}-31 all"
    lost = lambda q, c: float(q["best"][C[c]] > SHOWN)
    T2 = [q for q in B if q["s"]["ok"] and q["room"] and q["best"][C["none"]] <= SHOWN]
    drawn = [T2[i] for i in np.random.default_rng(594).permutation(len(T2))[:100]]
    v4 = sum(lost(q, "cue 0-31 all") for q in drawn)
    V["V4"] = v4 >= 50 * len(drawn) / 100
    say(f"  V4 the cue blocked from all later words in ALL layers: the hidden word is lost at the last word in {v4:.0f} of {len(drawn)} prompts (needed 50 of 100): {'ok' if V['V4'] else 'FAILED'}")
    RES["validity"] = {k: bool(v) for k, v in V.items()}

    # --------------------------------------------------------------------------------------------------- the four primary tests
    say("\nTHE FOUR PRIMARY TESTS (98.75% intervals; topics drawn again 8,000 times)")
    PART = {}

    def test(key, title, d, topic, need, seed, valid, extra=""):
        m, lo, hi = interval(d, topic, seed)
        PART[key] = (np.asarray(d, float), list(topic), seed)
        ok = m >= need and lo > 0
        RES[key] = dict(n=len(d), difference=m, lo=lo, hi=hi, needed=need, passed=bool(ok), valid=bool(valid))
        say(f"  {title}\n      n {len(d)}{extra}; difference {m:+.1f} points ({lo:+.1f} to {hi:+.1f}); needed {need} and an interval above 0: {'PASS' if ok else 'NOT PASSED'}{'' if valid else ' (NOT INTERPRETED: a validity condition failed)'}")
        return ok and valid                                                              # a test that is not interpreted cannot support a sentence

    top_ = lambda G: [s["topic"] for s in G]
    f_, t_ = np.array([s["place"] <= 10 for s in right], float), np.array([s["thes"] <= 10 for s in right], float)
    p1a = test("1a", "1a  the finder against the thesaurus", f_ - t_, top_(right), 20, 1, V["V1"] and V["V2"], f"; hidden word in the first 10: finder {100 * f_.mean():.1f}% "
               f"({interval(f_, top_(right), 11)[1]:.0f} to {interval(f_, top_(right), 11)[2]:.0f}), thesaurus {100 * t_.mean():.1f}%")
    tw = {s["name"]: s for s in twin}
    pr = [(s, tw[s["name"]]) for s in right if s["name"] in tw]
    o_, w_ = np.array([a["place"] <= 10 for a, _ in pr], float), np.array([c["place"] <= 10 for _, c in pr], float)
    p1b = test("1b", "1b  twins: the own sentence against the same cue in another question", o_ - w_, top_([a for a, _ in pr]), 15, 2, V["V1"] and V["V2"],
               f"; first 10: own sentence {100 * o_.mean():.1f}%, twin {100 * w_.mean():.1f}%")
    c_, k_ = np.array([lost(q, main_) for q in T2]), np.array([lost(q, ctrl) for q in T2])
    tt = [q["s"]["topic"] for q in T2]
    p2 = test("2", "2   the block: is the hidden word broadcast from the cue?", c_ - k_, tt, 20, 3, V["V1"] and V["V3"] and V["V4"], f"; hidden word lost at the last word: cue blocked {100 * c_.mean():.1f}%, control blocked {100 * k_.mean():.1f}%")
    T3 = [s for s in right if s["place"] <= 10 and s["rivals"]]
    h_, q_ = np.array([s["arrives"] for s in T3], float), np.array([np.mean(s["riv_arrive"]) for s in T3])
    p3 = test("3", "3   is it mostly the hidden word that arrives?", h_ - q_, top_(T3), 40, 4, V["V1"] and V["V2"],
              f"; {np.mean([len(s['rivals']) for s in T3]):.1f} rivals each; arrives at the last word: hidden word {100 * h_.mean():.1f}%, rivals {100 * q_.mean():.1f}%")
    say("  WHAT WE MAY SAY: " + ('"Many words are called up, but mostly the hidden word is broadcast."' if p2 and p3 else '"Many words are called up, but mostly the hidden word arrives at the last word."' if p3 else "neither sentence"))

    # --------------------------------------------------------------------------------------------------- descriptions, fixed in the plan
    say("\nDESCRIPTIONS (fixed in the plan; no tests)")
    say("  the four differences separately for places (countries, cities, US states) and for the rest:")
    for key, (d, t, seed) in PART.items():
        pl = np.array([q in PLACES for q in t], bool)
        v = [(int(g.sum()),) + interval(d[g], [q for q, u in zip(t, g) if u], 40 + seed) for g in (pl, ~pl)]
        RES[key].update(places=v[0], rest=v[1])
        say(f"      test {key:2s}: " + " | ".join(f"{n_} n {a}: {m:+.1f} ({lo:+.1f} to {hi:+.1f})" for n_, (a, m, lo, hi) in zip(("places", "the rest"), v)))
    share = np.mean([s["topic"] in PLACES for s in right]) if right else 0
    mix = lambda G: share * hit([s["place"] for s in G if s["topic"] in PLACES]) + (1 - share) * hit([s["place"] for s in G if s["topic"] not in PLACES])
    say(f"  hidden word in the finder's first 10, compared at the SAME mix of topics ({100 * share:.0f}% places): new facts {hit([s['place'] for s in right]):.1f}%, older facts of run 5.8 {mix([s for s in old if s['x']['run'] == '5.8']):.1f}%, "
        f"of run 5.7 {mix([s for s in old if s['x']['run'] == '5.7']):.1f}%")
    say("  the finder by last layer, new facts answered right, hidden word in the first 10: " + ", ".join(f"0-{L_}: {hit([s['by_last'][L_] for s in right]):.0f}%" for L_ in LAST_LAYERS) + "   (the named one is 0-10)")
    a10 = np.array([s["by_last"][10] <= 10 for s in right], float)
    m, lo, hi = interval(a10, top_(right), 12)
    say(f"  layers 0-10 only: {m:.1f}% ({lo:.1f} to {hi:.1f}); minus thesaurus {100 * (a10 - t_).mean():+.1f}; twins {hit([tw[s['name']]['by_last'][10] for s in right]):.1f}%")
    say(f"  other thesaurus versions, new facts answered right: only the cue's words {hit([s['thes2']['cue'] for s in right]):.1f}%, the first version (with filler tokens) {hit([s['thes2']['old'] for s in right]):.1f}%; "
        f"older facts: test 1a's {hit([s['thes'] for s in old]):.1f}%, cue's words {hit([s['thes2']['cue'] for s in old]):.1f}%, first version {hit([s['thes2']['old'] for s in old]):.1f}%")
    df = np.zeros(len(R.forms))
    for s in old:
        df += R.weights(s["logit_lists"], s["x"]["prompt"]) > 0
    lg = {k: [R.place(R.score(s["logit_lists"], s["x"]["prompt"], 15, df), s["h"]) for s in G] for k, G in (("new", right), ("older", old))}
    say(f"  the finder with the logit lens instead of the J-lens: new facts {hit(lg['new']):.1f}%, older facts {hit(lg['older']):.1f}% (rarity from this run's older facts)")
    wrong = [s for s in new if not s["ok"]]
    say(f"  first place {100 * np.mean([s['place'] == 1 for s in right]):.0f}%, middle place {np.median([s['place'] for s in right]):.0f}; prompts answered wrong ({len(wrong)}): first 10 {hit([s['place'] for s in wrong]):.1f}%, "
        f"hidden word arrives {100 * np.mean([s['arrives'] for s in wrong]):.0f}% (answered right {100 * np.mean([s['arrives'] for s in right]):.0f}%)")
    say(f"  the answer itself among the finder's first 10: {100 * np.mean([R.place(s['X'], s['x']['target'].split()[0]) <= 10 for s in right]):.0f}%; examples of the first 10 (hidden word: list):")
    for i in np.random.default_rng(595).permutation(len(right))[:12]:
        s = right[i]
        say(f"      {s['h']} (place {s['place'] if s['place'] < NEVER else 'not in the list'}): " + ", ".join(R.forms[k] for k in s["first"]))
    tr = r["last15"][[i for i, s in enumerate(S) if s["kind"] == 0 and s["ok"]]]
    say(f"  the trace at the last word, layer 15: hidden word among the strongest 1% of all words: by its trace {100 * np.mean(tr[:, 1] <= 1003):.0f}%, by its plain score {100 * np.mean(tr[:, 0] <= 1003):.0f}%")
    # test 3
    up = [(s["arrives"], np.mean(v), s["topic"]) for s in T3 for v in [[a for a, q in zip(s["riv_arrive"], s["rivals"]) if s["X"][q] > s["X"][s["k"]]]] if v]
    if up:
        m, lo, hi = interval([a - c for a, c, _ in up], [t for *_, t in up], 13)
        say(f"  test 3, only rivals ahead of the hidden word: {len(up)} prompts; hidden word {100 * np.mean([a for a, *_ in up]):.0f}%, rivals {100 * np.mean([c for _, c, _ in up]):.0f}%, difference {m:+.1f} ({lo:+.1f} to {hi:+.1f})")
    say(f"  test 3, at how many words of the prompt a word is in the top 10 (mean of layers 20-26): hidden word {np.mean([s['lit'][0] for s in T3]):.1f}, rivals {np.mean([np.mean(s['lit'][1:]) for s in T3]):.1f}")
    # test 2
    G2 = [("new facts", lambda q: q["s"]["kind"] == 0), ("older facts", lambda q: q["s"]["kind"] == 2), ("without prompts that have a second pointer", lambda q: not q["s"]["x"].get("second_pointer", 0)),
          ("only prompts with a second pointer", lambda q: bool(q["s"]["x"].get("second_pointer", 0))),
          ("new facts without second pointer and without a direct way from the cue to the answer", lambda q: q["s"]["kind"] == 0 and not q["s"]["x"]["second_pointer"] and not q["s"]["x"]["direct"]),
          ("only prompts in which the control group gets at least 80% of the cue's attention", lambda q: b["att"][q["row"], 1] >= .8 * b["att"][q["row"], 0])]
    for j, (n, f) in enumerate(G2):
        i = [a for a, q in enumerate(T2) if f(q)]
        if len(i) > 5:
            m, lo, hi = interval((c_ - k_)[i], [tt[a] for a in i], 20 + j)
            say(f"  test 2, {n}: n {len(i)}; lost with the cue blocked {100 * c_[i].mean():.1f}%, control {100 * k_[i].mean():.1f}%, difference {m:+.1f} ({lo:+.1f} to {hi:+.1f})")
    room = [q for q in B if q["s"]["ok"] and q["best"][C["none"]] <= SHOWN]
    say(f"  test 2, left out because there were too few other words for the control block: {sum(not q['room'] for q in room)} of {len(room)}; attention of the group, cue {np.mean([b['att'][q['row'], 0] for q in T2]):.3f}, control {np.mean([b['att'][q['row'], 1] for q in T2]):.3f}")
    say("  word and answer at the same time (n %d):        word+answer lost | only the word | only the answer | nothing lost" % len(T2))
    for c, t in ((main_, "cue blocked"), (ctrl, "control blocked"), ("cue 0-31 all", "cue blocked in all layers")):
        a = np.array([[lost(q, c), 1 - q["keeps"][c]] for q in T2])
        say("      %-28s %5.0f%% %15.0f%% %15.0f%% %14.0f%%" % ((t,) + tuple(100 * np.mean((a[:, 0] == u) & (a[:, 1] == v)) for u, v in ((1, 1), (1, 0), (0, 1), (0, 0)))))
        P = np.array([[q["p"][C["none"]], q["p"][C[c]]] for q in T2])
        say(f"          probability of the right answer: {np.mean(P[:, 0]):.2f} without a block, {np.mean(P[:, 1]):.2f} with it")
    ci_ = [bool(q["s"]["x"].get("city", 0)) for q in T2]
    ow = np.array([lost(q, main_) * q["keeps"][main_] for q in T2], float)
    if any(ci_):
        say(f"  cue blocked, the word is lost but the answer stays: questions for the country or state of a city (the model can skip the city; named in advance) {100 * ow[np.array(ci_)].mean():.0f}% of {sum(ci_)}, all others {100 * ow[~np.array(ci_)].mean():.0f}%")
    L2 = {c: [np.mean(np.log2(q["riv"][C3, idx])) - np.log2(q["best"][C[c]]) for q in T2 for idx in [[j for j, k in enumerate(q["s"]["first"]) if k in q["s"]["rivals"]]] if idx and q["s"]["place"] <= 10]
          for C3, c in enumerate(("none", main_, ctrl))}
    if L2["none"]:
        say("  selection: how many doublings of the place the hidden word is ahead of its rivals at the last word: " + ", ".join(f"{t} {np.mean(L2[c]):+.1f}" for c, t in (("none", "no block"), (main_, "cue blocked"), (ctrl, "control blocked"))) + f" (n {len(L2['none'])})")
    say("  when does it travel? Hidden word lost at the last word, cue blocked - control blocked:")
    for rd, t in (("all", "for all later words"), ("last", "for the last word only")):
        say(f"      {t:24s}" + "  ".join(f"{a}-{z}: {100 * np.mean([lost(q, f'cue {a}-{z} {rd}') for q in T2]):.0f}-{100 * np.mean([lost(q, f'control {a}-{z} {rd}') for q in T2]):.0f}" for a, z in WINDOWS))
    st = [q for q in B if q["s"]["kind"] == 2 and q["s"]["ok"] and q["best"][C["none"]] <= SHOWN]
    st = [st[i] for i in np.random.default_rng(596).permutation(len(st))[:100]]
    sc = f"start {BLOCK_FROM}-31 all"
    say(f"  the beginning blocked (start mark, 'Fact:', first word), {len(st)} older facts: word lost {100 * np.mean([lost(q, sc) for q in st]):.0f}%, answer lost {100 * np.mean([1 - q['keeps'][sc] for q in st]):.0f}%")
    dr = [q for q in T2 if b["dir_ok"][q["row"]]]
    if dr:
        D = b["dir_hid"][[q["row"] for q in dr]][:, :, ARRIVE].min(2)
        P = b["dir_p"][[q["row"] for q in dr]]
        say(f"  only the hidden word's direction at the cue set to its usual size (layers 8-21, exploratory, n {len(dr)}): hidden word lost {100 * np.mean(D[:, 0] > SHOWN):.0f}%, other word's direction {100 * np.mean(D[:, 1] > SHOWN):.0f}%; "
            f"probability of the right answer {np.mean(P[:, 0]):.2f} and {np.mean(P[:, 1]):.2f} (untouched {np.mean([q['p'][C['none']] for q in dr]):.2f})")
    json.dump(RES, open(os.path.join(out, "exp5-run5.9-tests.json"), "w"), indent=1)
    json.dump([dict(name=s["name"], kind=s["kind"], topic=s["topic"], hidden=s["h"], right=s["ok"], place=s["place"], thesaurus=s["thes"], place_0_10=s["by_last"][10], arrives=s["arrives"], first10=[R.forms[k] for k in s["first"]],
                    rivals=[R.forms[k] for k in s["rivals"]], rivals_arrive=s["riv_arrive"]) for s in S], open(os.path.join(out, "exp5-run5.9-per-prompt.json"), "w"), indent=0)
    json.dump([dict(name=q["s"]["name"], in_test=q in T2, room=q["room"], best={c: int(q["best"][j]) for c, j in C.items()}, keeps=q["keeps"], p={c: round(float(q["p"][j]), 4) for c, j in C.items()}) for q in B],
              open(os.path.join(out, "exp5-run5.9-per-block.json"), "w"), indent=0)
    open(os.path.join(out, "exp5-run5.9-analysis.txt"), "w").write("\n".join(L) + "\n")
    return RES


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))

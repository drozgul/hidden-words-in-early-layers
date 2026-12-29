"""
Paper 1, interactive HTML version of Table S1, step 2 (27 Dec 2026). Builds "Table S1 - interactive.html" (one file, works offline) and the same page for a website or a Claude artifact: web/table-s1/index.html + facts.json. Data: figures/p1-table-s1-page.json (p1_table_s1_page_data.py) and figures/p1-layer-groups-shares.json (groups of layers and control words, p1_layer_groups_shares.py; run 5.12). Template: scripts/p1_table_s1_page.html
Run it with:  <python> -I scripts/p1_table_s1_page.py      (P1_OUT = another output file for a test, P1_STATE = start state as JSON; the web version is then not written)
"""
import json, os
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); rd = lambda *p: open(os.path.join(P1, *p), encoding="utf8").read(); h = rd("scripts", "p1_table_s1_page.html"); data = rd("figures", "p1-table-s1-page.json").strip(); assert len(json.loads(data)) == 677 and h.count("/*DATA*/null") == 1 and h.count("/*CTL*/null") == 1
Q = json.loads(rd("figures", "p1-layer-groups-shares.json")); LG = json.loads(rd("figures", "p1-layer-groups.json")); KEY = dict(t="first third", h="first half", s="sensory", w="workspace", m="motor"); PL = dict(v="every token", l="last token"); val = lambda d, g, q: f"{Q[d][f'{g} | {q}']['control'][0]:.1f}%"; to = lambda v: f"{v[0]:.0f} to {v[1]:.0f}"
CTL = dict(A={g + q: f"{val('first', KEY[g], PL[q])} (first experiment) and {val('7B', KEY[g], PL[q])} (second experiment)" for g in KEY for q in PL}, B={g + q: val("13B", KEY[g], PL[q]) for g in KEY for q in PL})
# control words at the cue and in the second prompt: from core-data/control-words.csv.gz (one digit per layer)
import csv, gzip, collections
ROWS = list(csv.DictReader(gzip.open(os.path.join(P1, "core-data", "control-words.csv.gz"), "rt", encoding="utf8"))); COL = dict(c="at_cue", v="any_token", l="last_token")
def share(model, exp, prompt, g, q):
    a, b = Q["7B" if model == "7B" else "13B"]["ranges"][KEY[g]]; per = collections.defaultdict(list)
    for r in ROWS:
        if r["model"] == model and r["prompt"] == prompt and (exp is None or r["experiment"] == exp): per[r["fact"]].append("1" in r[COL[q]][a:b + 1])
    return f"{100 * sum(sum(v) / len(v) for v in per.values()) / len(per):.1f}%"
for g in KEY:
    for q in COL:
        for prompt, tail in (("1", ""), ("2", "2")):
            new = (f"{share('7B', 'first', prompt, g, q)} (first experiment) and {share('7B', 'second', prompt, g, q)} (second experiment)", share("13B", None, prompt, g, q))
            for m, t in zip("AB", new):
                if g + q + tail in CTL[m]: assert CTL[m][g + q + tail] == t, (m, g, q, CTL[m][g + q], t)
                CTL[m][g + q + tail] = t
print("control words at the cue, first third:", CTL["A"]["tc"], "|", CTL["B"]["tc"]); GRP = dict(A={g: Q["7B"]["ranges"][n] for g, n in KEY.items()}, B={g: Q["13B"]["ranges"][n] for g, n in KEY.items()}); assert GRP["A"]["w"] == LG["7B"]["workspace"] and GRP["B"]["w"] == LG["13B"]["workspace"] and h.count("/*GROUPS*/null") == 1 and h.count("/*GTEXT*/") == 1
GT = " ".join(f"{m}: sensory {to(LG[m]['sensory'])}, workspace {to(LG[m]['workspace'])}, motor {to(LG[m]['motor'])}." for m in ("7B", "13B")); h = h.replace("/*CTL*/null", json.dumps(CTL)).replace("/*GROUPS*/null", json.dumps(GRP)).replace("/*GTEXT*/", GT)
one = h.replace("/*DATA*/null", data.replace("</", "<\\/")); out = os.environ.get("P1_OUT")
if out: s = os.environ.get("P1_STATE"); files = {out: one.replace("<script>\n{", f"<script>window.claude={{hot:{{data:{s}}}}}</script><script>\n{{") if s else one}
else: files = {os.path.join(P1, "Table S1 - interactive.html"): one, os.path.join(P1, "web", "table-s1", "index.html"): h.replace("/*DATA*/null", "null"), os.path.join(P1, "web", "table-s1", "facts.json"): data + "\n"}
for f, t in files.items(): os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w", encoding="utf8").write(t); print(os.path.relpath(f, P1) if not out else os.path.basename(f), f"{os.path.getsize(f) / 1e3:.0f} KB")

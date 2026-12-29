"""
Paper 1, run 5.10: puts all sentences of the run into one file.   Run it with:  <python> -I scripts/p1_run510_build_all.py
  new     data/p1-run510-facts.json (own, twin, named), with the second reader's marks (data/p1-run510-check-A.tsv) when they are there: dropped facts are left out, extra right answers are added, flags are kept; since 26 Dec, 21:30, both readers' corrections come from p1_run510_apply_checks.py
  old59   the 330 facts of run 5.9 (own, twin); only the 13B reads them
Writes  data/p1-run510-all.json
"""
import csv, json, os

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); E = os.path.join(os.path.dirname(P1), "first-experiment")
new = json.load(open(os.path.join(P1, "data", "p1-run510-facts.json"), encoding="utf8"))["items"]; old = json.load(open(os.path.join(E, "data", "exp5-run59-facts.json")))["items"]
chk, items, dropped = {}, [], []
f = os.path.join(P1, "data", "p1-run510-check-A.tsv")
done = os.path.exists(os.path.join(P1, "scripts", "p1_run510_facts_corrected.txt"))                    # the corrections of both readers are already inside the facts (p1_run510_apply_checks.py)
if os.path.exists(f) and not done: chk = {r["name"]: r for r in csv.DictReader(open(f, encoding="utf8"), delimiter="\t", quoting=csv.QUOTE_NONE)}
more = lambda r, k: [a.strip() for a in (r.get(k) or "").split(",") if a.strip()]
for x in new:
    r = chk.get(x["name"], {})
    if r.get("verdict") == "drop": dropped.append(x["name"]); continue
    items.append(dict(name=x["name"], set="new", family=x["family"], kind=x["kind"], hidden=x["hidden"], cue=x["cue"], older_cue=x["older_cue"], flags=x["flags"] if done else [k.strip() for k in (r.get("flags") or "").split(",") if k.strip() in ("direct", "pointer", "twin_needs")],
                      sentences=[x["own"], x["twin"], x["named"]], cue_tokens=[x["own_cue"], x["twin_cue"], x["named_cue"]], n=[x["own_n"], x["twin_n"], x["named_n"]],
                      answers=[[x["own_answer"], *x["own_also"], *more(r, "more_own_answers")], [x["twin_answer"], *x["twin_also"], *more(r, "more_twin_answers")], [x["twin_answer"], *x["twin_also"], *more(r, "more_twin_answers")]]))
for x in old:
    items.append(dict(name=x["name"], set="old59", family=x["family"], kind="", hidden=x["intermediates"][0], cue=x["cue"], older_cue=False, flags=[k for k, v in (("direct", x["direct"]), ("pointer", x["second_pointer"])) if v],
                      sentences=[x["prompt"], x["twin"]], cue_tokens=[x["cue_tokens"], x["twin_cue_tokens"]], n=[x["n"], x["twin_n"]], answers=[[x["target"], *x["also"]], [x["twin_target"], *x["twin_also"]]]))
json.dump({"items": items}, open(os.path.join(P1, "data", "p1-run510-all.json"), "w"), indent=0, ensure_ascii=False)
print(f"{sum(x['set'] == 'new' for x in items)} new facts ({len(dropped)} dropped by the second reader{'; corrected facts' if done else '' if chk else '; NOT CHECKED YET'}), {len(old)} facts of run 5.9; {sum(len(x['sentences']) for x in items)} sentences")

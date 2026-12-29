"""Why do the control-word planet values differ? Try other readings of the text (7B).
Run as: python -I variants.py  (re-uses part12.py up to the record loop, controls replaced)."""
src = open(__file__.replace("variants.py", "part12.py")).read()
src = src.split("# ---------------- output")[0]
src = src.replace('    recs[c].append(rec)\n', '''    s_sun = fid.get(sun)
    sunforms = {f for f in range(len(forms)) if forms[f][:4] == sun[:4] and len(sun) >= 4} | {s_sun}
    sunpl = nbrs_of.get(s_sun, set())
    for rg in ("third", "half", "sens"):
        have = shownset("all", rg)
        for v in ("base", "not sun forms", "not sun forms or sun planets", "planet or itself not the sun planets", "no own-topic words", "no exclusion at all", "planet excl only forms, no prompt rule", "unique words"):
            vals = []
            ws = sorted(set(controls)) if v == "unique words" else controls
            topic = {fid.get(w) for w in controls} | {s_sun}
            for w in ws:
                it, pl = sets[w]; s = fid.get(w)
                if v == "not sun forms": pl = pl - sunforms
                if v == "not sun forms or sun planets": pl = pl - sunforms - sunpl
                if v == "planet or itself not the sun planets": pl = pl - sunpl; it = it - sunpl
                if v == "no own-topic words": pl = pl - topic
                if v == "no exclusion at all": pl = nbrs_of.get(s, set())
                if v == "planet excl only forms, no prompt rule": pl = {p for p in nbrs_of.get(s, set()) if forms[p][:4] != w[:4]}
                vals.append((bool(pl & have), bool((it | pl) & have)))
            if vals:
                VAR[(c, v, rg)].append(np.mean(vals, axis=0))
    recs[c].append(rec)
''')
src = src.replace("recs = defaultdict(list)", "VAR = defaultdict(list)\nrecs = defaultdict(list)")
import sys
sys.argv = ["x", "7B"]
g = {"__file__": __file__.replace("variants.py", "part12.py")}
exec(src, g)
import numpy as np
for k, v in g["VAR"].items():
    if k[0] == 0:
        print(k[1], "|", k[2], "planet %.1f either %.1f" % tuple(100 * np.mean(v, axis=0)))

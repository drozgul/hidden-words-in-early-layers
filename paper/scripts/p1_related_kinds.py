"""
Paper 1 (27 Dec 2026, exploratory; idea of the author): which kinds of related words (score 45 or more, mean of both judges) stand at the name in the early layers (6 to 10 in the 7B model, 7 to 12 in the 13B model)? SATELLITE = related word that is neither the hidden word or one of its forms nor a planet or a moon. Spellings and pieces of the hidden word (for example -Israel or razil for Brazil) count as the hidden word. Words of the prompt are not counted. Every word once per prompt and model. CIs: bootstrap over topics.
Run it with:  <python> -I scripts/p1_related_kinds.py       Writes figures/p1-related-kinds.json
"""
import json, os, re
import numpy as np
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = json.load(open(os.path.join(P1, "results", "words at the name 0 to 100", "scores.json"), encoding="utf8")); A = {x["name"] if "name" in x else x["cue"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]} if isinstance(json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8")), dict) else {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))}
CUE = {}
for x in A.values(): CUE[(x.get("cue") or "").strip()] = [str(a) for a in (x["answers"][0] if isinstance(x["answers"][0], list) else x["answers"])]
T = np.array([r["topic"] for r in R]); U = sorted(set(T)); Wt = np.random.default_rng(20261227).multinomial(len(U), np.ones(len(U)) / len(U), 10000); KIND = {"Sun": "hidden word", "form": "hidden word", "planet": "planet", "moon": "moon", "other": "satellite", "off the map": "satellite"}; O = {}
def variant(k, hid): z = re.sub(r"[\W\d_]", "", k.lower()); h = re.sub(r"[\W\d_]", "", hid.lower()); return bool(z) and (z == h or (len(z) >= 4 and (z[:4] == h[:4] or h.endswith(z))) or (len(z) >= 3 and h.startswith(z)))
kind = lambda w, r: "hidden word" if KIND[w[4]] == "satellite" and variant(w[0], r["hidden"]) else KIND[w[4]]
def ci(a, b): a, b = (np.array([np.sum(np.array(v)[T == u]) for u in U], float) for v in (a, b)); s = (Wt @ a) / np.maximum(Wt @ b, 1e-9); return [round(100 * float(v), 1) for v in (a.sum() / b.sum(), *np.percentile(s, [2.5, 97.5]))]
for m, E in (("7B", range(6, 11)), ("13B", range(7, 13))):
    O[m] = {}
    for lab, f in (("center", lambda q, l: q["name"][l]), ("periphery", lambda q, l: q["periphery"][str(l)]), ("first 40 words", lambda q, l: q["name"][l] + q["periphery"][str(l)])):
        N, C, ans, ex = [], {k: [] for k in ("hidden word", "planet", "moon", "satellite")}, 0, []
        for r in R:
            seen = {w[0]: w for l in E for w in f(r["models"][m], l) if w[4] != "prompt" and w[3] is not None and w[3] >= 45}; N.append(len(seen)); [C[k].append(sum(kind(w, r) == k for w in seen.values())) for k in C]; an_ = {re.sub(r"\W", "", y.lower()) for a in CUE.get(r["cue"], []) for y in [a, *a.split()]}
            for w in seen.values():
                if kind(w, r) == "satellite": z = re.sub(r"\W", "", w[0]); hit = z in an_ or any(len(z) >= 4 and y.startswith(z) for y in an_); ans += hit; ex.append((r["cue"], w[1], w[3], hit))
        O[m][lab] = dict(related=int(sum(N)), **{k: dict(n=int(sum(v)), share=ci(v, N)) for k, v in C.items()}, satellites_that_are_the_answer=int(ans), prompts_with_satellite=int(sum(v > 0 for v in C["satellite"]))); print(m, lab, O[m][lab])
        if lab == "first 40 words": O[m]["examples"] = [e[:3] for e in sorted(ex, key=lambda e: -e[2]) if not e[3]]; print("    not the answer:", "; ".join(f"{c}: {w} {s:g}" for c, w, s in O[m]["examples"][:26]))
json.dump(O, open(os.path.join(P1, "figures", "p1-related-kinds.json"), "w"), indent=1, ensure_ascii=False)

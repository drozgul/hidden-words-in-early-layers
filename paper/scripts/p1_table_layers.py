"""
Paper 1, table for each layer (the author's idea, 26 Dec 2026): which planets does the J-lens show in layers 0-15 of one prompt, and how many different words stand around them? The final word map, the same rules as for the main numbers;
words of the prompt, pieces of them and other forms of the hidden word are left out.       Run it with:  <python> -I scripts/p1_table_layers.py "<cache folder>" twostep4-athens twostep4-portugal ...        Writes figures/p1-table-layers.json
"""
import json, os, sys
import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CACHE = sys.argv[1]; src = open(os.path.join(P1, "scripts", "p1_early_layers.py"), encoding="utf8").read(); g = {"__file__": os.path.join(P1, "scripts", "p1_early_layers.py")}
a, b = src.index("U = np.zeros((len(W)"), src.index("def banned(f, k):"); exec(compile(src[:a] + src[b:src.index("used = np.unique(np.concatenate")], "early", "exec"), g); F, S, at, forms, H, stem, z, off, row, tk, num = (g[k] for k in ("F", "S", "at", "forms", "H", "stem", "z", "off", "row", "tk", "num")); NN = np.load(os.path.join(CACHE, "near10-all.npz"))["NN"]; O = {}
for nm in sys.argv[2:]:
    j = next(i for i, f in enumerate(F) if f["name"] == nm); h = H[j]; T, ban, no = S[(j, 0)]; i = row[(nm, 0)]; ids = z["token_ids"][off[i]:off[i + 1]]; tok = [tk.decode([int(q)]).strip() for q in ids]; pc = np.isin(stem, [stem[num[t.lower()]] for t in tok if t.isalpha() and t.lower() in num]); pc[h] = False; no = no | pc; L = []
    for l in range(16):
        c = {}
        for t in range(T.shape[0]):
            for p in range(10):
                k = int(T[t, l, p])
                if k >= 0 and at[k] >= 0 and (k == h or not no[k]) and (k not in c or p + 1 < c[k][1]): c[k] = (tok[t], p + 1)
        pl = [k for k in c if k != h and h in NN[k]]; mo = [k for k in c if k != h and k not in pl and any(h in NN[v] for v in NN[k] if v >= 0 and v != h and stem[v] != stem[h])]; around = {int(v) for k in pl for v in NN[k] if v >= 0 and not ban[v]}
        L.append(dict(layer=l, sun=c.get(h), planets=[[forms[k], *c[k]] for k in sorted(pl, key=lambda k: c[k][1])], moons=[forms[k] for k in mo], around=len(around), shown=len(c)))
    O[nm] = dict(prompt=F[j]["prompt"], hidden=F[j]["intermediates"][0], answer=F[j]["target"], layers=L); print("##", F[j]["prompt"], "->", F[j]["intermediates"][0], "->", F[j]["target"])
    for q in L: print(q["layer"], "|", f"Sun at {q['sun'][0]}, place {q['sun'][1]}" if q["sun"] else "-", "|", "; ".join(f"{w} ({t}, {p})" for w, t, p in q["planets"]) or "-", "|", len(q["moons"]), "moons:", ", ".join(q["moons"][:5]), "|", q["around"], "words around |", q["shown"], "shown")
json.dump(O, open(os.path.join(P1, "figures", "p1-table-layers.json"), "w"), ensure_ascii=False, indent=1)

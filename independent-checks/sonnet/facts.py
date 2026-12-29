import json,numpy as np,collections
d=json.load(open("data/p1-run510-all.json"))
F=d["items"]

print(len(F),F[0].keys(),collections.Counter(f["set"] for f in F))
first=[f for f in F if f["set"]=="old59"]; new=[f for f in F if f["set"]!="old59"]
print("topics",len({f["family"] for f in first}),len({f["family"] for f in new}),len({f["family"] for f in F}))
hf={f["hidden"].lower() for f in first}
print("hidden words new distinct",len({f["hidden"] for f in new}),"used in first",sum(f["hidden"].lower() in hf for f in new),"first distinct",len({f["hidden"] for f in first}))
print("third prompt sentences",len(new[0]["sentences"]) if not isinstance(new[0]["sentences"],dict) else new[0]["sentences"].keys())
for m in ("7B","13B"):
    z=np.load(f"results/run 5.10/{m}/p1-run510-{m}.npz",allow_pickle=True); name=z["name"]; cond=z["cond"]; ok=z["ok"]
    okn={n for n,c,o in zip(name,cond,ok) if c==0 and o==1}
    by={f["name"]:f for f in F}
    miss=[n for n in name if str(n) not in by]
    A=[by[str(n)] for n in okn]
    cnt=[len({g["hidden"] for g in A if g["family"]==f["family"] and g["hidden"]!=f["hidden"]}) for f in A]
    cnt2=[sum(1 for g in A if g["family"]==f["family"] and g["hidden"]!=f["hidden"]) for f in A]
    c=np.array(cnt2); print(m,len(A),"zero",(c==0).sum(),"median",np.median(c[c>=0]),c.min(),c.max(),"median nonzero",np.median(c[c>0]),c[c>0].min())
    g=collections.Counter(f["family"] for f in A)
    def cat(f): return f["family"]
    print(" correct new",sum(f["set"]!="old59" for f in A),"first",sum(f["set"]=="old59" for f in A))
    if m=="7B": n7={f["name"] for f in A}
    else: print("both correct new",len(n7&{f["name"] for f in A if f["set"]!="old59"}))
print(sorted({f["family"] for f in F}))

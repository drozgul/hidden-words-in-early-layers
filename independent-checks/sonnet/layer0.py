import re,json
R="Review of version 6.35 (Fable and Sonnet)/"
L=open(R+"Supplement v3.24 (text).txt").read().split("\n")
i=next(k for k,l in enumerate(L) if l.startswith("Table S18."))
rows=[]
for l in L[i+1:i+110]:
    p=re.split(r"\s{2,}",l.strip())
    if len(p)>=5 and re.match(r"[\d,]+( x)?$",p[-1]):
        a=int(p[-2].split()[0].replace(",","")); b=int(p[-1].split()[0].replace(",",""))
        rows.append((p[0],a,b,p[-2],p[-1]))
print(len(rows),"rows; 7B<=40",sum(r[1]<=40 for r in rows),"13B<=40",sum(r[2]<=40 for r in rows),"7B<=10",sum(r[1]<=10 for r in rows),"13B<=10",sum(r[2]<=10 for r in rows),
 "either<=10",sum(r[1]<=10 or r[2]<=10 for r in rows),"both<=10",[r[0] for r in rows if r[1]<=10 and r[2]<=10])
m=sorted(r[0] for r in rows if min(r[1],r[2])<=5); print("places1-5:",len(m),m)
d=json.load(open("figures/p1-layer-zero-all-names.json")); print(d["ten"][:3]); print(d["forty"][:3])

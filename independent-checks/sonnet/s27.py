import json,re
a=json.load(open("figures/p1-run513-analysis.json")); s=json.load(open("figures/p1-run513-sensory.json"))
L=open("Review of version 6.35 (Fable and Sonnet)/Supplement v3.24 (text).txt").read().split("\n")
n=0;bad=[]
for l in L:
    m=re.match(r"\s+First ([\d,]+) words\s+(.*)$",l)
    if not m: continue
    k=m.group(1).replace(",",""); v=re.findall(r"([\d.]+) / ([\d.]+)",m.group(2))
    src=[s["7B"]["regions"]["cue "+k],s["7B"]["regions"]["every "+k],a["7B"]["regions"]["cue "+k],s["13B"]["regions"]["cue "+k],s["13B"]["regions"]["every "+k],a["13B"]["regions"]["cue "+k]]
    for i,(h,c) in enumerate(v):
        n+=2
        if (float(h),float(c))!=(src[i]["hidden"][0],src[i]["control"][0]): bad.append((k,i,h,c,src[i]["hidden"][0],src[i]["control"][0]))
print(n,"values; mismatches:",bad)

import json,glob,re,collections
T=[]
def walk(o,p,f):
    if isinstance(o,dict):
        for k,v in o.items(): walk(v,p+"/"+str(k),f)
    elif isinstance(o,list):
        if len(o)==3 and all(isinstance(x,(int,float)) for x in o): T.append((o,f,p))
        for i,v in enumerate(o): walk(v,p+f"/{i}",f)
for f in glob.glob("figures/*.json")+glob.glob("results/run 5.1*/**/*.json",recursive=True):
    try: walk(json.load(open(f)),"",f.split("/")[-1])
    except Exception as e: print("skip",f)
idx=collections.defaultdict(list)
for o,f,p in T: idx[tuple(round(float(x),1) for x in o)].append(f+p)
R="Review of version 6.35 (Fable and Sonnet)/"
pat=re.compile(r'([+−\-]?\d+(?:\.\d+)?)%? \((?:95% CI )?([+−\-]?\d+(?:\.\d+)?) to ([+−\-]?\d+(?:\.\d+)?)\)')
pat2=re.compile(r'([+−\-]?\d+(?:\.\d+)?)%? \((?:[0-9.]+% )?(?:CI|95% CI),? ([+−\-]?\d+(?:\.\d+)?) to ([+−\-]?\d+(?:\.\d+)?)')
tot=0; bad=[]
for fn in ["Manuscript v6.35 (text).txt","Supplement v3.24 (text).txt"]:
    for n,l in enumerate(open(R+fn),1):
        seen=set()
        for m in list(pat.finditer(l))+list(pat2.finditer(l)):
            if m.start() in seen: continue
            seen.add(m.start())
            k=tuple(float(x.replace("−","-")) for x in m.groups())
            tot+=1
            if tuple(round(x,1) for x in k) not in idx: bad.append((fn[:4],n,m.group(0)))
print(tot,"triples;",len(bad),"not found")
for b in bad: print(b)

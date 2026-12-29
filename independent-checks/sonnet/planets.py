import json,numpy as np,re
I=json.load(open("data/p1-run510-all.json"))["items"]
for m in ("7B","13B"):
    z=np.load(f"results/run 5.10/{m}/p1-run510-{m}.npz",allow_pickle=True)
    forms={str(f):i for i,f in enumerate(z["forms"])}; NN=z["near20"][:,:10]
    names=z["name"]; okn={str(n) for n,c,o in zip(names,z["cond"],z["ok"]) if c==0 and o==1}
    cnt={}; 
    for x in I:
        h=forms.get(re.sub("[^a-z]","",x["hidden"].lower()))
        if h is None: continue
        cnt[x["name"]]=int((NN==h).any(1).sum())
    for lab,s in (("correct",okn),("all",set(cnt))):
        print(m,lab,np.median([cnt[n] for n in s if n in cnt]))
    print("map words",int((z["near20"][:,0]>=0).sum()))

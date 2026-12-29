import json,numpy as np
items={x["name"]:x for x in json.load(open("data/p1-run510-all.json"))["items"]}
v=[n for n,x in items.items() if x["cue"].strip()=="Vasco da Gama" and x["hidden"]=="Portugal"]
for m in ("7B","13B"):
    z=np.load(f"results/run 5.10/{m}/p1-run510-{m}.npz",allow_pickle=True)
    for n in v:
        i=[k for k,(a,c) in enumerate(zip(z["name"],z["cond"])) if str(a)==n and c==0]
        if not i: continue
        i=i[0]; a,b=z["offsets"][i],z["offsets"][i+1]; cue=items[n]["cue_tokens"][0]; forms=z["forms"]
        t=a+cue[-1]
        if m=="7B": print(n,[str(forms[w]) if w>=0 else "-" for w in z["top"][t,11,:10]])
        for l in (5,6):
            print(m,"layer",l,"place of Portugal at last cue token",z["place"][t,l], "keys", [k for k in z.files if "place" in k])

import json,sys
def show(o,p):
    if isinstance(o,dict):
        for k,v in o.items(): show(v,p+"/"+str(k))
    elif isinstance(o,list):
        if all(not isinstance(x,(dict,list)) for x in o): print(p, o if len(o)<=12 else f"[list {len(o)}]")
        elif len(o)<=12:
            for i,x in enumerate(o): show(x,p+f"/{i}")
        else: print(p,f"[list {len(o)}]")
    else: print(p,o if not isinstance(o,str) else o[:100])
for f in sys.argv[1:]:
    print("=== ",f.split("/")[-1]); show(json.load(open(f)),"")

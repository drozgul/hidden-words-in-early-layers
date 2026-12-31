"""Paper 1: the page "The sky of one prompt" with all prompts. The reader searches a prompt, or chooses a topic.

The page itself is small. The data stand in small files with up to five prompts of one topic (both models), and they are
loaded when a prompt is chosen. The complete vectors (needed only for the choice of single dimensions) are given for the
six examples; for all other prompts, the picture with the best three dimensions is calculated here.
The drawing program is the one of the page with six prompts (p1_sky_page_one_map.html); the choice of the prompt and the
loading are new. Since 29 December 2026, the words move with the layers (p1_sky_moves.py); without the check mark at "words
move", the page shows the word map of the paper, as before.

Run it with:  <python> -I scripts/p1_sky_many_page.py "<output folder>" "7B=<cache>" "13B=<cache>"
Writes        the-sky-of-one-prompt.html and sky/<topic>-<number>.json, sky/vectors-<model>-<example>.json,
              sky/layers-<model>-<example>.json (512 numbers of every word in every layer)
"""
import base64
import gzip
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1_sky_review import review                             # noqa: E402

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
CACHES = dict(q.split("=", 1) for q in sys.argv[2:])
STEP, STARS = 1 / 512, 24                                   # as in p1_sky_one_map.py and p1_sky_layers.py
LABEL = {"us-states": "US states", "us-cities": "US cities", "americas-oceania": "Americas and Oceania",
         "middle-east": "Middle East", "world-cities": "World cities", "food-made": "Food and drinks",
         "food-plants": "Food plants", "land-animals": "Land animals", "sea-animals": "Sea animals"}


def here(name: str) -> str:
    """A small result file. If macOS has moved it to iCloud, the copy in the repository is used (P1_REPO)."""
    file = os.path.join(P1, "figures", name)
    if os.path.exists(file) and not getattr(os.stat(file), "st_flags", 0) & 0x40000000:
        return file
    return os.path.join(os.environ["P1_REPO"], "paper", "figures", name)


LIST = json.load(open(here("p1-sky-prompts.json"), encoding="utf8"))
if os.environ.get("P1_SKY_ONLY") == "examples":                # a small page for tests
    LIST = [row for row in LIST if not row["random"]]
GROUPS = json.load(open(here("p1-layer-groups.json"), encoding="utf8"))
ANSWERS = {x["name"]: x["answers"][0]                        # the accepted answers to the first prompt
           for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}


def topic(name: str) -> str:
    return LABEL.get(name, " and ".join(name.split("-")).capitalize())


def pack(array: np.ndarray) -> str:
    return base64.b64encode(gzip.compress(array.tobytes(), 9, mtime=0)).decode()


def text(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def best_three(prompt: dict, blob: np.ndarray, stars: np.ndarray) -> None:
    """The values of all words of a graph in its best three dimensions (small whole numbers)."""
    words = blob.reshape(prompt["w"], -1)
    for graph in prompt["geo"]:
        rows = np.concatenate([words[graph["f"]], stars[graph["s"]]]) if graph["s"] else words[graph["f"]]
        graph["bv"] = rows[:, graph["b"]].astype(int).tolist()


def differences(a: np.ndarray) -> np.ndarray:
    """Every layer as the difference to the layer before (small numbers need less space); int8 runs over in both directions."""
    d = a.copy()
    d[1:] = a[1:] - a[:-1]
    return d


def score(a: np.ndarray, prompt: dict) -> list:
    """How many of the 10 nearest words of a planet are among the 10 nearest in the picture, for every graph and layer."""
    out, o = [], 0
    for graph in prompt["geo"]:
        f, n = len(graph["f"]), len(graph["s"])
        y = a[:, o:o + 3 * f].reshape(len(a), f, 3).astype(float)
        d = np.concatenate([np.linalg.norm(y, axis=2), a[:, o + 3 * f:o + 3 * f + n].astype(float)], 1)[:, 1:]
        near = [graph["f"].index(w) - 1 for w in graph["nb"]]
        ten = np.argsort(d, 1, kind="stable")[:, :10]
        out.append([len(set(row) & set(near)) for row in ten.tolist()])
        o += 3 * f + n + 3 * (f + n)
    return out


def data_files() -> tuple[dict, dict]:
    """Writes the data files; returns the short list for the page and the vectors of the stars."""
    os.makedirs(os.path.join(OUT, "sky"), exist_ok=True)
    models, star_blobs, files, count = {}, {}, {}, {}
    for row in LIST:                                        # which prompt stands in which file?
        group = "".join(c if c.isalnum() else "-" for c in row["topic"].lower()) if row["random"] else "examples"
        count[group] = count.get(group, 0) + 1
        row["file"] = group if group == "examples" else f"{group}-{(count[group] - 1) // 5 + 1}"
    for model, cache in CACHES.items():
        words = json.load(open(os.path.join(cache, "words.json"), encoding="utf8"))
        with np.load(os.path.join(cache, "words.npz")) as z:
            place = {int(k): i for i, k in enumerate(z["ks"])}
            vectors = z["U"][[place[s] for s in words["stars"][:STARS]]]
        vectors = np.clip(np.round(vectors / STEP), -127, 127).astype(np.int8)
        star_blobs[model] = pack(vectors)
        short, quality = [], {}
        for row in LIST:
            entry = json.load(open(os.path.join(cache, f"prompt-{row['name']}.json"), encoding="utf8"))
            prompt = entry["prompt"]
            blob = np.load(os.path.join(cache, f"blob-{row['name']}.npy"))
            best_three(prompt, blob, vectors)
            with np.load(os.path.join(cache, f"moves-{row['name']}.npz")) as z:
                moves = z["A"]
            prompt["mv"] = pack(differences(moves))
            prompt["an"] = ANSWERS[row["name"]]
            quality.setdefault("move", []).extend(np.mean(v) for v in score(moves, prompt))
            files.setdefault(row["file"], {}).setdefault(row["name"], {})[model] = prompt
            if not row["random"]:
                with open(os.path.join(OUT, "sky", f"vectors-{model}-{row['name']}.json"), "w", encoding="utf8") as file:
                    file.write(text([pack(blob)]))
                numbers = np.load(os.path.join(cache, f"dims-{row['name']}.npy"))
                with open(os.path.join(OUT, "sky", f"layers-{model}-{row['name']}.json"), "w", encoding="utf8") as file:
                    file.write(text([pack(differences(numbers))]))
            short.append(dict(name=row["name"], hidden=prompt["hidden"], cue=prompt["cue"], ok=prompt["ok"],
                              topic=topic(row["topic"]), example=not row["random"], file=row["file"]))
            for k, v in entry["q"].items():
                quality.setdefault(k, []).extend(v)
            layers = len(prompt["layers"])
        models[model] = dict(prompts=short, stars=[words["forms"][str(s)] for s in words["stars"][:STARS]], L=layers,
                             d=int(vectors.shape[1]), g=GROUPS[model]["workspace"],
                             q={k: round(float(np.mean(v)), 3) for k, v in quality.items()},
                             v=json.load(open(os.path.join(cache, "moves-numbers.json"), encoding="utf8")))
    for name, prompts in files.items():                     # one prompt per line
        with open(os.path.join(OUT, "sky", f"{name}.json"), "w", encoding="utf8") as file:
            file.write("{" + ",\n".join(f"{json.dumps(n)}:{text(d)}" for n, d in prompts.items()) + "}\n")
    return models, star_blobs


def moving(change) -> None:
    """The words move with the layers: other places, dotted trails, new texts. One switch shows the word map of the paper."""
    change('<label><input id="turn" type="checkbox" checked> move slowly</label>',
           '<label title="In every layer, a word stands where the J-lens looks for it in this layer"><input id="mv" '
           'type="checkbox" checked> words move</label><label title="Where the words were in the last layers"><input id="tails" '
           'type="checkbox"> trails</label><label title="The picture turns slowly"><input id="turn" type="checkbox" checked> turn</label>')
    change('<span>Thicker line: closer to the Sun</span>', '<span>Thicker line: closer to the Sun</span><span id="tl" hidden><i '
           'class="tail"></i>Dotted trail: where the word was in the last layers</span>')
    change('.dot{display:inline-block;', '.tail{display:inline-block;width:27px;height:5px;margin-right:6px;vertical-align:'
           '2px;background:radial-gradient(circle at 2.5px 2.5px,#a9b8e6 1.4px,transparent 1.9px) 0 0/5.4px 5px;-webkit-mask-image:'
           'linear-gradient(90deg,transparent,#000);mask-image:linear-gradient(90deg,transparent,#000)}.dot{display:inline-block;')
    change('<label><input id="names" type="checkbox" checked> all names</label>', '<label title="The names of all words"><input id="names" '
           'type="checkbox" checked> names</label>')
    # places of one layer; the first number of a row in the data: graph (places, distances of random words, values), whole sky
    change("/* ---------- drawing: one camera for every canvas ---------- */",
           "/* ---------- the places of a layer ---------- */\nconst MV=()=>$(\"mv\").checked,DN=512,numbers={},at3=(q,l,o)=>"
           "{const k=l*q.R+o,A=q.A;return[A[k]/100,A[k+1]/100,A[k+2]/100]};\n"
           "async function places(q){const a=await unpack(q.mv),R=a.length/q.layers.length;for(let i=R;i<a.length;i++)a[i]+="
           "a[i-R];q.R=R;let o=0;q.geo.forEach(g=>{const f=g.f.length,s=g.s.length;g.o=[o,o+3*f,o+3*f+s];o+=3*f+s+3*(f+s)});"
           "q.oW=o;q.at=new Map(q.n.filter(x=>x[4]<4).map((x,i)=>[x[0],i]));q.A=a;q.mv=1;q.geo.forEach(g=>{let m=0;"
           "q.layers.forEach((_,l)=>g.f.forEach((_,t)=>m=Math.max(m,Math.hypot(...at3(q,l,g.o[0]+3*t)))));g.zm=Math.min(1,.57/m"
           ")})}\nasync function needNumbers(i){const m=mo,q=P[i],k=m+\"-\"+i;if(numbers[k])return;const a=await unpack((await "
           "load(\"layers-\"+m+\"-\"+q.name))[0]),R=a.length/q.layers.length;for(let i=R;i<a.length;i++)a[i]+=a[i-R];"
           "numbers[k]=a}\n/* ---------- drawing: one camera for every canvas ---------- */")
    change("if(q.open)return;q.open=1;", "if(q.open)return;await places(q);if(q.open)return;q.open=1;")
    change("return{c:g.c,r:g.r,at,", "return{c:g.c,r:g.r,at,t:keep,")
    # the trails: small dots on a smooth curve from the word back to its places in the layers before
    change("this.lines=lines;this.t0=performance.now()}", "this.lines=lines;this.tails=null;this.t0=performance.now()}")
    change("const A=[...pt.values()].sort((a,b)=>a.z-b.z),hits=[];",
           "if(this.tails&&$(\"tails\").checked)this.tails.forEach((way,id)=>{const b=pt.get(id);if(!b||!way.length)return;"
           "const v=[...way.map(q=>pr(...q)),b],n=v.length,T=[],one=(a,c,d,e,t)=>.5*(2*c+(d-a)*t+(2*a-5*c+4*d-e)*t*t+(3*c-a-3*d+e)"
           "*t*t*t);for(let i=0;i<n-1;i++){const a=v[Math.max(0,i-1)],c=v[i],d=v[i+1],e=v[Math.min(n-1,i+2)];for(let t=0;t<1;t+="
           ".08)T.push([one(a.x,c.x,d.x,e.x,t),one(a.y,c.y,d.y,e.y,t)])}T.push([b.x,b.y]);T.reverse();let len=0;for(let i=1;i<T."
           "length;i++)len+=Math.hypot(T[i][0]-T[i-1][0],T[i][1]-T[i-1][1]);len=Math.min(len,80);let way2=0,next=Math.max(2,b.o.cr*"
           "b.k)+4;g.fillStyle=b.o.k===0?\"#ffc94d\":b.o.k===1?\"#6db3ff\":b.o.k===2?\"#ff9f69\":\"#a9b8e6\";for(let i=1;i<T."
           "length&&next<len;i++){const [x0,y0]=T[i-1],[x1,y1]=T[i],q=Math.hypot(x1-x0,y1-y0);while(next<=way2+q&&next<len){const "
           "u=q?(next-way2)/q:0,f=1-next/len;g.globalAlpha=(.08+.72*f)*b.a;g.beginPath();g.arc(x0+(x1-x0)*u,y0+(y1-y0)*u,.55+1.05*f"
           ",0,7);g.fill();next+=5}way2+=q}g.globalAlpha=1});"
           "\n const A=[...pt.values()].sort((a,b)=>a.z-b.z),hits=[];")
    # the places of one graph in layer k (another layer than the one on the screen is needed for the trails)
    change('function coords(c){const q=P[p],L=q.layers[c.l],C=L.cards[c.i],n=C.f.length+C.s.length;if(c.mode==="mix")',
           '/* one number of a word (t: planet, Sun, moons and nearest words, random words) in layer l, in steps of 1/400 */\n'
           'function value(c){const q=P[p],g=q.geo[c.i],F=g.f.length,N=numbers[mo+"-"+p],W=q.w+STARS.length;return c.mode==="best"?'
           '(l,t,j)=>q.A[l*q.R+g.o[2]+3*t+j]:(l,t,j)=>N[(l*W+(t<F?g.f[t]:q.w+g.s[t-F]))*DN+c.dims[j]]}\n'
           '/* the three numbers of the planet and of the Sun through all layers */\n'
           'function curves(c,q,pw){const v=value(c);return c.dims.map((d,j)=>{const a=[0,1].map(t=>q.layers.map((_,l)=>v(l,t,j)/'
           '400)),m=Math.max(.01,...a.flat().map(Math.abs)),x=l=>(100*l/(NL-1)).toFixed(1),y=n=>(20-18*n/m).toFixed(1),line=(r,k)=>'
           '`<path d="M${r.map((n,l)=>x(l)+" "+y(n)).join("L")}" stroke="${k}"/>`;return `<div><svg viewBox="0 0 100 40" preserve'
           'AspectRatio="none" role="img" aria-label="x${d} in all layers"><path d="M0 20H100" stroke="#4a5578"/><path d="M${x(c.l)}'
           ' 0V40" stroke="#8a97bd"/>${line(a[0],"#6db3ff")}${line(a[1],"#ffc94d")}</svg><b>x${d}</b><br>${a.map((r,t)=>`<span class'
           '="${"ps"[t]}">${r[c.l].toFixed(3).replace("-","−")}</span>`).join(" ")}</div>`}).join("")+`<p>The three numbers of <span '
           'class="p">${esc(word(q,pw))}</span> and <span class="s">${esc(q.hidden)}</span> in all layers. The vertical line is layer '
           '${c.l}.</p>`}\n'
           'function moved(c,k){const q=P[p],C=q.layers[c.l].cards[c.i],g=q.geo[c.i],nf=C.f.length,F=g.f.length,n=nf+C.s.length,'
           'row=i=>i<nf?C.t[i]:F+i-nf;'
           'if(c.mode==="mix")return[...C.t.map(t=>at3(q,k,g.o[0]+3*t)),...C.s.map((_,i)=>{const u=C.y[nf+i],h=Math.hypot(...u)||1,'
           'r=q.A[k*q.R+g.o[1]+i]/100;return u.map(v=>v/h*r)})];'
           'const val=value(c),key=c.mode+c.dims;'
           'if(c.skey!==key){c.skey=key;c.sc=[0,1,2].map(j=>{const v=[];for(let l=0;l<NL;l++)for(let t=1;t<F+g.s.length;t++)v.push('
           'Math.abs(val(l,t,j)-val(l,0,j)));v.sort((a,b)=>a-b);return Math.max(v[Math.floor(.9*v.length)],.5)})}'
           'return Array.from({length:n},(_,i)=>[0,1,2].map(j=>i?(val(k,row(i),j)-val(k,0,j))/c.sc[j]:0))}\n'
           'function coords(c){const q=P[p],L=q.layers[c.l],C=L.cards[c.i],n=C.f.length+C.s.length;if(MV()){const X=moved(c,c.l);'
           'return{X,d2:X.map(v=>v[0]**2+v[1]**2+v[2]**2)}}if(c.mode==="mix")')
    change('function paint(c,keep){const q=P[p],L=q.layers[c.l],C=L.cards[c.i],pw=q.planets[c.i],',
           'function paint(c,keep){const q=P[p],L=q.layers[c.l],C=L.cards[c.i],g=q.geo[c.i],pw=q.planets[c.i],mv=MV();'
           'if(mv&&c.mode==="mine"&&!numbers[mo+"-"+p]){const key=go.key;c.score.textContent="The numbers of all layers are '
           'loading …";needNumbers(p).then(()=>{if(go.key===key)paint(c,keep)}).catch(()=>{c.score.textContent="The numbers could '
           'not be loaded. Please try again."});return}const '
           'here=mv?1-Math.hypot(...at3(q,c.l,g.o[0]+3)):C.c,')
    change('cl=mix?C.z:.62,', 'cl=mix?(mv?g.zm:C.z):.62,')
    change('Closeness to the Sun: ${C.c.toFixed(2)}.`:i===1?', 'Closeness to the Sun: ${mv?here.toFixed(2)+" in this layer, "+'
           'C.c.toFixed(2)+" on the word map":C.c.toFixed(2)}.`:i===1?')
    change('Closeness to the planet: ${m[2].toFixed(2)}.`', 'Closeness to the planet${mv?" on the word map":""}: '
           '${m[2].toFixed(2)}.`')
    change('1.2+7*Math.max(0,C.c-.25)', '1.2+7*Math.max(0,here-.25)')
    change('c.sky.shift=mix?.06:0;c.sky.set(list,lines,keep);',
           'c.sky.shift=mix?.06:0;c.sky.set(list,lines,keep);if(mv){const T=new Map(list.slice(1,nf).map(o=>[o.id,[]]));'
           'for(let k=Math.max(0,c.l-(mix?5:2));k<c.l;k++){const Z=moved(c,k);for(let i=1;i<nf;i++)T.get(list[i].id).push(Z[i].map(lim))}'
           'c.sky.tails=T}c.num.hidden=mix||!mv;if(!c.num.hidden)c.num.innerHTML=curves(c,q,pw);')
    change('c.sky.axes=mix?["mix 1","mix 2","mix 3"]:c.dims.map(d=>"dim "+d);', 'c.sky.axes=mix?["mix 1","mix 2","mix 3"]:c.dims'
           '.map(d=>"x"+d);')
    change('</select></label></div><div class="set">', '</select></label></div><div class="vals" hidden></div><div class="set">')
    change('score:el.querySelector(".score"),', 'score:el.querySelector(".score"),num:el.querySelector(".vals"),')
    change('.set{display:flex;flex-wrap:wrap;gap:6px;padding:8px 12px 0}', '.set{display:flex;flex-wrap:wrap;gap:6px;padding:8px 12px '
           '0}.vals{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:4px 10px;padding:9px 12px 0;font-size:12.5px;'
           'font-variant-numeric:tabular-nums}.vals svg{display:block;width:100%;height:44px;background:#0b0f1c;border:1px solid '
           'var(--line);border-radius:6px}.vals path{fill:none;stroke-width:1.6;vector-effect:non-scaling-stroke}.vals p{grid-column:'
           '1/-1;margin:0;color:var(--soft)}')
    change('+(C.m.length?` Moons: ', '+(mv?` Closeness to the Sun in layer ${c.l}: ${here.toFixed(2)}.`:"")+(C.m.length?` Moons: ')
    change('c.in.forEach((x,k)=>{if(document.activeElement!==x)', 'c.in.forEach((x,k)=>{x.max=mv?DN-1:WD-1;if(document.'
           'activeElement!==x)')
    change('if(c.mode==="mix")c.dims=[...q.layers[c.l].cards[i].b];c.dims[k]=Math.max(0,Math.min(WD-1,v));',
           'const top=MV()?DN:WD,w=Math.max(0,Math.min(top-1,v));if(c.mode!=="mine")c.dims=MV()?[0,1,2].map(j=>(w+j-k+top)%top):'
           '[...q.layers[c.l].cards[i].b];c.dims[k]=w;')
    change('c.dims=[0,0,0].map(()=>Math.floor(Math.random()*WD));', 'c.dims=[0,0,0].map(()=>Math.floor(Math.random()*(MV()?DN:'
           'WD)));')
    change('c.mode==="best"?" (the best choice that we found).":"."', 'c.mode==="best"?(mv?" (the best three numbers on the word '
           'map).":" (the best choice that we found)."):"."')
    change("go(p,l+1)},2600)", "go(p,l+1)},1600)")
    # the answer: green ring in the graphs, green in the texts
    change('(hidden word: <b class="s">${esc(q.hidden)}</b>)</span>`', '(hidden word: <b class="s">${esc(q.hidden)}</b>, answer: '
           '<b class="g">${esc(q.an[0])}</b>)</span>`')
    change('.s{color:var(--sun);font-weight:600}', '.s{color:var(--sun);font-weight:600}.g{color:#5fd08f;font-weight:600}')
    change('<span>Bigger: shown more strongly</span>', '<span><i class="dot" style="border:2px solid #5fd08f"></i>Green ring: the '
           'answer of the model</span><span>Bigger: shown more strongly</span>')
    change('const size=(at,a,b)=>', 'const answer=(q,w)=>q.an.some(a=>a.toLowerCase()===q.words[w]);\nconst size=(at,a,b)=>')
    change('lit:i===0&&lit,main:i===0,', 'lit:i===0&&lit,main:i===0,ans:!s&&i!==1&&answer(q,w),')
    change('lit:!!s,glow:k===0?dawn(L):0,', 'lit:!!s,ans:k>0&&k<4&&answer(q,w),glow:k===0?dawn(L):0,')
    change('g.fill()}g.globalAlpha=1}if(o.tip)', 'g.fill()}g.globalAlpha=1}if(o.ans){g.beginPath();g.arc(b.x,b.y,r+3.5,0,7);'
           'g.strokeStyle="#5fd08f";g.lineWidth=2;g.stroke()}if(o.tip)')
    change('h+=row("p",word(q,x[0]),x[1],`<span class="p">${w}</span> → ${S}`', 'h+=row("p",word(q,x[0]),x[1],`<span class="p">${w}'
           '</span>${answer(q,x[0])?` <span class="g">(the answer)</span>`:""} → ${S}`')
    # the whole sky
    change('wt=w=>hi>lo?((L.c[w]??lo)-lo)/(hi-lo):.5,lines=[];', 'mv=MV(),spot=(k,w,f)=>mv&&q.at.has(w)?at3(q,k,q.oW+3*q.at.get('
           'w)):f,wt=w=>mv?Math.max(0,Math.min(1,(.85-Math.hypot(...spot(l,w,[1,0,0])))/.55)):hi>lo?((L.c[w]??lo)-lo)/(hi-lo):.5,'
           'lines=[];')
    change('sky.set(L.n.map(([w,x,y,z,k])=>{const s=lit.get(w);', 'sky.set(L.n.map(([w,x0,y0,z0,k])=>{const s=lit.get(w),[x,y,z'
           ']=spot(l,w,[x0,y0,z0]);')
    change(' One of the words around a planet.")}}),lines,keep)}', ' One of the words around a planet.")}}),lines,keep);if(mv){'
           'const T=new Map;L.n.forEach(([w,,,,k])=>{if(k===4||!q.at.has(w))return;const v=[];for(let j=Math.max(0,l-5);j<l;j++)'
           'v.push(spot(j,w));T.set(w,v)});sky.tails=T}}')
    change('$("v1").onclick=()=>{view=1;ui()};', '$("tails").onchange=()=>{$("tl").hidden=!MV()||!$("tails").checked};$("mv").onchange=()=>{$("tails").disabled=!MV();$("tails").'
           'onchange();cards.forEach(c=>{if(c.mode==='
           '"mine"&&MV())c.dims=c.dims.map(d=>d%DN);paint(c,true)});whole(true)};$("v1").onclick=()=>{view=1;ui()};')
    change('any three dimensions ${d.q.random.toFixed(1)}.`;', 'any three dimensions ${d.q.random.toFixed(1)}. When the words '
           'move, own mix shows ${d.q.move.toFixed(1)} of 10 (average of all layers).`;$("sg").textContent=Math.round(d.v.sign);'
           '$("xx").textContent=d.d-1;')
    change('<footer><p><b>One map for all layers.</b> All layers use the word map of the paper (29,479 words, placed by the '
           'output vectors of the model). Planets and moons are therefore the same as in the paper. Every word keeps its place in '
           'all layers, and only the light changes.</p>\n<p><b>The three directions.</b> Every word is a list of numbers: 4,096 '
           'in the 7B model and 5,120 in the 13B model. A picture has room for three. “Own mix” uses three mixtures of all '
           'numbers, made for this planet: the distance of every named word to the planet and to the Sun is then true. With the '
           'three boxes you choose single dimensions yourself.</p>',
           '<footer><p><b>Why the words move.</b> In every layer, the J-lens looks for a word with another list of numbers (x0 to '
           'x<span id="xx"></span>). The numbers change from layer to layer: in one step, about <span id="sg"></span>% of them '
           'change their sign. A word therefore has another place in every layer. The three directions of a graph stay the same in '
           'all layers: a word moves only because its numbers change.</p>\n'
           '<p><b>One definition of planets and moons.</b> They are defined by the word map of the paper (29,479 words, placed by '
           'the output vectors of the model), and they are the same in all layers. In an early layer, other words can be nearer to a '
           'planet than the ten words shown here. Without the check mark at “words move”, the page shows the word map of the paper, and every '
           'word keeps its place.</p>\n'
           '<p><b>The three directions.</b> Every word is a list of numbers: 4,096 in the 7B model and 5,120 in the 13B model. A '
           'picture has room for three. “Own mix” uses three mixtures of all numbers, made for this planet: in every layer, the '
           'distance of every named word to the planet and to the Sun is then true (1 minus closeness); all other distances fit as '
           'well as possible. With the three boxes you '
           'choose single numbers yourself: 0 to 511 when the words move, all numbers without the check mark. In the whole sky, '
           'neighbors stay together as well as possible, and the random words in the background do not move.</p>')


def page(models: dict, stars: dict) -> str:
    """The page with six prompts, with another choice of the prompt and another loading of the data."""
    t = open(os.path.join(P1, "scripts", "p1_sky_page_one_map.html"), encoding="utf8").read()

    def change(old: str, new: str) -> None:
        nonlocal t
        assert t.count(old) == 1, (t.count(old), old[:90])
        t = t.replace(old, new)

    change("#pick{padding:0 20px 10px;display:flex;flex-wrap:wrap;gap:8px}",
           "#choose{padding:2px 20px 10px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}#choose input{font:inherit;"
           "color:var(--text);background:#192034;border:1px solid var(--line);border-radius:8px;padding:6px 11px;flex:1 1 "
           "260px;max-width:420px;min-width:0}#choose input::placeholder{color:var(--soft)}#choose select{max-width:100%}"
           "#count{color:var(--soft)}#pick{padding:0 20px 12px;display:flex;flex-wrap:wrap;gap:8px;max-height:176px;"
           "overflow:auto}.none,#own{color:var(--soft);margin:0;padding:4px 2px}body.wait main{opacity:.45}")
    change('<div id="pick" role="group" aria-label="Choose a prompt"></div>',
           '<div id="choose"><input id="find" type="search" autocomplete="off" aria-label="Search a prompt" '
           'placeholder="Search a cue, a hidden word or a topic"><select id="topic" aria-label="Topic"></select>'
           '<button id="rnd">Random prompt</button><span id="count" role="status"></span></div>\n'
           '<div id="pick" role="group" aria-label="Prompts"></div>')
    change("async function unpack(id){const b=atob($(id).textContent),", "async function unpack(t){const b=atob(t),")
    change('async function need(i){const a=mo+"-"+i;starVec[mo]=starVec[mo]||await unpack("v-"+mo+"-stars");'
           'vec[a]=vec[a]||await unpack("v-"+a);const q=P[i];if(q.open)return;',
           'const files={},load=a=>files[a]||=fetch("sky/"+a+".json").then(r=>{if(!r.ok)throw new Error("file "+a+", "+'
           'r.status);return r.json()}).catch(e=>{delete files[a];throw e});\n'
           'async function need(i){const m=mo,a=m+"-"+i,q=P[i];starVec[m]=starVec[m]||await unpack($("v-"+m+"-stars")'
           '.textContent);if(!q.layers){const d=await load(q.file);Object.assign(q,d[q.name][m],{topic:q.topic})}if(q.example'
           '&&!vec[a])vec[a]=await unpack((await load("vectors-"+m+"-"+q.name))[0]);if(q.open)return;')
    change("y:[...keep.map(t=>g.y[t]),...g.y.slice(g.f.length)],b:g.b,",
           "y:[...keep.map(t=>g.y[t]),...g.y.slice(g.f.length)],bv:[...keep.map(t=>g.bv[t]),...g.bv.slice(g.f.length)],b:g.b,")
    change("X=Array.from({length:n},()=>[0,0,0]),[a0,o0]=V(0);c.dims.forEach((d,k)=>{const v=[];for(let i=1;i<n;i++){const "
           "[a,o]=V(i);X[i][k]=a[o+d]-a0[o0+d];",
           "X=Array.from({length:n},()=>[0,0,0]),val=vec[mo+\"-\"+p]?(i,d)=>{const [a,o]=V(i);return a[o+d]}:(i,d,k)=>"
           "C.bv[i][k];c.dims.forEach((d,k)=>{const v=[];for(let i=1;i<n;i++){X[i][k]=val(i,d,k)-val(0,d,k);")
    change('function build(){const q=P[p];$("cards").innerHTML="";cards=',
           'function build(){const q=P[p];$("cards").innerHTML=q.planets.length?"":`<p class="none">In this prompt, the J-lens '
           'shows no planet of “${esc(q.hidden)}” in any layer. The whole sky shows the words that would be planets.</p>`;'
           'cards=')
    change('$("cards").hidden=view!==1;', '$("cards").hidden=view!==1;$("own").hidden=view!==1||q.example||!q.planets.length;')
    change('c.sel.value=c.l;', 'c.sel.value=c.l;c.in.forEach(x=>x.disabled=!P[p].example);c.bs[2].hidden=!P[p].example;')
    change('new URLSearchParams({model:mo,p,l,v:view})', 'new URLSearchParams({model:mo,prompt:q.name,l,v:view})')
    change('document.querySelectorAll("#pick button").forEach((b,i)=>b.classList.toggle("on",i===p));', "mark();")
    change("async function go(np,nl,nm=mo){if(nm!==mo)use(nm);const key=mo+np,same=key===go.key&&cards.length>0;go.key=key;"
           "p=np;l=Math.max(0,Math.min(NL-1,nl));await need(p);",
           "async function go(np,nl,nm=mo){const turn=go.n=(go.n||0)+1;if(nm!==mo)use(nm);const key=mo+np;p=np;"
           "l=Math.max(0,Math.min(NL-1,nl));document.body.classList.add(\"wait\");try{await need(np)}catch(e){if(turn===go.n)"
           "$(\"sum\").textContent=\"This prompt could not be loaded. Please choose it again. (\"+e.message+\")\";throw e}"
           "if(turn!==go.n)return;document.body.classList.remove(\"wait\");const same=key===go.key&&cards.length>0;"
           "go.key=key;")
    change('P.forEach((q,i)=>{const b=document.createElement("button");b.innerHTML=`${esc(q.cue.trim())} → <span class="s">'
           '${esc(q.hidden)}</span>`;b.onclick=()=>{stop();go(i,l)};$("pick").append(b)});',
           "choice();")
    change("const stop=()=>{",
           '/* ---------- choice of the prompt ---------- */\n'
           'const mark=()=>document.querySelectorAll("#pick button").forEach(b=>b.classList.toggle("on",+b.dataset.i===p));\n'
           'function hits(){const f=$("find").value.trim().toLowerCase(),t=$("topic").value;return P.map((q,i)=>i).filter(i=>{'
           'const q=P[i];return f?(q.cue+" "+q.hidden+" "+q.topic).toLowerCase().includes(f):t==="examples"?q.example:'
           't==="all"||q.topic===t})}\n'
           'function list(){const h=hits();$("pick").replaceChildren(...h.map(i=>{const q=P[i],b=document.createElement('
           '"button");b.dataset.i=i;b.innerHTML=`${esc(q.cue.trim())} → <span class="s">${esc(q.hidden)}</span>`;b.onclick=()'
           '=>{stop();go(i,l)};return b}));$("count").textContent=h.length?`${h.length} of ${P.length} prompts`:"No prompt '
           'with this text";mark()}\n'
           'function choice(){const n={};P.forEach(q=>n[q.topic]=(n[q.topic]||0)+1);const o=(v,t)=>`<option value="${esc(v)}">'
           '${esc(t)}</option>`;$("topic").innerHTML=o("examples","Six examples")+o("all",`All topics (${P.length})`)+'
           'Object.keys(n).sort().map(t=>o(t,`${t} (${n[t]})`)).join("");$("topic").onchange=()=>{$("find").value="";list()};'
           '$("find").oninput=()=>{if($("find").value.trim())$("topic").value="all";list()};$("find").onkeydown=e=>{const h='
           'hits();if(e.key==="Enter"&&h.length){stop();go(h[0],l)}};$("rnd").onclick=()=>{stop();const i=Math.floor('
           'Math.random()*P.length);$("find").value="";$("topic").value=P[i].topic;list();go(i,l).then(()=>document.'
           'querySelector("#pick .on")?.scrollIntoView({block:"nearest"}))};const w=P.findIndex(q=>q.name===H.get("prompt"));'
           'if(w>=0){p=w;if(!P[w].example)$("topic").value=P[w].topic}list()}\nconst stop=()=>{')
    change('go(+(H.get("p")||0),+(H.get("l")||6))', 'go(H.has("prompt")?p:Math.min(5,+(H.get("p")||0)),+(H.get("l")||6))')
    change('H=new URLSearchParams(location.hash.slice(1))', 'H=new URLSearchParams(location.hash.slice(1))')
    change('<main><div><div id="cards"></div>', '<main><div><div id="cards"></div><p id="own" hidden>You can choose single '
           'dimensions in the six examples.</p>')
    moving(change)
    both = sum(all(d["prompts"][i]["ok"] for d in models.values()) for i in range(len(LIST)))
    change("<footer>", f"<footer><p><b>The prompts.</b> This page shows all {both} prompts of the paper that both models "
           f"completed correctly{', and the other examples' if both < len(LIST) else ''}. In some of them, the J-lens never "
           "shows the hidden word.</p>\n")
    blobs = "".join(f'<script type="text/plain" id="v-{m}-stars">{v}</script>\n' for m, v in stars.items())
    change("/*DATA*/", text(dict(m=models)).replace("</", "<\\/"))
    change("<!--BLOBS-->", blobs)
    return review(t)                                            # improvements of 30 December 2026


if __name__ == "__main__":
    lists, star_vectors = data_files()
    html = page(lists, star_vectors)
    open(os.path.join(OUT, "the-sky-of-one-prompt.html"), "w", encoding="utf8").write(html)
    size = sum(os.path.getsize(os.path.join(OUT, "sky", f)) for f in os.listdir(os.path.join(OUT, "sky")))
    print(f"page {len(html.encode()) / 1e6:.2f} MB, {len(os.listdir(os.path.join(OUT, 'sky')))} files, {size / 1e6:.1f} MB;",
          {m: (len(d["prompts"]), d["L"], d["q"]) for m, d in lists.items()})

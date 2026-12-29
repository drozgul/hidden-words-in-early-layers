"""Paper 1: the page "The sky of one prompt" with all prompts. The reader searches a prompt, or chooses a topic.

The page itself is small. The data stand in small files with up to five prompts of one topic (both models), and they are
loaded when a prompt is chosen. The complete vectors (needed only for the choice of single dimensions) are given for the
six examples; for all other prompts, the picture with the best three dimensions is calculated here.
The drawing program is the one of the page with six prompts (p1_sky_page_one_map.html); the choice of the prompt and the
loading are new.

Run it with:  <python> -I scripts/p1_sky_many_page.py "<output folder>" "7B=<cache>" "13B=<cache>"
Writes        the-sky-of-one-prompt.html and sky/<topic>-<number>.json, sky/vectors-<model>-<example>.json
"""
import base64
import gzip
import json
import os
import sys

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1]
CACHES = dict(q.split("=", 1) for q in sys.argv[2:])
STEP, STARS = 1 / 512, 24                                   # as in p1_sky_one_map.py and p1_sky_layers.py
LABEL = {"us-states": "US states", "us-cities": "US cities", "americas-oceania": "Americas and Oceania",
         "middle-east": "Middle East", "world-cities": "World cities", "food-made": "Food and drinks",
         "food-plants": "Food plants", "land-animals": "Land animals", "sea-animals": "Sea animals"}
LIST = json.load(open(os.path.join(P1, "figures", "p1-sky-prompts.json"), encoding="utf8"))
GROUPS = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"), encoding="utf8"))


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
            files.setdefault(row["file"], {}).setdefault(row["name"], {})[model] = prompt
            if not row["random"]:
                with open(os.path.join(OUT, "sky", f"vectors-{model}-{row['name']}.json"), "w", encoding="utf8") as file:
                    file.write(text([pack(blob)]))
            short.append(dict(name=row["name"], hidden=prompt["hidden"], cue=prompt["cue"], ok=prompt["ok"],
                              topic=topic(row["topic"]), example=not row["random"], file=row["file"]))
            for k, v in entry["q"].items():
                quality.setdefault(k, []).extend(v)
            layers = len(prompt["layers"])
        models[model] = dict(prompts=short, stars=[words["forms"][str(s)] for s in words["stars"][:STARS]], L=layers,
                             d=int(vectors.shape[1]), g=GROUPS[model]["workspace"],
                             q={k: round(float(np.mean(v)), 3) for k, v in quality.items()})
    for name, prompts in files.items():                     # one prompt per line
        with open(os.path.join(OUT, "sky", f"{name}.json"), "w", encoding="utf8") as file:
            file.write("{" + ",\n".join(f"{json.dumps(n)}:{text(d)}" for n, d in prompts.items()) + "}\n")
    return models, star_blobs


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
    both = sum(all(d["prompts"][i]["ok"] for d in models.values()) for i in range(len(LIST)))
    change("<footer>", f"<footer><p><b>The prompts.</b> This page shows all {both} prompts of the paper that both models "
           f"completed correctly{', and the other examples' if both < len(LIST) else ''}. In some of them, the J-lens never "
           "shows the hidden word.</p>\n")
    blobs = "".join(f'<script type="text/plain" id="v-{m}-stars">{v}</script>\n' for m, v in stars.items())
    change("/*DATA*/", text(dict(m=models)).replace("</", "<\\/"))
    change("<!--BLOBS-->", blobs)
    return t


if __name__ == "__main__":
    lists, star_vectors = data_files()
    html = page(lists, star_vectors)
    open(os.path.join(OUT, "the-sky-of-one-prompt.html"), "w", encoding="utf8").write(html)
    size = sum(os.path.getsize(os.path.join(OUT, "sky", f)) for f in os.listdir(os.path.join(OUT, "sky")))
    print(f"page {len(html.encode()) / 1e6:.2f} MB, {len(os.listdir(os.path.join(OUT, 'sky')))} files, {size / 1e6:.1f} MB;",
          {m: (len(d["prompts"]), d["L"], d["q"]) for m, d in lists.items()})

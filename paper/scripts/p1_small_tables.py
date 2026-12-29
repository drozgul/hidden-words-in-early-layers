"""
Paper 1 (28 Dec 2026): small tables and single numbers of the paper that need only a few lines.
  Tables 4 and S26   first word of the list of the J-lens at six tokens of one web text (run 5.12): the example with Tennis
  Tables 2A and 2B   number of control words per prompt (every other correctly completed fact of the topic counts once): median and range
  Section "Place in the list and search of the periphery"   places of Portugal in layers 5 and 6 at the last piece of the cue (13B model)
  Table S2           best place of the hidden word Athens in every layer (7B model, first experiment), and at which token
Run it with:  <python> -I scripts/p1_small_tables.py          writes figures/p1-small-tables.json
"""
import json, os, re
import numpy as np
from tokenizers import Tokenizer
P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(P1, "results"); tk = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json")); word = lambda t: tk.decode([int(t)]); clean = lambda t: re.sub(r"\s+", "", t.replace("\u200b", "")) or "(space)"; LG = json.load(open(os.path.join(P1, "figures", "p1-layer-groups.json"))); O = {}
# ---------- the example with Tennis
texts = np.load(os.path.join(P1, "data", "p1-run512-texts.npz"))["ids"]; s = next(i for i in range(200) if "cantilevered roof" in tk.decode([int(t) for t in texts[i][1:]])); assert "tennis" not in tk.decode([int(t) for t in texts[s][1:]]).lower()
def lists(m): z = np.load(os.path.join(R, "run 5.12", f"p1-run512-{m}.npz")); T = [word(t) for t in texts[s][z["positions"]]]; a = next(i for i in range(len(T) - 3) if T[i + 3] == " U" and T[i + 4] == "STA"); return [clean(T[i]) for i in range(a, a + 6)], [[clean(word(z["top1"][l, s, i])) for i in range(a, a + 6)] for l in range(z["top1"].shape[0])], [clean(word(z["pred"][s, i])) for i in range(a, a + 6)]
for m in ("7B", "13B"):
    tokens, first, predicted = lists(m); w0, w1 = LG[m]["workspace"]; same = [l for l, v in enumerate(first) if [q.lower() for q in v] == ["tennis"] * 6]; O[f"Tennis, {m}"] = dict(tokens=tokens, first_word_by_layer=first, group=["sensory" if l < w0 else "workspace" if l <= w1 else "motor" for l in range(len(first))], predicted_next=predicted, layers_with_tennis_at_all_six_tokens=same); print(m, "Tennis at all six tokens in layers", same, "| workspace", [w0, w1])
# ---------- control words per prompt
IT = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"), encoding="utf8"))["items"]}; low = lambda t: re.sub("[^a-z]", "", t.lower())
for lab, f in (("first experiment, 7B", "run 5.9 with the program of run 5.10/p1-run510-7B.npz"), ("second experiment, 7B", "run 5.10/7B/p1-run510-7B.npz"), ("both experiments, 13B", "run 5.10/13B/p1-run510-13B.npz")):
    z = np.load(os.path.join(R, *f.split("/"))); G = [IT[str(n)] for n, c, k in zip(z["name"], z["cond"], z["ok"]) if c == 0 and k == 1]; n = [sum(y["family"] == x["family"] and low(y["hidden"]) != low(x["hidden"]) for y in G) for x in G]; v = [k for k in n if k]; O[f"control words per prompt, {lab}"] = dict(prompts=len(G), median=float(np.median(v)), smallest=min(v), largest=max(v), prompts_without_control_word=len(n) - len(v)); print(lab, O[f"control words per prompt, {lab}"])
# ---------- Portugal just before it is shown (z is the 13B model)
i = int(np.flatnonzero((z["name"] == "twostep4-portugal") & (z["cond"] == 0))[0]); a = int(z["offsets"][i]); t = IT["twostep4-portugal"]["cue_tokens"][0][-1]; O["Portugal, last piece of the cue, 13B"] = {f"layer {l}": int(z["place"][a + t, l]) for l in range(0, 13)}; print("Portugal at", repr(word(z["token_ids"][a + t])), O["Portugal, last piece of the cue, 13B"])
z = np.load(os.path.join(R, "run 5.9 with the program of run 5.10", "p1-run510-7B.npz")); i = int(np.flatnonzero((z["name"] == "twostep4-athens") & (z["cond"] == 0))[0]); a, b = int(z["offsets"][i]), int(z["offsets"][i + 1]); Q = z["place"][a:b]; O["Athens, best place in every layer, 7B"] = [[clean(word(z["token_ids"][a + int(Q[:, l].argmin())])), int(Q[:, l].min())] for l in range(16)]; print("Athens:", O["Athens, best place in every layer, 7B"])
json.dump(O, open(os.path.join(P1, "figures", "p1-small-tables.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False)

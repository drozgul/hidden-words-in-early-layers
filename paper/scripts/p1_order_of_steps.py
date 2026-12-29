"""
Paper 1 (27 Dec 2026, description, after the run): which is shown first, the hidden word or the answer? At the name and at the last token; all layers; prompts completed correctly whose answer is one word on the list of words.
Also the first layer of each (middle value).      Run it with:  <python> -I scripts/p1_order_of_steps.py "<run folder>" [label]      (P1_MODEL=13B for the 13B)      Writes figures/p1-order-of-steps-<label>.json
"""
import json, os, re, sys, types
import numpy as np
MODEL = os.environ.get("P1_MODEL", "7B"); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"
an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
z = {k: v for k, v in np.load(os.path.join(run, f"p1-run510-{MODEL}.npz")).items()}; num = {str(w): i for i, w in enumerate(z["forms"])}; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; n = int(z["n_layers"]); F, ALL = [], 0
for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")):
    i = row.get((x["name"], 0))
    if i is None or z["ok"][i] != 1: continue
    ALL += 1; A = {num[str(q).strip().lower()] for q in x["answers"][0] if re.fullmatch(r"[A-Za-z]+", str(q).strip()) and str(q).strip().lower() in num}
    if not A: continue
    a, b = z["offsets"][i], z["offsets"][i + 1]; L = z["top"][a:b, :, :10]; h = num[an.plain(x["hidden"])]; first = lambda M, S: next((l for l in range(n - 1) if np.isin(M[:, l], list(S)).any()), 99); cue = L[x["cue_tokens"][0]]; last = L[-1:]; F.append([first(cue, {h}), first(cue, A), first(last, {h}), first(last, A)])
F = np.array(F); O = {"right": ALL, "n": len(F)}
for lab, j in (("at the name", 0), ("at the last token", 2)):
    h, a = F[:, j], F[:, j + 1]; both = (h < 99) & (a < 99); O[lab] = dict(hidden_first=int((h < a).sum()), same_layer=int(((h == a) & (h < 99)).sum()), answer_first=int((a < h).sum()), neither=int(((h == 99) & (a == 99)).sum()), both_shown=int(both.sum()), hidden_first_both=int((both & (h < a)).sum()), same_both=int((both & (h == a)).sum()), answer_first_both=int((both & (a < h)).sum()), middle_layer_hidden=float(np.median(h[h < 99])), middle_layer_answer=float(np.median(a[a < 99]))); print(lab, O[lab])
json.dump(O, open(os.path.join(P1, "figures", f"p1-order-of-steps-{label}.json"), "w"), indent=1); print({k: O[k] for k in ("right", "n")})

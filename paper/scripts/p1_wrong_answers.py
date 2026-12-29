"""
Paper 1, supplement (the author's idea, 26 Dec 2026): prompts that the model answered WRONGLY. Where does it go wrong? Description, saved readings of run 5.10.
  early = hidden word in the top 10 at some token, first half of the layers;  arrives = in the top 10 at the last token, second half;  right answer shown = its first word in the top 10 at the last token, second half
Run it with:  <python> -I scripts/p1_wrong_answers.py "<run folder with p1-run510-7B.npz>" [label]       Writes figures/p1-wrong-answers-<label>.json
"""
import json, os, re, sys, types
import numpy as np
MODEL = os.environ.get("P1_MODEL", "7B"); P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); run, label = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "run"; an = types.ModuleType("an"); an.__file__ = os.path.join(P1, "scripts", "p1_run510_analyze.py"); exec(compile(open(an.__file__, encoding="utf8").read().replace('if __name__ == "__main__":', "if False:"), "an", "exec"), an.__dict__)
z = np.load(os.path.join(run, f"p1-run510-{MODEL}.npz")); top, off, ok, place, ans = z["top"][:, :, :10], z["offsets"], z["ok"], z["place"], z["answer"]; num = {str(w): i for i, w in enumerate(z["forms"])}; row = {(str(n), int(c)): i for i, (n, c) in enumerate(zip(z["name"], z["cond"]))}; R = []; HALF = int(z["n_layers"]) // 2
for x in an.load_items(os.path.join(P1, "data", "p1-run510-all.json")):
    i = row.get((x["name"], 0))
    if i is None: continue
    s = slice(off[i], off[i + 1]); P, L = place[s], top[s]; early = bool((P[:, :HALF] <= 10).any()); last = P[-1, HALF:] <= 10; A = {num[w.lower()] for a in x["answers"][0] for w in re.findall(r"[A-Za-z]+", str(a))[:1] if w.lower() in num}; al = np.isin(L[-1, HALF:], list(A)).any(1) if A else None
    R.append(dict(topic=x["family"], right=int(ok[i]) == 1, early=early, arrive=bool(last.any()), layer=int(HALF + np.argmax(last)) if last.any() else 99, answer=None if al is None else bool(al.any()), alayer=99 if al is None or not al.any() else int(HALF + np.argmax(al)), q=x["sentences"][0][6:].strip(), h=x["hidden"], want=x["answers"][0][0], got=str(ans[i]).strip()[:40]))
def wrote_hidden(r):                                                          # the first line of the written answer contains the hidden word (or a form of it) but not the right answer
    line = re.split(r"[\n.]", r["got"])[0].lower(); return any(w[:4] == r["h"].lower()[:4] for w in re.findall(r"[a-z]+", line) if len(w) > 2) and r["want"].lower()[:5] not in line
WR = [r for r in R if not r["right"]]; stopped = [r for r in WR if wrote_hidden(r)]
O = {}; iv = lambda v, t: an.interval(np.array(v, float), np.array(t), 95)
for lab, S in (("right", [r for r in R if r["right"]]), ("wrong", [r for r in R if not r["right"]])):
    t = [r["topic"] for r in S]; E = [r for r in S if r["early"]]; W = [r for r in S if r["answer"] is not None]; arr = [r["layer"] for r in S if r["arrive"]]
    O[lab] = dict(n=len(S), early=iv([r["early"] for r in S], t), arrives=iv([r["arrive"] for r in S], t), arrives_if_early=iv([r["arrive"] for r in E], [r["topic"] for r in E]), first_layer_of_arrival_middle=float(np.median(arr)), right_answer_shown_at_the_end=iv([r["answer"] for r in W], [r["topic"] for r in W]), n_with_word_answer=len(W), not_early=sum(not r["early"] for r in S), early_but_not_arrived=sum(r["early"] and not r["arrive"] for r in S), early_and_arrived=sum(r["early"] and r["arrive"] for r in S), not_early_but_arrived=sum(not r["early"] and r["arrive"] for r in S)); print(lab, O[lab])
alone = [r for r in stopped if re.split(r"[\n.]", r["got"])[0].lower().strip(" \"'").startswith(r["h"].lower()[:4]) or re.split(r"[\n.]", r["got"])[0].lower().strip() == "las vegas"]; O["alone"] = dict(n=len(alone), examples=[[r["h"], r["want"], r["got"]] for r in alone]); print("the hidden word alone:", len(alone), [(r["h"], re.split(r"[\n.]", r["got"])[0]) for r in alone]); print("with a wrong last step:", [(r["h"], r["want"], re.split(r"[\n.]", r["got"])[0]) for r in stopped if r not in alone])
O["wrong: the model wrote the hidden word itself"] = dict(n=len(stopped), of=len(WR), examples=[[r["h"], r["want"], r["got"]] for r in stopped]); print("wrote the hidden word itself:", len(stopped), "of", len(WR), [(r["h"], r["got"][:22]) for r in stopped][:12])
json.dump(O, open(os.path.join(P1, "figures", f"p1-wrong-answers-{label}.json"), "w"), indent=1); print("\nexamples, wrong answers although the hidden word reached the end:"); [print(f"  [{r['h']}] {r['q'][:78]} -> wanted {r['want']}, wrote: {r['got']!r}, right answer shown: {r['answer']}") for r in [r for r in R if not r["right"] and r["early"] and r["arrive"]][::7][:12]]

"""Paper 1: tests the data of the page "Change the hidden word". Only from the data of the page, it calculates again the values
of Tables S38, S39, S40, S42, S44 and Figure S8, and compares them with the results of the analysis.

Run it with:  <python> -I scripts/p1_exchange_page_test.py
"""
import json
import os

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
load = lambda n: json.load(open(os.path.join(P1, "figures", n), encoding="utf8"))
PAGE, RESULT, FOURTH, MORE = (load(n) for n in ("p1-exchange-page.json", "p1-run514-analysis.json", "p1-run514-amendment4.json",
                                                "p1-run514-more.json"))
good = bad = 0


def compare(name, mine, theirs) -> None:
    global good, bad
    if theirs is not None and mine is not None and abs(mine - theirs) < .051 or mine is theirs is None:
        good += 1
    else:
        bad += 1
        print("DIFFERENT", name, mine, theirs)


share = lambda marks: 100 * sum(marks) / len(marks) if marks else None
for model, m in PAGE["models"].items():
    part, second = RESULT[model]["part 3"], [p for p in m["pairs"] if PAGE["facts"][p["f"]]["e"] == 2]
    tests = [p for p in second if "w" not in p]             # first prompts that the untouched model completed correctly
    kept = [p for p in second if p["s"][0][1] == 0]         # the same for the second prompts
    compare("number of first prompts", len(tests), part["n of the tests"][0])
    compare("number of second prompts", len(kept), part["n of the tests"][1])
    k = 1
    for block in ("sensory layers", "first third"):
        for kind in ("exchange", "control", "random"):
            for dose in ("0.5", "1.0", "2.0", "4.0"):
                entry = part[f"{block} | dose {dose}"][kind]
                compare(f"{model} {block} {kind} {dose}: partner", share([p["r"][k][1] == 1 for p in tests]), entry["partner"][0])
                compare(f"{model} {block} {kind} {dose}: lost", share([p["s"][k][1] != 0 for p in kept]), entry["lost_second"][0])
                if kind == "control":
                    known = [p for p in tests if p["q"]]
                    # answer of the control word; prompts in which it is also the partner's answer count as well
                    marks = [p["r"][k][1] == 3 or (p["r"][k][1] == 1 and PAGE["facts"][p["p"]]["a"] == p["q"]) for p in known]
                    compare(f"{model} {block} control word {dose}", share(marks),
                            MORE[model]["control words"][f"{block} | dose {dose}"]["control move, answer of the second control word"][0])
                k += 1
    words = part["hidden words at the last token"]          # Table S42: any layer, last token
    for number, name in [(0, "untouched")] + [(1 + k, f"exchange, dose {d}") for k, d in enumerate(("0.5", "1.0", "2.0", "4.0"))] \
            + [(5 + k, f"control, dose {d}") for k, d in enumerate(("0.5", "1.0", "2.0", "4.0"))]:
        for w, word in enumerate(("own hidden word", "hidden word of the partner")):
            compare(f"{model} last token {name} {word}", share([p["l"][0][number][w] != 0 for p in tests]), words[f"{name} | last token | {word}"][0])
    curve = part["layer by layer"]["one layer | dose 2.0"]
    for layer in range(m["depth"]):
        compare(f"{model} one layer {layer}", share([p["y"][layer][1] == 1 for p in tests]), curve[layer]["partner"][0])
    for e in FOURTH[model]["by_layer"]:
        on = [p for p in tests if p["g"][0] >> e["layer"] & 1]
        off = [p for p in tests if not p["g"][0] >> e["layer"] & 1]
        compare(f"{model} shown in layer {e['layer']}", len(on), e["n_shown"])
        compare(f"{model} if shown {e['layer']}", share([p["y"][e["layer"]][1] == 1 for p in on]), e["shown"])
        compare(f"{model} if not shown {e['layer']}", share([p["y"][e["layer"]][1] == 1 for p in off]), e["not_shown"])
    for kind, label in (("KC", "all"), ("K", "names"), ("C", "descriptions")):
        rows = [a["m"][model] for a in PAGE["anthropic"] if a["k"] in kind]
        for spot, place in ((0, "cue"), (1, "last token")):
            for stop, layers in ((m["third"], "first third"), (m["sensory"], "sensory layers")):
                compare(f"{model} Anthropic {label} {place} {layers}", share([r[spot] & ((1 << stop) - 1) != 0 for r in rows]),
                        RESULT[model]["part 2"][label][f"{place} | {layers}"][0])
        if label == "all":
            compare(f"{model} Anthropic completed", sum(r[2] for r in rows), RESULT[model]["part 2"]["completed correctly"]["n"])
print(f"{good} values equal, {bad} different")

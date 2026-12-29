"""Paper 1: builds the interactive page "Change the hidden word" from its template and data.

Run it with:  <python> -I scripts/p1_exchange_page.py ["<output file>"]
Reads         scripts/p1_exchange_page.html, figures/p1-exchange-page.json (made by p1_exchange_page_data.py) and the result files
Writes        "Change the hidden word.html" (one file, works without the internet)
"""
import json
import os
import sys

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P1, "Change the hidden word.html")
load = lambda n: json.load(open(os.path.join(P1, "figures", n), encoding="utf8"))
data, result, third, fourth = (load(n) for n in ("p1-exchange-page.json", "p1-run514-analysis.json", "p1-run514-amendment3.json",
                                                 "p1-run514-amendment4.json"))
EXAMPLES = {"7B": ("p510-056-morocco", "p510-069-peru", "p510-049-yemen", "p510-130-istanbul", "p510-280-mosque", "p510-024-china",
                   "p510-001-italy", "twostep4-portugal"),
            "13B": ("p510-357-australia", "p510-049-yemen", "p510-053-ethiopia", "p510-056-morocco", "twostep4-portugal", "p510-024-china",
                    "p510-063-mali", "p510-127-rome", "p510-001-italy")}
data["good"], data["tests"] = {}, {}
for model, names in EXAMPLES.items():
    facts = [p["f"] for p in data["models"][model]["pairs"] if "w" not in p]
    data["good"][model] = [next(f for f in facts if f.startswith(n)) for n in names]
    test23 = next(v for k, v in third[model].items() if k.startswith("23"))
    data["tests"][model] = dict(shown=test23["shares"][0], other=test23["shares"][1], n=test23["n"], same=fourth[model]["value"][0])


def two(get) -> str:
    return " and ".join(f"{get(result[m]['part 3']):.1f}% ({m})" for m in ("7B", "13B"))


partner = lambda block, dose, kind="exchange": (lambda p: p[f"{block} | dose {dose}"][kind]["partner"][0])
most = max(result[m]["part 3"][f"sensory layers | dose {d}"]["control"]["partner"][0] for m in result for d in ("1.0", "2.0"))
CLAIMS = f"""
<p><b>A word that is written into the cue can decide the answer.</b> With the exchange in all sensory layers (the layers before the workspace), the answer followed the new word in {two(partner("sensory layers", "1.0"))} of the prompts at strength 1, and in {two(partner("sensory layers", "2.0"))} at strength 2. After the control move, this happened in at most {most:.1f}%. At strength 1, a large part of the effect ran through the directions of the answers: without them, it was {two(partner("sensory layers", "1.0", "without"))}.</p>
<p><b>The new word arrives at the end of the prompt.</b> At strength 1, the J-lens showed the new word at the last token in {two(lambda p: p["hidden words at the last token"]["exchange, dose 1.0 | last token | hidden word of the partner"][0])} of the prompts, and at strength 2 in {two(lambda p: p["hidden words at the last token"]["exchange, dose 2.0 | last token | hidden word of the partner"][0])}.</p>
<p><b>The first third of the layers can be enough, but only with a larger move.</b> With the exchange in only these layers, the answer followed the new word in {two(partner("first third", "1.0"))} at strength 1, and in {two(partner("first third", "2.0"))} at strength 2.</p>
<p><b>The exchange also changes answers that do not need the hidden word.</b> At strength 2, {two(lambda p: p["sensory layers | dose 2.0"]["exchange"]["lost_second"][0])} of these answers changed. After the control move, it was {two(lambda p: p["sensory layers | dose 2.0"]["control"]["lost_second"][0])}, and after a random move {two(lambda p: p["sensory layers | dose 2.0"]["random"]["lost_second"][0])}.</p>
<p><b>What we cannot say.</b> The answer was changed by a word that we wrote into the cue. This does not prove that the untouched model uses its own hidden word. Our first planned tests, with a weaker exchange or with fewer layers, were not passed. Seven further tests were fixed after the results of the 7B model, and the 13B model passed all of them. The control move is no neutral change at strength 2, because it also writes a word into the cue.</p>"""
page = open(os.path.join(P1, "scripts", "p1_exchange_page.html"), encoding="utf8").read()
assert page.count("⟦DATA⟧") == 1 and page.count("⟦CLAIMS⟧") == 1
text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
page = page.replace("⟦DATA⟧", text).replace("⟦CLAIMS⟧", CLAIMS)
assert "⟦" not in page and "—" not in page
open(OUT, "w", encoding="utf8").write(page)
print(os.path.basename(OUT), f"{os.path.getsize(OUT) / 1e3:.0f} KB; first examples:", {m: len(v) for m, v in data["good"].items()})

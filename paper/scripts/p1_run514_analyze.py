"""Paper 1, run 5.14: starts the analysis (core/analyse514.py) and writes the results.

Run it with:  <python> -I scripts/p1_run514_analyze.py ["<folder with the results>"]
Writes        figures/p1-run514-analysis.json and results/run 5.14/p1-run514-analysis.txt
"""
import json
import os
import sys

import numpy as np
from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
from core.analyse514 import Study, analyse, summary  # noqa: E402


def earlier_results(inputs: dict) -> tuple[dict, dict, dict]:
    """Run 5.10: which first prompts were completed correctly? Run 5.13: places at the cue."""
    right, main, places = {}, {}, {}
    for model in ("7B", "13B"):
        z = np.load(os.path.join(P1, "results", "run 5.10", model, f"p1-run510-{model}.npz"))
        first = z["cond"] == 0
        right[model] = {str(n): bool(o) for n, o in zip(z["name"][first], z["ok"][first])}
        main[model] = {n for n, o in right[model].items() if o}
        z = np.load(os.path.join(P1, "results", "run 5.13", f"p1-run513-{model}.npz"))
        words, token, word = [str(w) for w in z["words"]], z["pair_token"], z["pair_word"]
        place, start = z["place"], z["offsets"]
        cues = {(p["fact"], p["prompt"]): p["cue"] for p in inputs["prompts"]}
        places[model] = {}
        for i, (n, c) in enumerate(zip(z["name"], z["cond"])):
            if c != 0 or str(n) not in inputs["facts"]:
                continue
            a, b = np.searchsorted(token, [start[i], start[i + 1]])
            mine = np.flatnonzero(word[a:b] == words.index(inputs["facts"][str(n)]["hidden"])) + a
            places[model][str(n)] = place[:, mine[np.array(cues[str(n), "first"])]]
    return right, main, places


def main() -> None:
    folder = sys.argv[1] if len(sys.argv) > 1 else os.path.join(P1, "results", "run 5.14")
    inputs = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
    tokenizer = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer",
                                                 "tokenizer.json"))

    def decode(ids):
        return tokenizer.decode([int(t) for t in ids], skip_special_tokens=False)

    right, correct, places = earlier_results(inputs)
    study = Study(inputs, decode, correct)
    results = {m: analyse(study, folder, m, right[m], places[m]) for m in ("7B", "13B")
               if os.path.exists(os.path.join(folder, f"p1-run514-{m}-cue.npz"))}
    test = len(sys.argv) > 1
    target = os.path.join(folder if test else os.path.join(P1, "figures"), "p1-run514-analysis.json")
    json.dump(results, open(target, "w", encoding="utf8"), indent=1)
    text = summary(results)
    open(os.path.join(folder, "p1-run514-analysis.txt"), "w", encoding="utf8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

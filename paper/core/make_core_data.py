"""Makes the small data files of the paper (core-data/) from the large saved readouts.

places.csv.gz         one row per model, prompt and layer: best place of the hidden word before the cue, at the
                      cue, after the cue and at the last token (1 = first word of the list)
control-words.csv.gz  one row per model, prompt and control word: one digit per layer (1 = shown, that is, among
                      the first ten words), at the cue, at any token and at the last token
Both files contain only prompts of facts whose first prompt was completed correctly, and the first two prompts;
places.csv.gz also contains the wrongly completed facts and the third prompts.

Run it with:  <python> -I core/make_core_data.py
"""
import csv
import gzip
import io
import json
import os
import sys

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, P1)
from core.analyse514 import Study  # noqa: E402

FILES = [("7B", "second", "run 5.10/7B/p1-run510-7B.npz"),
         ("7B", "first", "run 5.9 with the program of run 5.10/p1-run510-7B.npz"),
         ("13B", "both", "run 5.10/13B/p1-run510-13B.npz")]


def writer(name: str):
    """A csv file that is packed without a time stamp: the same data give the same file."""
    text = io.StringIO()
    return text, csv.writer(text, lineterminator="\n"), os.path.join(P1, "core-data", name)


def store(text: io.StringIO, path: str) -> None:
    with open(path, "wb") as file:
        file.write(gzip.compress(text.getvalue().encode("utf8"), 9, mtime=0))
    print(os.path.basename(path), round(os.path.getsize(path) / 1e6, 2), "MB,", text.getvalue().count("\n") - 1, "rows")


def digits(shown: np.ndarray) -> str:
    return "".join("1" if x else "0" for x in shown)


def main() -> None:
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
    inputs = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
    items = {x["name"]: x for x in json.load(open(os.path.join(P1, "data", "p1-run510-all.json"),
                                                  encoding="utf8"))["items"]}
    os.makedirs(os.path.join(P1, "core-data"), exist_ok=True)
    text_a, places, path_a = writer("places.csv.gz")
    text_b, controls, path_b = writer("control-words.csv.gz")
    places.writerow(["model", "fact", "topic", "experiment", "prompt", "completed_correctly", "layer", "before_cue",
                     "cue", "after_cue", "last_token"])
    controls.writerow(["model", "fact", "topic", "experiment", "prompt", "control_word", "at_cue", "any_token",
                       "last_token"])
    for model, _, file in FILES:
        z = np.load(os.path.join(P1, "results", file))
        place, top, forms = z["place"], z["top"][:, :, :10], [str(w) for w in z["forms"]]
        number = {w: k for k, w in enumerate(forms)}
        right = {str(n) for n, c, ok in zip(z["name"], z["cond"], z["ok"]) if c == 0 and ok}
        study = Study(inputs, lambda ids: tokenizer.decode([int(t) for t in ids], skip_special_tokens=False),
                      {model: right})
        for i, (name, c) in enumerate(zip(z["name"], z["cond"])):
            name, c = str(name), int(c)
            x, a, b = items[name], int(z["offsets"][i]), int(z["offsets"][i + 1])
            cue = x["cue_tokens"][c]
            experiment = "second" if x["set"] == "new" else "first"
            block = place[a:b]
            groups = [block[:cue[0]], block[cue], block[cue[-1] + 1:], block[-1:]]
            best = [g.min(0) if len(g) else np.zeros(block.shape[1], int) for g in groups]
            for layer in range(block.shape[1]):
                places.writerow([model, name, x["family"], experiment, c + 1, int(z["ok"][i]), layer,
                                 *[int(v[layer]) or "" for v in best]])
            if name not in right or c > 1:
                continue
            banned, stems = study.forbidden(name) if c == 0 else forbidden(study, x["sentences"][1], z, a, b)
            lists = top[a:b]
            for word in study.control_words(model, name):
                allowed = word not in banned and word[:4] not in stems
                seen = (lists == number[word]).any(-1) & allowed
                controls.writerow([model, name, x["family"], experiment, c + 1, word, digits(seen[cue].any(0)),
                                   digits(seen.any(0)), digits(seen[-1])])
    store(text_a, path_a)
    store(text_b, path_b)


def forbidden(study: Study, sentence: str, z, a: int, b: int) -> tuple[set[str], set[str]]:
    """The same rule as Study.forbidden, for the second prompt."""
    import re
    words = set()
    for w in re.findall("[a-z]+", sentence.lower()):
        words |= {w, w + "s", w.rstrip("s")}
    pieces = [study.decode([t]).strip().lower() for t in z["token_ids"][a:b]]
    return words, {p[:4] for p in pieces if p.isalpha()}


if __name__ == "__main__":
    main()

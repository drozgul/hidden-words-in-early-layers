"""Paper 1, run 5.14: adds the accepted answers to the list of the changed second prompts (for Table S43).
The list itself is made by the frozen program p1_run514_more.py.

Run it with:  <python> -I scripts/p1_run514_list_with_answers.py
Reads         results/run 5.14/p1-run514-second-prompts.tsv
Writes        results/run 5.14/p1-run514-second-prompts-and-answers.tsv
"""
import json
import os

from tokenizers import Tokenizer

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER = os.path.join(P1, "results", "run 5.14")
INPUTS = json.load(open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), encoding="utf8"))
TOKENIZER = Tokenizer.from_file(os.path.join(os.path.dirname(P1), "OLMo-2-7B tokenizer", "tokenizer.json"))
answers = {TOKENIZER.decode(p["ids"], skip_special_tokens=False): INPUTS["facts"][p["fact"]]["answers"][1]
           for p in INPUTS["prompts"] if p["prompt"] == "second"}
with open(os.path.join(FOLDER, "p1-run514-second-prompts.tsv"), encoding="utf8") as file:
    head, *rows = [line.rstrip("\n").split("\t") for line in file]
rows = [head + ["accepted answers"]] + [r + ["; ".join(answers[r[2]])] for r in rows]
with open(os.path.join(FOLDER, "p1-run514-second-prompts-and-answers.tsv"), "w", encoding="utf8") as file:
    file.write("\n".join("\t".join(r) for r in rows) + "\n")
print(len(rows) - 1, "prompts")

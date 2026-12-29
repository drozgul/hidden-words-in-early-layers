"""Paper 1, run 5.14, amendment 2: the 13B notebook hides the warnings of Hugging Face (real errors are still shown).

Only the first cell (Google Drive) gets two new lines. The program in the second cell stays as it is.

Run it with:  <python> -I scripts/p1_make_run514_quiet.py
Reads         p1_run514_colab (13B only).ipynb
Writes        p1_run514_colab (13B only, no warnings).ipynb
"""
import json
import os

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
notebook = json.load(open(os.path.join(P1, "p1_run514_colab (13B only).ipynb"), encoding="utf8"))
program = "".join(notebook["cells"][2]["source"])
first = "".join(notebook["cells"][1]["source"])
assert "drive.mount" in first and "HF_HUB_VERBOSITY" not in first
head, rest = first.split("\n", 1)
first = head + '\nimport os\nos.environ["HF_HUB_VERBOSITY"] = "error"      # no warning about a missing Hugging Face account\n' + rest
compile(first, "first cell", "exec")
notebook["cells"][1]["source"] = first.splitlines(True)
assert "".join(notebook["cells"][2]["source"]) == program
path = os.path.join(P1, "p1_run514_colab (13B only, no warnings).ipynb")
json.dump(notebook, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(first)

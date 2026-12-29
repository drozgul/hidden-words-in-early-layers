"""Paper 1, run 5.14, amendment 1: a notebook that runs only ONE model (Colab had no A100 for both models).

The frozen program is copied word for word. Only its start part is changed: the memory check, the lens file that is
copied, and the model that is run.

Run it with:  <python> -I scripts/p1_make_run514_one_model.py 7B|13B
Writes        p1_run514_colab (7B only).ipynb or p1_run514_colab (13B only).ipynb
"""
import hashlib
import json
import os
import sys

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIZE = sys.argv[1]
NEED = {"7B": "20e9", "13B": "38e9"}[SIZE]                    # memory of the GPU in bytes
MARK = "# ================================================================== start\n"
frozen = open(os.path.join(P1, "p1_run514_program.py"), encoding="utf8").read()
digest = hashlib.sha256(frozen.encode("utf8")).hexdigest()
listed = open(os.path.join(P1, "Run 5.14 - SHA-256 of the frozen files.txt"), encoding="utf8").read()
assert digest + "  p1_run514_program.py" in listed, "this is not the frozen program"
assert frozen.count(MARK) == 1
body, start = frozen.split(MARK)


def change(old: str, new: str) -> None:
    global start
    assert start.count(old) == 1, (start.count(old), old)
    start = start.replace(old, new)


change("total_memory > 38e9, \"an A100 is needed\"", f"total_memory > {NEED}, \"this GPU is too small\"")
change("    for _name, _, _bytes in LENS.values():\n", f"    for _name, _, _bytes in [LENS[\"{SIZE}\"]]:      # amendment 1: one model\n")
change('''    run_model("7B")
    shutil.copyfile(save_all(), _safe + "p1-run514-7B-only.zip")
    run_model("13B")
    _path = save_all()
    shutil.copyfile(_path, _safe + "p1-run514-all.zip")
''', f'''    INFO["amendment"] = "1: only the {SIZE} model in this session"
    run_model("{SIZE}")
    _path = save_all()
    shutil.copyfile(_path, _safe + "p1-run514-{SIZE}-only.zip")
''')
program = body + MARK + start
compile(program, "program", "exec")
notebook = json.load(open(os.path.join(P1, "p1_run514_colab.ipynb"), encoding="utf8"))
assert "".join(notebook["cells"][2]["source"]) == frozen
notebook["cells"][2]["source"] = program.splitlines(True)
text = "".join(notebook["cells"][0]["source"])
notebook["cells"][0]["source"] = (text + f"\n\n**Amendment 1:** this copy runs only the {SIZE} model. All calculations are "
                                  "word for word those of the frozen program.").splitlines(True)
if SIZE == "7B":
    notebook["metadata"]["colab"]["gpuType"] = "L4"
path = os.path.join(P1, f"p1_run514_colab ({SIZE} only).ipynb")
json.dump(notebook, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(os.path.basename(path), "| program", hashlib.sha256(program.encode("utf8")).hexdigest()[:16],
      "| unchanged part:", len(body), "characters")

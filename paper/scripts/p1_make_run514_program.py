"""Paper 1, run 5.14: joins the modules core/lens.py, core/interventions.py and core/run514.py and the
inputs into ONE program file for Colab. The code is copied word for word from the tested modules.

Run it with:  <python> -I scripts/p1_make_run514_program.py "<plan file>"
Writes        p1_run514_program.py and p1_run514_colab.ipynb (the same program as one cell of a notebook)
"""
import base64
import gzip
import hashlib
import json
import os
import sys

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUTURE = "from __future__ import annotations\n"
LENS = {"7B": ["exp5-lens-average-f16.npy",
               "97cf1ae8de9749b54eed3b8629bdfe5b5df80a46e8b7bda424e7225a5a640803", 1040187520],
        "13B": ["p1-run510-13B-J-lens-average-f16.npy",
                "90667e7294cc0d8a4d554a5fe97e362c9c25149ba0b2fef3be14287a843856ec", 2044723328]}
START = '''

# ================================================================== start
if __name__ == "__main__" and not TEST:
    import shutil
    import transformers
    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| transformers",
          transformers.__version__, flush=True)
    _version = tuple(int(v) for v in transformers.__version__.split(".")[:2])
    assert (5, 20) <= _version < (5, 40), "tested with transformers 5.24 and 5.27"
    assert torch.cuda.get_device_properties(0).total_memory > 38e9, "an A100 is needed"
    INFO.update(torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(0))
    for _name, _, _bytes in LENS.values():
        _source = "/content/drive/MyDrive/New/" + _name
        assert os.path.getsize(_source) == _bytes, _name + " is not complete in the Drive"
        shutil.copyfile(_source, "/content/" + _name)
        print("copied", _name, flush=True)
    _safe = "/content/drive/MyDrive/New/"                  # a second copy, if the download fails
    run_model("7B")
    shutil.copyfile(save_all(), _safe + "p1-run514-7B-only.zip")
    run_model("13B")
    _path = save_all()
    shutil.copyfile(_path, _safe + "p1-run514-all.zip")
    from google.colab import files
    files.download(_path)
'''


TEXT = """# Paper 1 · Run 5.14 · The cue alone, Anthropic's prompts, and Portugal becomes Spain

**Plan:** `{plan_name}` (SHA-256 `{plan}…`). **Program:** SHA-256 `{program}…`.

1. The machine must be an **A100**. 2. Runtime → **Run all**. 3. Allow the access to Google Drive (the two J-lens files
are in the folder New). 4. At the end, one zip file is downloaded. Then **Runtime → Disconnect and delete runtime**."""
MOUNT = """# 1 · Google Drive: the two J-lens files
from google.colab import drive
drive.mount("/content/drive")"""


def notebook(cells) -> dict:
    """A Colab notebook for an A100 from (type, text) pairs."""
    made = []
    for number, (kind, text) in enumerate(cells):
        cell = dict(cell_type=kind, id=f"run514-{number}", metadata={}, source=text.splitlines(True))
        made.append(cell if kind == "markdown" else {**cell, "execution_count": None, "outputs": []})
    return dict(nbformat=4, nbformat_minor=5, cells=made,
                metadata=dict(accelerator="GPU", colab=dict(gpuType="A100", provenance=[]),
                              kernelspec=dict(name="python3", display_name="Python 3")))


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    plan = sha(open(os.path.join(P1, sys.argv[1]), "rb").read())
    inputs = open(os.path.join(P1, "data", "run 5.14", "run514-inputs.json"), "rb").read()
    packed = base64.b64encode(gzip.compress(inputs, 9, mtime=0)).decode()
    lines = "\n".join(f'    "{packed[k:k + 100]}"' for k in range(0, len(packed), 100))
    parts = []
    for name in ("lens.py", "interventions.py", "run514.py"):
        text = open(os.path.join(P1, "core", name), encoding="utf8").read()
        parts.append(f"\n# {'=' * 66} core/{name}\n" + text.replace(FUTURE, "# (one future import at the top)\n"))
    data = (f"\n# {'=' * 66} inputs (made by scripts/p1_make_run514_inputs.py)\n"
            f'LENS = {LENS!r}\nINPUT_SHA = "{sha(inputs)}"\nPLAN_SHA = "{plan}"\n'
            "import base64\nimport gzip\n"
            f"_PACKED = (\n{lines})\n"
            "_raw = gzip.decompress(base64.b64decode(_PACKED))\n"
            'assert hashlib.sha256(_raw).hexdigest() == INPUT_SHA, "the inputs are damaged"\n'
            "INPUTS = json.loads(_raw)\n"
            'INFO.update(inputs_sha256=INPUT_SHA, plan_sha256=PLAN_SHA)\n')
    program = ('"""Paper 1, run 5.14, one file for Colab (made by scripts/p1_make_run514_program.py)."""\n'
               + FUTURE + "".join(parts) + data + START)
    compile(program, "p1_run514_program.py", "exec")
    path = os.path.join(P1, "p1_run514_program.py")
    open(path, "w", encoding="utf8").write(program)
    digest = sha(program.encode("utf8"))
    text = TEXT.format(plan_name=os.path.basename(sys.argv[1]), plan=plan[:16], program=digest[:16])
    cells = [("markdown", text), ("code", MOUNT), ("code", program)]
    json.dump(notebook(cells), open(os.path.join(P1, "p1_run514_colab.ipynb"), "w", encoding="utf8"),
              ensure_ascii=False, indent=1)
    print(f"p1_run514_program.py {os.path.getsize(path) / 1e6:.2f} MB | SHA-256 {digest[:16]} | "
          f"inputs {sha(inputs)[:16]} | plan {plan[:16]}")


if __name__ == "__main__":
    main()

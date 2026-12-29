"""Paper 1, run 5.14, amendment 5: the 13B notebook for a GPU with 24 GB (L4). Colab had no larger GPU free.

The frozen program is copied word for word. Only its start part is changed: the memory check, the loading of the model
(core/offload.py: the last blocks wait in the memory of the computer), and a safety copy of finished files in the Drive.

Run it with:  <python> -I scripts/p1_make_run514_small_gpu.py
Reads         p1_run514_colab (13B only, no warnings).ipynb
Writes        p1_run514_colab (13B, small GPU).ipynb
"""
import hashlib
import json
import os

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARK = "# ================================================================== start\n"
notebook = json.load(open(os.path.join(P1, "p1_run514_colab (13B only, no warnings).ipynb"), encoding="utf8"))
body, start = "".join(notebook["cells"][2]["source"]).split(MARK)
frozen = open(os.path.join(P1, "p1_run514_program.py"), encoding="utf8").read().split(MARK)[0]
assert body == frozen, "the calculations are not the frozen ones"
tool = open(os.path.join(P1, "core", "offload.py"), encoding="utf8").read()
tool = tool[tool.index("def split_model"):]
LOAD = '''

def load_in_parts(size: str):
    """The same as load(), but the last blocks of the model wait in the memory of the computer (amendment 5)."""
    from transformers import AutoModelForCausalLM
    plan = MODELS[size]
    dtype = torch.float32 if DEVICE == "cpu" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(plan["name"], revision=plan["revision"], dtype=dtype)
    model.eval()
    model.requires_grad_(False)
    assert model.config.num_hidden_layers == plan["blocks"] and not model.config.tie_word_embeddings
    assert model.dtype == dtype, model.dtype
    file, digest, size_in_bytes = LENS[size]
    path = os.environ.get("P1_LENS_" + size, "/content/" + file)
    if not TEST:
        assert os.path.getsize(path) == size_in_bytes, f"{file} is not complete"
        found = hashlib.file_digest(open(path, "rb"), "sha256").hexdigest()
        assert found == digest, f"{file} is damaged"
    lens = torch.from_numpy(np.load(path)).to(DEVICE)
    unembedding = model.lm_head.weight[:VOCABULARY].to(DEVICE).float()
    stay = split_model(model, DEVICE, stay=int(os.environ["P1_STAY"]) if "P1_STAY" in os.environ else None)
    INFO["blocks on the GPU"] = stay
    print(f"{stay} of {plan['blocks']} blocks are on the GPU, the others wait in the memory of the computer", flush=True)
    gain = model.model.norm.weight.float()
    return model, lens, gain, unembedding, float(model.model.norm.variance_epsilon)


load = load_in_parts


'''


def change(old: str, new: str) -> None:
    global start
    assert start.count(old) == 1, (start.count(old), old)
    start = start.replace(old, new)


change('total_memory > 38e9, "this GPU is too small"', 'total_memory > 22e9, "this GPU is too small"')
change('INFO["amendment"] = "1: only the 13B model in this session"',
       'INFO["amendment"] = "1 and 5: only the 13B model; its last blocks wait in the memory of the computer"')
change('    run_model("13B")\n', '''
    def _keep_copies():
        """Copies every finished result file to the Drive, in case the connection breaks during the long run."""
        _seen = {}
        while True:
            time.sleep(60)
            for _name in sorted(os.listdir(RUN)) if os.path.isdir(RUN) else []:
                _size = os.path.getsize(os.path.join(RUN, _name))
                if _name.endswith(".npz") and _seen.get(_name) == _size:      # the size has not changed for a minute
                    shutil.copyfile(os.path.join(RUN, _name), _safe + _name)
                    _seen[_name] = "copied"
                    print("saved in the Drive:", _name, flush=True)
                elif _name.endswith(".npz") and _seen.get(_name) != "copied":
                    _seen[_name] = _size

    import threading
    threading.Thread(target=_keep_copies, daemon=True).start()
    run_model("13B")
''')
program = body + "# ------------------------------------------------------------------ amendment 5: core/offload.py\n" + tool + LOAD \
    + MARK + start
compile(program, "program", "exec")
notebook["cells"][2]["source"] = program.splitlines(True)
first = "".join(notebook["cells"][1]["source"])                       # the memory of the GPU is used without gaps
line = 'os.environ["HF_HUB_VERBOSITY"] = "error"'
assert first.count(line) == 1
notebook["cells"][1]["source"] = first.replace(line, 'os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"\n'
                                               + line).splitlines(True)
text = "".join(notebook["cells"][0]["source"])
notebook["cells"][0]["source"] = (text + "\n\n**Amendment 5:** this copy also runs on a GPU with 24 GB (L4). Half of the model waits "
                                  "in the memory of the computer. The calculations are the same; it is only slower.").splitlines(True)
notebook["metadata"]["colab"]["gpuType"] = "L4"
path = os.path.join(P1, "p1_run514_colab (13B, small GPU).ipynb")
json.dump(notebook, open(path, "w", encoding="utf8"), ensure_ascii=False, indent=1)
print(os.path.basename(path), "| program", hashlib.sha256(program.encode("utf8")).hexdigest()[:16])

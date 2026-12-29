"""Paper 1, run 5.14, amendment 5: is the 13B program for the small GPU the same calculation?

A tiny random OLMo-2 model with 40 blocks runs through the whole program two times on the Mac: once complete, and once with
the last 21 blocks waiting outside (P1_STAY = 19). All result files must be equal, number by number.

Run it with:  <python> -I scripts/p1_test_run514_small_gpu.py "<scratch folder>"
"""
import copy
import json
import os
import sys

import numpy as np

P1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDER, WIDTH, BLOCKS = sys.argv[1], 32, 40
os.environ.update(P1_LIMIT="10", P1_PAIRS="2", HF_HUB_OFFLINE="1")

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, Olmo2Config, Olmo2ForCausalLM  # noqa: E402

torch.manual_seed(7)
torch.set_num_threads(4)
config = Olmo2Config(vocab_size=100352, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=BLOCKS,
                     num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256, pad_token_id=100277,
                     eos_token_id=100265, tie_word_embeddings=False)
tiny = Olmo2ForCausalLM(config).float().eval()
with torch.no_grad():
    for p in tiny.parameters():
        if p.dim() == 2:
            p.normal_(0, 0.25)
AutoModelForCausalLM.from_pretrained = classmethod(lambda cls, *a, **k: copy.deepcopy(tiny))
lens = np.random.default_rng(1).normal(size=(BLOCKS - 1, WIDTH, WIDTH)) * 0.3 + np.eye(WIDTH)
notebooks = {"complete": "p1_run514_colab (13B only, no warnings).ipynb", "in parts": "p1_run514_colab (13B, small GPU).ipynb"}
for name, file in notebooks.items():
    out = os.path.join(FOLDER, name)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "tiny-lens.npy"), lens.astype(np.float16))
    os.environ.update(P1_BASE=out, P1_LENS_13B=os.path.join(out, "tiny-lens.npy"), P1_STAY="19")
    source = "".join(json.load(open(os.path.join(P1, file), encoding="utf8"))["cells"][2]["source"])
    space = {"__name__": "__main__"}
    exec(compile(source, file, "exec"), space)
    assert (space["load"].__name__ == "load_in_parts") == (name == "in parts")
    space["run_model"]("13B")
    print(name, "finished, blocks on the GPU:", space["INFO"].get("blocks on the GPU", "all"))
different = compared = 0
for file in sorted(os.listdir(os.path.join(FOLDER, "complete", "run5.14"))):
    if file.endswith(".npz"):
        a, b = (np.load(os.path.join(FOLDER, n, "run5.14", file)) for n in notebooks)
        for key in a.files:
            compared += a[key].size
            different += int((a[key] != b[key]).sum()) if a[key].shape == b[key].shape else a[key].size
print(f"{compared} numbers compared, {different} different:", "ALL EQUAL" if not different else "FAILED")

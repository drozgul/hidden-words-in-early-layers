"""Compares our lens program with the reference code of Anthropic (https://github.com/anthropics/jacobian-lens).

On a very small random OLMo-2 model, both programs calculate the average Jacobian of the same texts, with the
same target layer and without the first 16 tokens. The matrices must be equal. Our readout must give the same
order of the words as the reference readout. The idea of this test came from a review by Claude Fable 5.2.

Run it with:  <python> -I core/tests/test_against_reference.py <make_the_lens_7B.py> <folder that holds jlens/>
Layer i of the reference code (output of block i) has index i + 1 in our files. Since version 3 of the paper, it is layer i in the paper, too.
"""
import importlib
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from core.lens import read  # noqa: E402


def our_program(path: str) -> dict:
    """Runs make_the_lens_7B.py in its test mode (tiny model, own numeric test) and returns its names."""
    names, arguments = {"__name__": "__main__", "__file__": path}, sys.argv
    sys.argv = [path, "test"]
    try:
        exec(compile(open(path, encoding="utf8").read(), path, "exec"), names)
    finally:
        sys.argv = arguments
    return names


def reference(folder: str):
    """The module jlens.fitting, without the start file of the package (it needs more libraries)."""
    package = types.ModuleType("jlens")
    package.__path__ = [os.path.join(folder, "jlens")]
    sys.modules["jlens"] = package
    return importlib.import_module("jlens.fitting")


class Adapter:
    """The tiny model in the form that the reference code expects."""

    def __init__(self, model, ids):
        self.model, self.ids, self.tokenizer = model, ids, None
        self.n_layers, self.d_model = model.config.num_hidden_layers, model.config.hidden_size
        self.layers = model.model.layers

    def encode(self, text, *, max_length=512):
        return self.ids[:, :max_length]

    def forward(self, input_ids):
        return self.model.model(input_ids=input_ids.contiguous(), use_cache=False)


def main() -> None:
    ours, fitting = our_program(sys.argv[1]), reference(sys.argv[2])
    model, texts = ours["model"], ours["TEXTS"]
    blocks, width = model.config.num_hidden_layers, model.config.hidden_size
    assert fitting.SKIP_FIRST_N_POSITIONS == 16 == ours["SKIP_FIRST"], "both leave out the first 16 tokens"
    largest = 0.0
    for row in texts:
        ids = torch.tensor(row[None])
        mine = ours["jacobian_text"](ids, ours["DIM_BATCH"])
        theirs, _, _ = fitting.jacobian_for_prompt(
            Adapter(model, ids), "text", list(range(blocks - 2)), target_layer=blocks - 2, dim_batch=8,
            max_seq_len=128, skip_first=16)
        for i in range(blocks - 2):
            gap = (mine[i + 1] - theirs[i]).abs().max() / theirs[i].abs().max()
            largest = max(largest, float(gap))
    print(f"largest difference of the matrices, divided by their largest entry: {largest:.1e}")
    assert largest < 1e-5
    norm, output = model.model.norm, model.lm_head
    same, generator = 0, torch.Generator().manual_seed(3)
    for _ in range(200):
        state = torch.randn(1, width, generator=generator, dtype=norm.weight.dtype)
        jacobian = torch.randn(width, width, generator=generator, dtype=norm.weight.dtype)
        mine = read(state, jacobian, norm.weight, output.weight, norm.variance_epsilon)
        theirs = output(norm(state @ jacobian.T))
        same += int(torch.equal(mine.argsort(-1, descending=True), theirs.argsort(-1, descending=True)))
    print(f"same order of all words in {same} of 200 random states")
    assert same == 200
    print("TEST AGAINST THE REFERENCE CODE PASSED")


if __name__ == "__main__":
    main()

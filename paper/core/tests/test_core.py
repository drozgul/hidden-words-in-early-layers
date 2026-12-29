"""Unit tests of the short modules. Run them with pytest or with:  <python> -I core/tests/test_core.py"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from core.interventions import (exchange, hold, lens_values, planned_shift, same_length,  # noqa: E402
                                split_by_answers)
from core.lens import places, read, word_vectors  # noqa: E402
from core.stats import interval, ratio_interval, roc_area, roc_area_interval  # noqa: E402

torch.manual_seed(1)
D, V = 16, 50
JACOBIAN, GAIN, UNEMBEDDING = torch.randn(D, D), torch.rand(D) + 0.5, torch.randn(V, D)
STATES = torch.randn(7, D)


def test_direction_gives_the_score():
    """The direction of a word and the readout order the states in the same way."""
    tokens = torch.arange(V)
    scores = read(STATES, JACOBIAN, GAIN, UNEMBEDDING)
    raw = (UNEMBEDDING * GAIN) @ JACOBIAN
    size = (STATES @ JACOBIAN.T).pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    assert torch.allclose(STATES @ raw.T / size, scores, atol=1e-4)
    vectors = word_vectors(tokens, JACOBIAN, GAIN, UNEMBEDDING)
    assert torch.allclose(vectors.norm(dim=-1), torch.ones(V), atol=1e-5)


def test_places():
    scores = torch.tensor([[3.0, 1.0, 2.0, 5.0], [0.0, 4.0, 1.0, 2.0]])
    words = torch.tensor([[1, 2], [3, 3]])                  # word 0 = tokens 1 and 2, word 1 = token 3
    assert places(scores, words).tolist() == [[3, 1], [1, 2]]


def pair():
    return word_vectors(torch.tensor([3, 8]), JACOBIAN, GAIN, UNEMBEDDING)


def test_exchange_swaps_the_two_values():
    vectors, clean = pair(), STATES
    states = clean.expand(3, -1, -1)
    change = exchange(states, clean, vectors, torch.tensor([0.0, 1.0, 2.0]))
    before, after = lens_values(clean, vectors), lens_values(states + change, vectors)
    assert torch.allclose(after[0], before, atol=1e-4)
    assert torch.allclose(after[1], before.flip(-1), atol=1e-4)
    assert torch.allclose(after[2], before + 2 * (before.flip(-1) - before), atol=1e-4)


def test_exchange_changes_nothing_outside_the_plane():
    vectors = pair()
    change = exchange(STATES[None], STATES, vectors, torch.tensor([1.0]))
    outside = change - lens_values(change, vectors) @ vectors
    assert outside.abs().max() < 1e-4


def test_clamped_exchange_is_not_swapped_back():
    vectors = pair()
    first = STATES[None] + exchange(STATES[None], STATES, vectors, torch.tensor([1.0]))
    second = exchange(first, STATES, vectors, torch.tensor([1.0]))
    assert second.abs().max() < 1e-4


def test_equal_words_change_nothing():
    vectors = pair()[[0, 0]]
    assert exchange(STATES[None], STATES, vectors, torch.tensor([1.0])).abs().max() < 1e-4


def test_planned_shift_is_the_exchange_at_dose_1():
    vectors = pair()
    change = exchange(STATES[None], STATES, vectors, torch.tensor([1.0]))[0]
    assert torch.allclose(change, planned_shift(STATES, vectors), atol=1e-4)


def test_hold_moves_as_far_as_planned_and_only_once():
    shift = torch.randn(7, D)
    first = STATES + hold(STATES, STATES, shift)
    assert torch.allclose(first - STATES, shift, atol=1e-4)
    assert hold(first, STATES, shift).abs().max() < 1e-4
    drifted = first + torch.randn(7, D)                     # a later layer has changed the state
    held = drifted + hold(drifted, STATES, shift)
    along = ((held - STATES) * shift).sum(-1) / shift.norm(dim=-1)
    assert torch.allclose(along, shift.norm(dim=-1), atol=1e-4)


def test_split_by_answers():
    answers = word_vectors(torch.tensor([1, 2, 2]), JACOBIAN, GAIN, UNEMBEDDING)
    change = torch.randn(4, D)
    without, only = split_by_answers(change, answers)
    assert torch.allclose(without + only, change, atol=1e-5)
    assert (without @ answers.T).abs().max() < 1e-4


def test_same_length():
    change, direction = torch.randn(4, D), torch.randn(D)
    other = same_length(change, direction)
    assert torch.allclose(other.norm(dim=-1), change.norm(dim=-1), atol=1e-5)


def test_statistics():
    topics = np.array(["a", "a", "b", "b", "c", "c"])
    mean, low, high = interval([1, 0, 1, 1, 0, 1], topics)
    assert mean == 66.7 and low < mean < high
    assert roc_area([3, 4], [1, 2]) == 1.0 and roc_area([1, 1], [1, 1]) == 0.5
    area = roc_area_interval([3, 4, 1, 5, 2, 2], [1, 2, 1, 1, 2, 3], topics)
    assert abs(area[0] - roc_area([3, 4, 1, 5, 2, 2], [1, 2, 1, 1, 2, 3])) < 1e-3
    assert ratio_interval([1, 1, 1, 1, 1, 1], [1, 0, 1, 0, 1, 0], topics) == [2.0, 2.0, 2.0]


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("passed:", test.__name__)
    print(f"ALL {len(tests)} UNIT TESTS PASSED")

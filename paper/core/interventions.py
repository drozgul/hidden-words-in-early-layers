"""Exchange of a hidden word inside the model: Portugal becomes Spain, the text stays the same.

Method: "patching in lens coordinates" of Gurnee et al. (2026). A state h has two lens values,
one for each word: c = V+ h, with V = [v_source, v_target] and V+ its pseudoinverse. The exchange
sets the state to h + V (swap(c) - c). Everything outside the plane of the two words stays as it is.

"Clamped": in a block of layers, a later layer could write the old word again. In every layer of
the block, the two values are therefore set to the exchanged values of the untouched run.

Letters in the shapes: r = copies of the prompt (one per condition), t = tokens, d = width.
"""
from __future__ import annotations

import torch
from torch import Tensor


def lens_values(states: Tensor, vectors: Tensor) -> Tensor:
    """Values of the words in the states: [..., d] and [k, d] -> [..., k]."""
    return states @ torch.linalg.pinv(vectors)


def exchange(states: Tensor, clean: Tensor, vectors: Tensor, dose: Tensor) -> Tensor:
    """Change of the states that exchanges the values of two words: [r, t, d].

    states  [r, t, d]  the states now (earlier layers may already be changed)
    clean   [t, d]     the states of the untouched run at the same layer
    vectors [2, d]     directions of the hidden word and of the other word (length 1)
    dose    [r]        1 = the exchange of Gurnee et al., 2 = double strength, 0 = no change
    """
    before = lens_values(clean, vectors)
    swapped = before.flip(-1)
    goal = before + dose[:, None, None] * (swapped - before)
    now = lens_values(states, vectors)
    return (goal - now) @ vectors


def planned_shift(clean: Tensor, vectors: Tensor) -> Tensor:
    """Where the exchange (dose 1) moves the untouched states: [t, d] and [2, d] -> [t, d]."""
    before = lens_values(clean, vectors)
    return (before.flip(-1) - before) @ vectors


def hold(states: Tensor, clean: Tensor, shift: Tensor) -> Tensor:
    """Change that brings the states to `clean + shift`, measured along the direction of the shift.

    All control conditions use this rule. If a part of the shift is still there from an earlier layer,
    only the missing part is added. A control is thus moved exactly as far as planned in every layer, and
    not again and again. states [..., t, d], clean [t, d], shift [..., t, d].
    """
    length = shift.norm(dim=-1, keepdim=True)
    unit = shift / length.clamp(min=1e-12)
    already = ((states - clean) * unit).sum(-1, keepdim=True)
    return (length - already) * unit


def split_by_answers(change: Tensor, answers: Tensor) -> tuple[Tensor, Tensor]:
    """Split a change into two parts: without and only the directions of the answers.

    change [..., d], answers [k, d]. Both parts together are exactly the change. The first part is
    orthogonal to the lens directions of all answers (for example Lisbon and Madrid).
    """
    only = lens_values(change, answers) @ answers
    return change - only, only


def same_length(change: Tensor, direction: Tensor) -> Tensor:
    """A change along another direction [d], as long as the given change [..., d] at every token."""
    unit = direction / direction.norm()
    return change.norm(dim=-1, keepdim=True) * unit

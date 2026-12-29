"""The Jacobian lens (J-lens): how a state is read, and which direction belongs to a word.

The method and its reference code are by Anthropic (Gurnee et al., 2026,
https://github.com/anthropics/jacobian-lens, Apache License 2.0). This is our own short version.

Layer l means: the state after l blocks of the model (layer 0 = the token embedding).
Letters in the shapes: n = number of states, d = width of the model, V = size of the vocabulary.
"""
from __future__ import annotations

import torch
from torch import Tensor


def read(states: Tensor, jacobian: Tensor, gain: Tensor, unembedding: Tensor,
         eps: float = 1e-6) -> Tensor:
    """Scores of all words for states of one layer: [n, d] -> [n, V].

    jacobian [d, d] predicts the state at the target layer, gain [d] is the weight of the last
    norm (RMS norm) of the model, and unembedding [V, d] is its output layer.
    """
    predicted = states @ jacobian.T
    rms = torch.sqrt(predicted.pow(2).mean(-1, keepdim=True) + eps)
    return (predicted / rms * gain) @ unembedding.T


def word_vectors(tokens: Tensor, jacobian: Tensor, gain: Tensor, unembedding: Tensor) -> Tensor:
    """Directions of some words at one layer, each with length 1: [k] tokens -> [k, d].

    The score of word w for a state h is proportional to v_w . h with v_w = J^T (gain * U_w).
    """
    vectors = (unembedding[tokens] * gain) @ jacobian
    return vectors / vectors.norm(dim=-1, keepdim=True)


def places(scores: Tensor, word_tokens: Tensor) -> Tensor:
    """Place of every word in every list (1 = first): [n, V] and [words, forms] -> [n, words].

    A word can have several tokens (with and without a space or a capital letter). Its place is
    1 + the number of tokens that score higher than its best token. Short rows of word_tokens are
    filled up with their first token.
    """
    best = scores[:, word_tokens].amax(-1)
    ordered = scores.sort(-1).values
    return scores.shape[-1] - torch.searchsorted(ordered, best.contiguous(), right=True) + 1

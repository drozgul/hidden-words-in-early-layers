"""A model that is larger than the memory of the GPU: the last blocks wait in the memory of the computer.

Just before such a block is used, its weights are copied into one fixed place on the GPU. All calculations are made on
the GPU, in the same order and with the same numbers as when the whole model fits. It is only slower.
"""
from __future__ import annotations

import torch


def split_model(model, device: str, spare: float = 6.0e9, stay: int | None = None) -> int:
    """Moves everything to the device except the last blocks. Returns the number of blocks that stay on the GPU.

    model   an OLMo-2 model whose weights are in the memory of the computer
    spare   memory of the GPU (bytes) that is kept free for the calculations
    stay    number of blocks on the GPU; if it is not given, as many as fit
    """
    body = model.model
    for part in (body.embed_tokens, body.norm, body.rotary_emb, model.lm_head):
        part.to(device)
    size = sum(p.numel() * p.element_size() for p in body.layers[0].parameters())
    if stay is None:
        free = torch.cuda.mem_get_info()[0]
        stay = max(1, min(len(body.layers), int((free - spare) // size)))
    for block in body.layers[:stay]:
        block.to(device)
    if stay == len(body.layers):
        return stay
    place = [torch.empty_like(p, device=device) for p in body.layers[stay].parameters()]
    for block in body.layers[stay:]:
        waiting = [p.data.pin_memory() if device == "cuda" else p.data.clone() for p in block.parameters()]
        for p, weights in zip(block.parameters(), waiting):
            p.data = weights
        block.register_forward_pre_hook(bring(waiting, place))
    return stay


def bring(waiting: list[torch.Tensor], place: list[torch.Tensor]):
    """Hook that copies the weights of a block to the GPU, directly before the block is used."""
    def hook(block, arguments):
        for p, weights, here in zip(block.parameters(), waiting, place):
            here.copy_(weights, non_blocking=True)          # the GPU works in this order: copy first, then calculate
            p.data = here
    return hook

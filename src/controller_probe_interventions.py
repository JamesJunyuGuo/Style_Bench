"""Small, testable tensor interventions used by the controller probe."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Mapping, Sequence

import torch


def replace_tensor_slice(
    tensor: torch.Tensor,
    *,
    batch_index: int,
    position: int,
    head_index: int,
    head_dim: int,
    replacement: torch.Tensor,
) -> torch.Tensor:
    if tensor.ndim != 3:
        raise ValueError("tensor must have batch, sequence, hidden dimensions")
    if replacement.shape != (head_dim,):
        raise ValueError("replacement must have shape (head_dim,)")
    start = head_index * head_dim
    stop = start + head_dim
    if not 0 <= batch_index < tensor.shape[0] or not 0 <= position < tensor.shape[1]:
        raise IndexError("batch index or position out of range")
    if start < 0 or stop > tensor.shape[2]:
        raise IndexError("head slice out of range")
    output = tensor.clone()
    output[batch_index, position, start:stop] = replacement.to(device=tensor.device, dtype=tensor.dtype)
    return output


@contextmanager
def capture_pre_projection(module: torch.nn.Module, *, position: int) -> Iterator[dict[str, torch.Tensor]]:
    captured: dict[str, torch.Tensor] = {}

    def hook(_module: torch.nn.Module, args: tuple) -> None:
        tensor = args[0]
        if tensor.ndim != 3 or not 0 <= position < tensor.shape[1]:
            raise ValueError("capture position outside projection input")
        captured["value"] = tensor[0, position].detach().clone()

    handle = module.register_forward_pre_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


@contextmanager
def patch_pre_projection(
    module: torch.nn.Module,
    *,
    position: int,
    head_indices: Sequence[int],
    head_dim: int,
    replacements: Mapping[int, torch.Tensor],
) -> Iterator[None]:
    expected = set(head_indices)
    if expected != set(replacements):
        raise ValueError("replacement heads do not match requested heads")

    def hook(_module: torch.nn.Module, args: tuple) -> tuple:
        tensor = args[0]
        patched = tensor
        for head_index in head_indices:
            patched = replace_tensor_slice(
                patched,
                batch_index=0,
                position=position,
                head_index=head_index,
                head_dim=head_dim,
                replacement=replacements[head_index],
            )
        return (patched, *args[1:])

    handle = module.register_forward_pre_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _hidden_from_output(output) -> torch.Tensor:
    hidden = output[0] if isinstance(output, tuple) else output
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        raise ValueError("layer output must contain a batch/sequence/hidden tensor")
    return hidden


@contextmanager
def capture_layer_output(module: torch.nn.Module, *, position: int) -> Iterator[dict[str, torch.Tensor]]:
    captured: dict[str, torch.Tensor] = {}

    def hook(_module: torch.nn.Module, _args: tuple, output) -> None:
        hidden = _hidden_from_output(output)
        if not 0 <= position < hidden.shape[1]:
            raise ValueError("capture position outside layer output")
        captured["value"] = hidden[0, position].detach().clone()

    handle = module.register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


@contextmanager
def patch_layer_output(
    module: torch.nn.Module,
    *,
    position: int,
    replacement: torch.Tensor,
) -> Iterator[None]:
    def hook(_module: torch.nn.Module, _args: tuple, output):
        hidden = _hidden_from_output(output)
        if replacement.shape != (hidden.shape[-1],):
            raise ValueError("replacement must match hidden size")
        if not 0 <= position < hidden.shape[1]:
            raise ValueError("patch position outside layer output")
        patched = hidden.clone()
        patched[0, position] = replacement.to(device=hidden.device, dtype=hidden.dtype)
        if isinstance(output, tuple):
            return (patched, *output[1:])
        return patched

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()

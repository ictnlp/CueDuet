from __future__ import annotations
from typing import Any
import torch


def _move_minicpmo(value: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if isinstance(value, torch.Tensor):
        if value.is_floating_point():
            return value.to(device=device, dtype=dtype, non_blocking=True)
        return value.to(device=device, non_blocking=True)
    if isinstance(value, dict):
        return {key: _move_minicpmo(item, device, dtype) for (key, item) in value.items()}
    if isinstance(value, list):
        return [_move_minicpmo(item, device, dtype) for item in value]
    if isinstance(value, tuple):
        return tuple((_move_minicpmo(item, device, dtype) for item in value))
    return value

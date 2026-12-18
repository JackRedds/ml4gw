"""Helpers shared by the plotting functions"""

import math
from collections.abc import Sequence

import numpy as np
import torch

ArrayLike = torch.Tensor | np.ndarray | Sequence[float]
Index = int | tuple[int, ...] | None


def _to_numpy(x: ArrayLike) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu()
        if x.dtype == torch.bfloat16:
            x = x.float()
        return x.numpy()
    return np.asarray(x)


def _select(x: np.ndarray, index: Index, ndim: int, example: str):
    """
    Select an array with ``ndim`` trailing dimensions from one
    with arbitrary leading dimensions. If ``index`` is ``None``,
    every leading dimension must have size 1.
    """
    if index is not None:
        x = x[index]
    elif x.ndim > ndim:
        leading = x.shape[:-ndim]
        if math.prod(leading) != 1:
            raise ValueError(
                f"Input has leading dimensions {leading}, so pass "
                f"index to select a single one, e.g. {example}"
            )
        x = x.reshape(x.shape[-ndim:])
    return x


def _select_lines(x: ArrayLike, index: Index) -> np.ndarray:
    """
    Select a ``(num_lines, length)`` array from one with shape
    ``(..., length)``. A 1D selection is treated as one line.
    """
    x = _select(_to_numpy(x), index, 2, "index=0 for the first batch element")
    if x.ndim == 1:
        x = x[None]
    if x.ndim != 2:
        raise ValueError(
            "index must select a 1D or 2D (channel, length) array, "
            f"got shape {x.shape}"
        )
    return x


def _labels(labels: Sequence[str] | None, num: int) -> list[str | None]:
    if labels is None:
        return [None] * num
    labels = list(labels)
    if len(labels) != num:
        raise ValueError(f"Expected {num} labels, got {len(labels)}")
    return labels

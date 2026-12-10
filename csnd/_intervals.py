"""Shared interval geometry and deterministic right-boundary routing."""

from collections.abc import Sequence

import torch
from torch import Tensor


def checked_edges(edges: Tensor | Sequence[float]) -> Tensor:
    boundaries = torch.as_tensor(edges)
    if not boundaries.is_floating_point():
        boundaries = boundaries.to(torch.get_default_dtype())
    if boundaries.ndim != 1 or boundaries.numel() < 2:
        raise ValueError("Interval boundaries must be a vector with at least two entries.")
    if not torch.isfinite(boundaries).all() or not (boundaries[1:] > boundaries[:-1]).all():
        raise ValueError("Interval boundaries must be finite and strictly increasing.")
    return boundaries


def overlaps(destination: Tensor, source: Tensor) -> Tensor:
    """Return intersection lengths with destination bins as rows."""
    lo = torch.maximum(destination[:-1, None], source[None, :-1])
    hi = torch.minimum(destination[1:, None], source[None, 1:])
    return (hi - lo).clamp_min(0)


def route(values: Tensor, edges: Tensor) -> tuple[Tensor, Tensor]:
    clipped = values.clamp(min=edges[0], max=edges[-1])
    branch = torch.bucketize(clipped.contiguous(), edges[1:-1], right=True)
    return clipped, branch

"""CATN grouping, magnitude partitions, and weighted event reconstruction."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import torch
from torch import Tensor, nn

from ._intervals import checked_edges, route
from .grouping import Histogram, _complete_link, symmetric_kl


@dataclass(frozen=True)
class EncoderContext:
    name: str
    encoder_role: str
    module_type: str
    encoding: str
    histogram: Histogram


def group_encoder_contexts(
    contexts: Sequence[EncoderContext], *, threshold: float = 0.1
) -> list[list[EncoderContext]]:
    """Group CATN contexts sharing encoder role, module type, and encoding convention."""
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("The encoder grouping threshold must be finite and nonnegative.")
    items = sorted(contexts, key=lambda item: item.name)
    if len({item.name for item in items}) != len(items):
        raise ValueError("Encoder context names must be unique.")
    contracts = [(item.encoder_role, item.module_type, item.encoding) for item in items]
    costs = {
        (i, j): (symmetric_kl(items[i].histogram, items[j].histogram)
                 if contracts[i] == contracts[j] else math.inf)
        for i, j in combinations(range(len(items)), 2)
    }
    return [[items[i] for i in cluster] for cluster in _complete_link(len(items), costs, threshold)]


def _weighted_events(residual: Tensor, width: Tensor, steps: int) -> Tensor:
    events = []
    for step in range(1, steps + 1):
        threshold = width * (2.0 ** -step)
        event = (residual > threshold).to(residual.dtype) * threshold
        events.append(event)
        residual = residual - event
    return torch.stack(events, dim=-1)


@torch.no_grad()
def fit_catn_boundaries(magnitudes: Histogram, *, branches: int = 4, steps: int = 8) -> Tensor:
    """Choose candidate edges by DP using count-weighted bin-center reconstruction SSE."""
    edges = magnitudes.edges
    bins = edges.numel() - 1
    if edges[0] < 0 or not 1 <= branches <= bins or steps < 1:
        raise ValueError("Use nonnegative magnitude edges, a valid branch budget, and positive steps.")
    centers = (edges[:-1] + edges[1:]) / 2
    cost = {}
    for left in range(bins):
        for right in range(left + 1, bins + 1):
            residual = centers[left:right] - edges[left]
            events = _weighted_events(residual, edges[right] - edges[left], steps)
            error = (events.sum(dim=-1) - residual).square()
            cost[left, right] = float(error @ magnitudes.counts[left:right])

    best = [[math.inf] * (bins + 1) for _ in range(branches + 1)]
    parent = [[0] * (bins + 1) for _ in range(branches + 1)]
    best[0][0] = 0.0
    for count in range(1, branches + 1):
        for right in range(count, bins + 1):
            best[count][right], parent[count][right] = min(
                (best[count - 1][left] + cost[left, right], left) for left in range(count - 1, right)
            )
    right = bins
    chosen = [right]
    for count in range(branches, 0, -1):
        right = parent[count][right]
        chosen.append(right)
    return edges[chosen[::-1]]


class CATN(nn.Module):
    """Encode magnitudes with CATN and reconstruct by summing weighted events."""

    def __init__(self, edges: Tensor | Sequence[float], *, steps: int = 8, signed: bool = True) -> None:
        super().__init__()
        edges = checked_edges(edges).detach().clone()
        if edges[0] < 0 or steps < 1:
            raise ValueError("CATN requires nonnegative magnitude edges and positive steps.")
        self.register_buffer("edges", edges)
        self.steps, self.signed = steps, signed

    def encode(self, values: Tensor) -> tuple[Tensor, Tensor]:
        """Return signed range offsets and weighted events on the final time axis."""
        if not values.is_floating_point() or not torch.isfinite(values).all():
            raise ValueError("CATN inputs must be finite floating-point data.")
        if not self.signed and (values < 0).any():
            raise ValueError("Unsigned CATN expects nonnegative inputs.")
        magnitude, branch = route(values.abs(), self.edges)
        offset = self.edges[branch]
        width = self.edges[branch + 1] - offset
        polarity = values.sign() if self.signed else (values != 0).to(values.dtype)
        events = _weighted_events(magnitude - offset, width, self.steps)
        return polarity * offset, polarity.unsqueeze(-1) * events

    def forward(self, values: Tensor) -> Tensor:
        offset, events = self.encode(values)
        return offset + events.sum(dim=-1)

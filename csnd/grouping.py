"""Context-wise grouping using afferent histograms and sensitivity signatures."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import torch
from torch import Tensor

from ._intervals import checked_edges, overlaps


@dataclass(frozen=True)
class Histogram:
    """Offline histogram with bin edges and nonnegative counts."""

    edges: Tensor
    counts: Tensor

    def __post_init__(self) -> None:
        edges = checked_edges(torch.as_tensor(self.edges, dtype=torch.float64, device="cpu"))
        counts = torch.as_tensor(self.counts, dtype=torch.float64, device="cpu")
        if counts.shape != (edges.numel() - 1,):
            raise ValueError("One count is required per bin.")
        if not torch.isfinite(counts).all() or (counts < 0).any() or counts.sum() <= 0:
            raise ValueError("Counts must be finite and nonnegative, with positive total mass.")
        object.__setattr__(self, "edges", edges.detach().clone())
        object.__setattr__(self, "counts", counts.detach().clone())

    @classmethod
    def from_samples(cls, values: Tensor, edges: Tensor | Sequence[float]) -> "Histogram":
        """Count calibration samples after clipping to the supplied domain."""
        edges = checked_edges(torch.as_tensor(edges, dtype=torch.float64, device="cpu"))
        values = values.detach().to(device="cpu", dtype=torch.float64).flatten()
        if values.numel() == 0 or not torch.isfinite(values).all():
            raise ValueError("Calibration samples must be nonempty and finite.")
        counts = torch.histogram(values.clamp(edges[0], edges[-1]), bins=edges).hist
        return cls(edges, counts)

    def rebin(self, edges: Tensor | Sequence[float]) -> Tensor:
        """Project counts by interval overlap, assuming uniform density inside each bin."""
        edges = checked_edges(torch.as_tensor(edges, dtype=torch.float64, device="cpu"))
        return overlaps(edges, self.edges) @ (self.counts / self.edges.diff())


def symmetric_kl(left: Histogram, right: Histogram, *, smoothing: float = 1e-8) -> float:
    """Average both KL directions after rebinning and adding a bin pseudocount."""
    if not math.isfinite(smoothing) or smoothing <= 0:
        raise ValueError("The histogram smoothing pseudocount must be positive and finite.")
    edges = torch.unique(torch.cat((left.edges, right.edges)), sorted=True)
    p = left.rebin(edges) + smoothing
    q = right.rebin(edges) + smoothing
    p, q = p / p.sum(), q / q.sum()
    divergence = 0.5 * torch.sum((p - q) * (p.log() - q.log()))
    return float(divergence.clamp_min(0))


@dataclass(frozen=True)
class PrimitiveInstance:
    """A primitive at a named layer/site with slopes on shared region IDs."""

    name: str
    primitive: str
    histogram: Histogram
    sensitivity: Mapping[int, float]

    def __post_init__(self) -> None:
        slopes = {region: float(value) for region, value in self.sensitivity.items()}
        if not self.name or not self.primitive:
            raise ValueError("Instance name and primitive type must be nonempty.")
        if any(not math.isfinite(value) or value < 0 for value in slopes.values()):
            raise ValueError("Sensitivity slopes must be finite and nonnegative.")
        object.__setattr__(self, "sensitivity", slopes)


@dataclass(frozen=True)
class Compatibility:
    input_distance: float
    sensitivity_distance: float
    overlap: float
    cost: float

    @property
    def compatible(self) -> bool:
        return self.cost <= 1.0


def compare_contexts(
    left: PrimitiveInstance,
    right: PrimitiveInstance,
    *,
    input_threshold: float = 2.0,
    sensitivity_threshold: float = 2.0,
    min_overlap: float = 0.5,
    sensitivity_epsilon: float = 1e-18,
) -> Compatibility:
    """Compare two instances using symmetric KL, log-RMSE, and region overlap."""
    if not all(math.isfinite(x) and x > 0 for x in (
        input_threshold, sensitivity_threshold, sensitivity_epsilon
    )):
        raise ValueError("Both distance thresholds and the log floor must be positive and finite.")
    if not 0 <= min_overlap <= 1:
        raise ValueError("The minimum shared-region overlap must be in [0, 1].")
    if left.primitive != right.primitive:
        return Compatibility(math.inf, math.inf, 0.0, math.inf)

    distribution = symmetric_kl(left.histogram, right.histogram)
    shared = sorted(left.sensitivity.keys() & right.sensitivity.keys())
    if not shared:
        return Compatibility(distribution, math.inf, 0.0, math.inf)
    overlap = len(shared) / len(left.sensitivity.keys() | right.sensitivity.keys())
    sensitivity = math.sqrt(sum(
        (math.log(left.sensitivity[r] + sensitivity_epsilon)
         - math.log(right.sensitivity[r] + sensitivity_epsilon)) ** 2
        for r in shared
    ) / len(shared))
    cost = max(distribution / input_threshold, sensitivity / sensitivity_threshold)
    return Compatibility(distribution, sensitivity, overlap, cost if overlap >= min_overlap else math.inf)


def _complete_link(
    size: int, costs: dict[tuple[int, int], float], threshold: float
) -> list[list[int]]:
    """Merge the closest compatible components using the maximum cross-pair cost."""
    groups = {idx: [idx] for idx in range(size)}
    while True:
        best = min(((cost, i, j) for (i, j), cost in costs.items() if cost <= threshold),
                   default=None)
        if best is None:
            return list(groups.values())
        _, left, right = best
        groups[left] = sorted(groups[left] + groups.pop(right))
        costs.pop((left, right))
        for other in groups:
            if other == left:
                continue
            lkey = (min(left, other), max(left, other))
            rkey = (min(right, other), max(right, other))
            costs[lkey] = max(costs[lkey], costs.pop(rkey))


def group_contexts(
    contexts: Sequence[PrimitiveInstance],
    *,
    input_threshold: float = 2.0,
    sensitivity_threshold: float = 2.0,
    min_overlap: float = 0.5,
) -> list[list[PrimitiveInstance]]:
    """Group compatible pairs, with thresholds (0, 0) selecting per-instance fitting."""
    items = sorted(contexts, key=lambda item: (item.primitive, item.name))
    if len({item.name for item in items}) != len(items):
        raise ValueError("Instance names must be unique.")
    if input_threshold == sensitivity_threshold == 0:
        return [[item] for item in items]
    costs = {
        (i, j): compare_contexts(
            items[i], items[j], input_threshold=input_threshold,
            sensitivity_threshold=sensitivity_threshold, min_overlap=min_overlap,
        ).cost for i, j in combinations(range(len(items)), 2)
    }
    return [[items[i] for i in group] for group in _complete_link(len(items), costs, 1.0)]

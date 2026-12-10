"""CAGN allocation and hard routing for a functional population."""

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ._intervals import checked_edges, overlaps, route
from .bitweave import BitWeave
from .grouping import Histogram


@dataclass(frozen=True)
class Allocation:
    edges: Tensor
    frequency: Tensor
    complexity: Tensor
    sensitivity: Tensor
    importance: Tensor


def pool_sensitivity(slopes: Tensor, counts: Tensor) -> Tensor:
    """Average measured slopes over instances, weighting by regional input counts.

    Supply shapes [instances, regions] and use NaN for unmeasured slopes.
    Regions with zero measured mass contribute zero.
    """
    slopes = torch.as_tensor(slopes, dtype=torch.float64, device="cpu")
    counts = torch.as_tensor(counts, dtype=torch.float64, device="cpu")
    if slopes.shape != counts.shape or slopes.ndim != 2:
        raise ValueError("Slopes and counts must align as [instances, regions].")
    if not torch.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Regional counts must be finite and nonnegative.")
    if torch.isinf(slopes).any() or (slopes < 0).any():
        raise ValueError("Measured sensitivity slopes must be finite and nonnegative.")
    measured_counts = torch.where(slopes.isnan(), 0.0, counts)
    support = measured_counts.sum(dim=0)
    weighted = (slopes.nan_to_num(nan=0.0) * measured_counts).sum(dim=0)
    return weighted / torch.where(support > 0, support, 1.0)


def _best_affine_residuals(primitive: Callable[[Tensor], Tensor], edges: Tensor, samples: int) -> Tensor:
    if samples < 2:
        raise ValueError("At least two uniform-grid samples per bin are required.")
    unit = torch.linspace(0, 1, samples, dtype=edges.dtype)
    grid = edges[:-1, None] + edges.diff()[:, None] * unit
    target = primitive(grid)
    if target.shape != grid.shape or not target.is_floating_point() or not torch.isfinite(target).all():
        raise ValueError("The primitive must return finite target values with the grid shape.")
    centered = unit - unit.mean()
    mean = target.mean(dim=-1, keepdim=True)
    slope = ((target - mean) * centered).sum(dim=-1, keepdim=True) / centered.square().sum()
    residual = (target - mean - slope * centered).square().mean(dim=-1)
    roundoff = 16 * torch.finfo(target.dtype).eps ** 2 * target.square().mean(dim=-1)
    return torch.where(residual > roundoff, residual, 0.0)


def _max_normalize(signal: Tensor) -> Tensor:
    maximum = signal.max()
    return signal / torch.where(maximum > 0, maximum, 1.0)


@torch.no_grad()
def allocate_intervals(
    histogram: Histogram,
    primitive: Callable[[Tensor], Tensor],
    region_edges: Tensor | Sequence[float],
    region_slopes: Tensor | Sequence[float],
    *,
    branches: int = 8,
    weights: Sequence[float] = (0.5, 0.25, 0.25),
    grid_size: int = 33,
) -> Allocation:
    """Allocate branches with equal cumulative frequency/complexity/sensitivity mass.

    Histogram edges bound the trainable domain. Sensitivity is projected from
    region intervals onto the finer bins by overlap length.
    """
    if branches < 1:
        raise ValueError("At least one branch is required.")
    edges = histogram.edges
    regions = checked_edges(torch.as_tensor(region_edges, dtype=edges.dtype, device="cpu"))
    slopes = torch.as_tensor(region_slopes, dtype=edges.dtype, device="cpu")
    coeffs = torch.as_tensor(weights, dtype=edges.dtype, device="cpu")
    if slopes.shape != (regions.numel() - 1,) or not torch.isfinite(slopes).all() or (slopes < 0).any():
        raise ValueError("Provide one finite nonnegative slope per region.")
    if coeffs.shape != (3,) or not torch.isfinite(coeffs).all() or (coeffs < 0).any():
        raise ValueError("Provide three finite nonnegative signal weights.")

    frequency = histogram.counts / histogram.counts.sum()
    complexity = _best_affine_residuals(primitive, edges, grid_size)
    sensitivity = (overlaps(edges, regions) @ slopes) / edges.diff()
    signals = torch.stack([_max_normalize(s) for s in (frequency, complexity, sensitivity)])
    importance = coeffs @ signals
    cumulative = importance.cumsum(dim=0)
    if cumulative[-1] == 0:
        boundaries = torch.linspace(edges[0], edges[-1], branches + 1, dtype=edges.dtype)
    else:
        targets = cumulative[-1] * torch.arange(1, branches, dtype=edges.dtype) / branches
        bins = torch.searchsorted(cumulative, targets)
        previous = torch.cat((edges.new_zeros(1), cumulative[:-1]))
        fraction = (targets - previous[bins]) / importance[bins]
        cuts = edges[bins] + fraction * edges.diff()[bins]
        boundaries = torch.cat((edges[:1], cuts, edges[-1:]))
    return Allocation(checked_edges(boundaries), frequency, complexity, sensitivity, importance)


class CAGN(nn.Module):
    """Select one interval and evaluate its BitWeave decoder."""

    def __init__(self, edges: Tensor | Sequence[float], *, steps: int = 8, order: int = 2) -> None:
        super().__init__()
        self.bitweave = BitWeave(edges, steps=steps, order=order)

    @property
    def edges(self) -> Tensor:
        return self.bitweave.edges

    def forward(self, values: Tensor) -> Tensor:
        clipped, branch = route(values, self.edges)
        return self.bitweave(clipped, branch)


def fit_independent(
    population: CAGN,
    primitive: Callable[[Tensor], Tensor],
    calibration: Tensor,
    *,
    updates: int = 300,
    learning_rate: float = 3e-4,
    grid_size: int = 1025,
) -> None:
    """Initialize by ridge regression, then optimize interval-local conditional MSEs."""
    if updates < 0 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Independent fitting requires valid SGD settings.")
    x = calibration.detach().to(population.edges).flatten()
    if not x.numel() or not torch.isfinite(x).all():
        raise ValueError("Calibration inputs must be nonempty and finite.")
    x, branch = route(x, population.edges)
    counts = torch.bincount(branch, minlength=population.edges.numel() - 1)
    # Summing branch means gives each parameter slice its own conditional gradient.
    sample_weights = counts[branch].to(x).reciprocal()
    with torch.no_grad():
        target = primitive(x)
    if target.shape != x.shape or not torch.isfinite(target).all():
        raise ValueError("The primitive must return finite pointwise targets.")

    initial = copy.deepcopy(population.state_dict())
    modes = [(module, module.training) for module in population.modules()]
    parameters = tuple(population.parameters())
    previous_gradients = [parameter.grad for parameter in parameters]
    try:
        population.train()
        population.bitweave.initialize_decoder(primitive, grid_size=grid_size)
        optimizer = torch.optim.SGD(parameters, lr=learning_rate)
        for _ in range(updates):
            optimizer.zero_grad(set_to_none=True)
            error = population.bitweave(x, branch) - target
            loss = (error.square() * sample_weights).sum()
            if not loss.isfinite():
                raise FloatingPointError("Independent fitting produced a nonfinite loss.")
            loss.backward()
            optimizer.step()
        if any(not parameter.isfinite().all() for parameter in population.parameters()):
            raise FloatingPointError("Independent fitting produced nonfinite parameters.")
    except Exception:
        population.load_state_dict(initial)
        raise
    finally:
        for module, training in modes:
            module.training = training
        for parameter, gradient in zip(parameters, previous_gradients):
            parameter.grad = gradient

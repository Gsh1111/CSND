"""Few-spike generation, bounded-order decoding, and grid ridge initialization."""

import math
from collections.abc import Callable, Sequence
from itertools import combinations

import torch
from torch import Tensor, nn

from ._intervals import checked_edges


def few_spike_code(values: Tensor, thresholds: Tensor, resets: Tensor, *, surrogate: bool = False) -> Tensor:
    """Emit hard spikes in the last axis using BitWeave's membrane recurrence."""
    if thresholds.shape != resets.shape or thresholds.ndim == 0 or thresholds.shape[-1] == 0:
        raise ValueError("Threshold and reset arrays need the same nonempty time axis.")
    voltage = values
    spike = torch.zeros_like(voltage)
    spikes = []
    for threshold, reset in zip(thresholds.unbind(-1), resets.unbind(-1)):
        voltage = voltage - reset * spike
        score = (voltage - threshold) / (voltage.abs() + 1)
        spike = (score > 0).to(score.dtype)
        if surrogate:
            clipped = score.clamp(-1, 1)
            integral = clipped * (1 - clipped.abs() / 2)
            spike = spike + (integral - integral.detach())
        spikes.append(spike)
    return torch.stack(spikes, dim=-1)


def temporal_features(spikes: Tensor, order: int) -> Tensor:
    """Return the constant feature and spike co-occurrences through order."""
    if spikes.ndim == 0 or not 1 <= order <= spikes.shape[-1]:
        raise ValueError("Decoder order must be between one and the number of time steps.")
    bits = spikes if spikes.is_floating_point() else spikes.to(torch.get_default_dtype())
    features = [torch.ones_like(bits[..., :1])]
    for degree in range(1, order + 1):
        subsets = list(combinations(range(bits.shape[-1]), degree))
        indices = torch.tensor(subsets, dtype=torch.long, device=bits.device)
        features.append(bits[..., indices].prod(dim=-1))
    return torch.cat(features, dim=-1)


class BitWeave(nn.Module):
    """Interval-local parameters and a polynomial decoder over hard spikes."""

    def __init__(self, edges: Tensor | Sequence[float], *, steps: int = 8, order: int = 2) -> None:
        super().__init__()
        if not 1 <= order <= steps:
            raise ValueError("Decoder order must be between one and the number of time steps.")
        self.steps, self.order = steps, order
        edges = checked_edges(edges).detach().clone()
        self.register_buffer("edges", edges)
        fractions = edges.new_tensor([2.0 ** (-t) for t in range(1, steps + 1)])
        width = edges.diff()[:, None]
        thresholds = edges[:-1, None] + width * fractions
        resets = torch.cat((torch.zeros_like(width), width * fractions[:-1]), dim=-1)
        coefficients = sum(math.comb(steps, k) for k in range(order + 1))
        self.thresholds = nn.Parameter(thresholds)
        self.resets = nn.Parameter(resets)
        self.coefficients = nn.Parameter(edges.new_zeros((edges.numel() - 1, coefficients)))

    def spikes(self, values: Tensor, branch: Tensor | int = 0) -> Tensor:
        """Encode each value with the parameters of its selected branch."""
        return few_spike_code(
            values, self.thresholds[branch], self.resets[branch],
            surrogate=self.training and torch.is_grad_enabled(),
        )

    def forward(self, values: Tensor, branch: Tensor | int = 0) -> Tensor:
        features = temporal_features(self.spikes(values, branch), self.order)
        return (features * self.coefficients[branch]).sum(dim=-1)

    @torch.no_grad()
    def initialize_decoder(self, primitive: Callable[[Tensor], Tensor], *,
                           grid_size: int = 1025, ridge: float = 1e-8) -> None:
        """Fit one decoder per interval on a uniform analytic-target grid."""
        if grid_size < 2 or not math.isfinite(ridge) or ridge <= 0:
            raise ValueError("Grid size must be at least two and ridge must be positive and finite.")
        rows = []
        for branch in range(self.edges.numel() - 1):
            grid = torch.linspace(self.edges[branch], self.edges[branch + 1], grid_size,
                                  dtype=self.edges.dtype, device=self.edges.device)
            target = primitive(grid)
            if target.shape != grid.shape or not torch.isfinite(target).all():
                raise ValueError("The primitive must return one finite value per grid point.")
            phi = temporal_features(self.spikes(grid, branch), self.order).to("cpu", torch.float64)
            y = target.to("cpu", torch.float64)
            gram = phi.T @ phi + ridge * torch.eye(phi.shape[-1], dtype=phi.dtype)
            rows.append(torch.linalg.solve(gram, phi.T @ y))
        self.coefficients.copy_(torch.stack(rows).to(self.coefficients))

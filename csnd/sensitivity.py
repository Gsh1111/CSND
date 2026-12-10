"""Matched-SSE perturbations and downstream final-logit sensitivity."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class SensitivityProbe:
    realized_sse: Tensor
    logit_kl: Tensor
    slope: float


@torch.no_grad()
def matched_sse(
    primitive_output: Tensor,
    final_logits: Callable[[Tensor], Tensor],
    support: Tensor | Sequence[int],
    energies: Tensor | Sequence[float] = (3e-5, 1e-4, 3e-4),
) -> SensitivityProbe:
    """Measure a regional slope on an ordered, even set of distinct output indices.

    Alternating signs balance the perturbation on the fixed support. The same
    direction is used for both antithetic probes and all target energies.
    The callback returns final logits with classes on the last axis.
    """
    if not primitive_output.is_floating_point() or not torch.isfinite(primitive_output).all():
        raise ValueError("Primitive outputs must be finite floating-point values.")
    x = primitive_output.detach()
    indices = torch.as_tensor(support, device=x.device)
    if (indices.ndim != 1 or indices.numel() < 2 or indices.numel() % 2
            or indices.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Support must contain an even number of at least two integer indices.")
    indices = indices.long()
    if (indices.min() < 0 or indices.max() >= x.numel()
            or indices.unique().numel() != indices.numel()):
        raise ValueError("Support indices must be distinct and inside the output tensor.")
    targets = torch.as_tensor(energies, dtype=torch.float64, device=x.device)
    if targets.ndim != 1 or not targets.numel() or not torch.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError("Target energies must be a nonempty vector of positive finite SSEs.")

    direction = torch.zeros(x.numel(), dtype=x.dtype, device=x.device)
    signs = torch.ones(indices.numel(), dtype=x.dtype, device=x.device)
    signs[1::2] = -1
    direction[indices] = signs
    direction = direction.reshape_as(x)
    clean = final_logits(x).double()
    if clean.ndim == 0 or clean.shape[-1] < 2 or not clean.numel() or not torch.isfinite(clean).all():
        raise ValueError("The callback must return finite logits with at least two classes.")
    base_log = clean.log_softmax(dim=-1)
    base_prob = base_log.exp()

    actual, discrepancies = [], []
    for target in targets:
        delta = direction * (target / indices.numel()).sqrt().to(dtype=x.dtype)
        pair_sse, pair_kl = [], []
        for perturbed in (x + delta, x - delta):
            trial = final_logits(perturbed).double()
            if trial.shape != clean.shape or not torch.isfinite(trial).all():
                raise ValueError("The final-logit callback changed shape or returned nonfinite values.")
            kl = (base_prob * (base_log - trial.log_softmax(dim=-1))).sum(dim=-1).mean()
            pair_kl.append(kl.clamp_min(0))
            pair_sse.append((perturbed.double() - x.double()).square().sum())
        actual.append((pair_sse[0] + pair_sse[1]) * 0.5)
        discrepancies.append((pair_kl[0] + pair_kl[1]) * 0.5)
    realized = torch.stack(actual)
    deviations = torch.stack(discrepancies)
    if (realized <= 0).any() or not torch.isfinite(realized).all():
        raise ValueError("A requested perturbation was not representable in the output dtype.")
    slope = (realized @ deviations) / (realized @ realized)
    return SensitivityProbe(realized, deviations, float(slope))

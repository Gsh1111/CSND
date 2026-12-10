"""A representative converted Softmax circuit for finite, unmasked logits."""

import torch
from torch import Tensor, nn

from .cagn import CAGN
from .catn import CATN
from .refinement import forward_preserving_proxy


class ConvertedSoftmax(nn.Module):
    """Compose fitted Exp and Inverse populations and an optional CATN encoder."""

    def __init__(self, exponential: CAGN, inverse: CAGN, probability_encoder: CATN | None = None) -> None:
        super().__init__()
        self.exponential = exponential
        self.inverse = inverse
        self.probability_encoder = probability_encoder

    def forward(self, logits: Tensor) -> Tensor:
        return self._evaluate(logits, refinement=False)

    def refinement_forward(self, logits: Tensor) -> Tensor:
        return self._evaluate(logits, refinement=True)

    def _evaluate(self, logits: Tensor, *, refinement: bool) -> Tensor:
        if logits.ndim == 0 or logits.shape[-1] == 0 or not logits.is_floating_point():
            raise ValueError("Softmax expects nonempty floating-point rows on the last axis.")
        if not torch.isfinite(logits).all():
            raise ValueError("The reference Softmax expects finite, unmasked logits.")
        shifted = logits - logits.amax(dim=-1, keepdim=True)
        if refinement:
            numerators = forward_preserving_proxy(
                self.exponential, lambda x: x.clamp_max(10).exp(), shifted
            )
        else:
            numerators = self.exponential(shifted)
        partition = numerators.sum(dim=-1, keepdim=True)
        if refinement:
            reciprocal = forward_preserving_proxy(
                self.inverse, lambda x: x.clamp_min(1e-6).reciprocal(), partition
            )
        else:
            reciprocal = self.inverse(partition)
        probabilities = numerators * reciprocal
        if self.probability_encoder is not None:
            encoded = self.probability_encoder(probabilities)
            if refinement:
                encoded = encoded.detach() + (probabilities - probabilities.detach())
            probabilities = encoded
        return probabilities.to(logits.dtype)

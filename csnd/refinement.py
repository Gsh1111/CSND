"""Circuit-aware refinement with hard forward values and held-out selection."""

import copy
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .bitweave import BitWeave

ContextBatch = tuple[Tensor, Tensor]


def forward_preserving_proxy(
    approximate: Callable[[Tensor], Tensor], analytic: Callable[[Tensor], Tensor], inputs: Tensor
) -> Tensor:
    """Keep the approximation's forward values and use the proxy for input gradients."""
    value = approximate(inputs.detach())
    proxy = analytic(inputs).to(value)
    if proxy.shape != value.shape or not proxy.isfinite().all():
        raise ValueError("The analytic proxy must return finite values with the deployed shape.")
    return value + (proxy - proxy.detach())


def context_balanced_nmse(
    forward: Callable[[Tensor], Tensor], contexts: Sequence[ContextBatch], *, epsilon: float = 1e-8
) -> Tensor:
    """Average normalized module-output MSE equally across captured context batches."""
    if not contexts or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Provide context batches and a positive finite denominator floor.")
    losses = []
    for inputs, target in contexts:
        prediction = forward(inputs)
        if prediction.shape != target.shape or prediction.numel() == 0:
            raise ValueError("Module predictions and targets must have the same nonempty shape.")
        dtype = torch.float64 if torch.float64 in (prediction.dtype, target.dtype) else torch.float32
        target = target.detach().to(device=prediction.device, dtype=dtype)
        error = prediction.to(dtype) - target
        losses.append(error.square().mean() / (target.square().mean() + epsilon))
    return torch.stack(losses).mean()


@dataclass(frozen=True)
class RefinementResult:
    initial_validation_nmse: float
    validation_nmse: float
    best_update: int

    @property
    def accepted(self) -> bool:
        return self.best_update > 0


def joint_refine(
    module: nn.Module,
    refinement_forward: Callable[[Tensor], Tensor],
    fitting: Sequence[ContextBatch],
    held_out: Sequence[ContextBatch],
    *,
    parameters: Iterable[nn.Parameter] | None = None,
    updates: int = 40,
    learning_rate: float = 3e-4,
) -> RefinementResult:
    """Select the best held-out checkpoint, retaining the baseline on a tie.

    Fitting and held-out batches are supplied by the caller. The module's
    regular forward path is used for validation, while refinement_forward
    can supply input gradients through analytic proxies. Only selected
    BitWeave blocks enter training mode during fitting.
    """
    if not fitting or not held_out or updates < 0 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Provide fitting and held-out batches and valid SGD settings.")
    owned = {id(p) for p in module.parameters() if p.requires_grad}
    selected = tuple(p for p in module.parameters() if p.requires_grad) if parameters is None else tuple(parameters)
    identities = {id(p) for p in selected}
    if not identities or len(identities) != len(selected) or not identities <= owned:
        raise ValueError("Select distinct trainable parameters owned by the module.")

    baseline = copy.deepcopy(module.state_dict())
    best_state = baseline
    modes = [(part, part.training) for part in module.modules()]
    trained_decoders = [
        part for part, _ in modes
        if isinstance(part, BitWeave) and any(id(p) in identities for p in part.parameters(recurse=False))
    ]
    previous_gradients = [p.grad for p in selected]

    def validation_loss() -> float:
        module.eval()
        with torch.no_grad():
            return float(context_balanced_nmse(module, held_out))

    try:
        initial_loss = validation_loss()
        if not math.isfinite(initial_loss):
            raise FloatingPointError("The independently fitted checkpoint has nonfinite validation loss.")
        best_loss, best_update = initial_loss, 0
        optimizer = torch.optim.SGD(selected, lr=learning_rate)
        for update in range(1, updates + 1):
            for decoder in trained_decoders:
                decoder.train()
            optimizer.zero_grad(set_to_none=True)
            loss = context_balanced_nmse(refinement_forward, fitting)
            if not loss.isfinite() or not loss.requires_grad:
                break
            gradients = torch.autograd.grad(loss, selected, allow_unused=True)
            if all(g is None for g in gradients) or any(g is not None and not g.isfinite().all() for g in gradients):
                break
            for parameter, gradient in zip(selected, gradients):
                parameter.grad = gradient
            optimizer.step()
            if any(not p.isfinite().all() for p in selected):
                break
            candidate = validation_loss()
            if math.isfinite(candidate) and candidate < best_loss:
                best_loss, best_update = candidate, update
                best_state = copy.deepcopy(module.state_dict())
        module.load_state_dict(best_state)
        return RefinementResult(initial_loss, best_loss, best_update)
    except Exception:
        module.load_state_dict(baseline)
        raise
    finally:
        for part, training in modes:
            part.training = training
        for parameter, gradient in zip(selected, previous_gradients):
            parameter.grad = gradient

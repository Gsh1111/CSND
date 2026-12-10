"""Profile, fit, refine, and evaluate a reference Softmax on synthetic data."""

from collections.abc import Callable

import torch
from torch import Tensor

from csnd import (
    CAGN, CATN, ConvertedSoftmax, Histogram, allocate_intervals,
    context_balanced_nmse, fit_catn_boundaries, fit_independent, joint_refine, matched_sse,
)


def context_batches(seed: int, rows: int) -> list[tuple[Tensor, Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    inputs = [scale * (4 * torch.rand(rows, 8, generator=generator, dtype=torch.float64) - 2)
              for scale in (0.65, 1.0)]
    return [(x, x.softmax(dim=-1)) for x in inputs]


def region_slopes(
    inputs: Tensor, outputs: Tensor, downstream: Callable[[Tensor], Tensor], regions: Tensor
) -> Tensor:
    flat = inputs.flatten()
    assignments = torch.bucketize(flat, regions[1:-1], right=True)
    slopes = []
    for region in range(regions.numel() - 1):
        support = (assignments == region).nonzero().flatten()[:32]
        support = support[: 2 * (support.numel() // 2)]
        slopes.append(matched_sse(outputs, downstream, support).slope if support.numel() else 0.0)
    return inputs.new_tensor(slopes)


def convert(calibration: list[tuple[Tensor, Tensor]]) -> ConvertedSoftmax:
    inputs = torch.cat([x for x, _ in calibration])
    shifted = inputs - inputs.amax(dim=-1, keepdim=True)
    numerator = shifted.exp()
    partition = numerator.sum(dim=-1, keepdim=True)
    inverse = partition.reciprocal()
    head = torch.linspace(-0.7, 0.8, 24, dtype=inputs.dtype).reshape(8, 3)

    def exp_logits(perturbed: Tensor) -> Tensor:
        return (perturbed / perturbed.sum(dim=-1, keepdim=True)) @ head

    def inverse_logits(perturbed: Tensor) -> Tensor:
        return (numerator * perturbed) @ head

    populations = []
    for values, outputs, primitive, downstream, domain in (
        (shifted, numerator, torch.exp, exp_logits, (-4.0, 0.0)),
        (partition, inverse, torch.reciprocal, inverse_logits, (1.0, 8.0)),
    ):
        edges = torch.linspace(*domain, 49, dtype=inputs.dtype)
        regions = torch.linspace(*domain, 5, dtype=inputs.dtype)
        hist = Histogram.from_samples(values, edges)
        slopes = region_slopes(values, outputs, downstream, regions)
        allocation = allocate_intervals(hist, primitive, regions, slopes)
        population = CAGN(allocation.edges)
        fit_independent(population, primitive, values, updates=24)
        populations.append(population)

    probability = torch.cat([target for _, target in calibration])
    hist = Histogram.from_samples(probability, torch.linspace(0, 1, 33, dtype=inputs.dtype))
    encoder = CATN(fit_catn_boundaries(hist), signed=False)
    return ConvertedSoftmax(populations[0], populations[1], encoder).eval()


def main() -> None:
    torch.set_num_threads(1)
    fitting = context_batches(13, 96)
    selection = context_batches(29, 64)
    test = context_batches(43, 64)
    converted = convert(fitting)

    with torch.no_grad():
        independent_test = float(context_balanced_nmse(converted, test))
        hard = converted(test[0][0])
        proxy = converted.refinement_forward(test[0][0])
        assert torch.equal(hard, proxy), "The refinement proxy changed a hard-forward value."

    refinement = joint_refine(
        converted, converted.refinement_forward, fitting, selection,
        updates=24, learning_rate=3e-4,
    )
    with torch.no_grad():
        refined_test = float(context_balanced_nmse(converted, test))
        prediction = converted(test[0][0])
        assert torch.isfinite(prediction).all() and prediction.shape == test[0][1].shape

    print(f"Exp and Inverse populations: {converted.exponential.edges.numel() - 1} branches each")
    print(f"CATN ranges: {converted.probability_encoder.edges.numel() - 1}")
    print(f"Validation NMSE: {refinement.initial_validation_nmse:.8f} -> {refinement.validation_nmse:.8f}")
    print(f"Accepted checkpoint: {refinement.best_update if refinement.accepted else 'independent fit'}")
    print(f"Separate synthetic test NMSE: {independent_test:.8f} -> {refined_test:.8f}")


if __name__ == "__main__":
    main()

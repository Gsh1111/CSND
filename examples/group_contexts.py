"""Group three synthetic Exp instances using measured sensitivity signatures."""

import torch

from csnd import Histogram, PrimitiveInstance, compare_contexts, group_contexts, matched_sse


def main() -> None:
    torch.set_num_threads(1)
    inputs = torch.linspace(-2, 0, 32, dtype=torch.float64)
    clean = inputs.exp()
    histogram = Histogram.from_samples(inputs, torch.linspace(-2, 0, 17, dtype=inputs.dtype))
    regions = (torch.arange(8), torch.arange(24, 32))

    def context(name: str, gain: float) -> PrimitiveInstance:
        weights = clean.new_tensor([1, 1.3]).repeat_interleave(16) * gain

        def logits(values: torch.Tensor) -> torch.Tensor:
            response = weights * (values - clean)
            return torch.stack((response, torch.zeros_like(response), -response), dim=-1)

        signature = {r: matched_sse(clean, logits, indices).slope for r, indices in enumerate(regions)}
        return PrimitiveInstance(name, "Exp", histogram, signature)

    contexts = [context("layer-0/Exp", 1.0), context("layer-7/Exp", 1.1), context("layer-15/Exp", 8.0)]
    similar = compare_contexts(contexts[0], contexts[1])
    different = compare_contexts(contexts[0], contexts[2])
    groups = [[item.name for item in group] for group in group_contexts(contexts)]

    print(f"Layer 0 vs. 7  sensitivity log-RMSE: {similar.sensitivity_distance:.3f}")
    print(f"Layer 0 vs. 15 sensitivity log-RMSE: {different.sensitivity_distance:.3f}")
    print("Functional populations:", groups)
    assert similar.compatible and not different.compatible
    assert groups == [["layer-0/Exp", "layer-7/Exp"], ["layer-15/Exp"]]


if __name__ == "__main__":
    main()

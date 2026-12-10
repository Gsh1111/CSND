"""Regression checks for the paper's boundary and gradient conventions."""

import itertools
import math
import unittest

import torch
from torch import nn

from csnd import (
    CAGN, CATN, BitWeave, EncoderContext, Histogram, PrimitiveInstance,
    allocate_intervals, compare_contexts, fit_catn_boundaries, fit_independent,
    forward_preserving_proxy, group_contexts, group_encoder_contexts,
    joint_refine, matched_sse, pool_sensitivity, symmetric_kl, temporal_features,
)


def setUpModule() -> None:
    torch.set_num_threads(1)


class GroupingTests(unittest.TestCase):
    def test_rebinning_preserves_counts_and_kl(self) -> None:
        coarse = Histogram([0, 2], [10])
        fine = Histogram([0, 1, 2], [5, 5])
        torch.testing.assert_close(coarse.rebin(fine.edges), fine.counts)
        self.assertAlmostEqual(symmetric_kl(coarse, fine), 0.0)

    def test_complete_link_rejects_a_chain_of_partial_compatibility(self) -> None:
        hist = Histogram([0, 1, 2], [1, 1])
        sites = [PrimitiveInstance(name, "Exp", hist, {0: math.exp(log_slope)})
                 for name, log_slope in zip("ABC", (0, 1.1, 2.2))]
        self.assertTrue(compare_contexts(*sites[:2]).compatible)
        self.assertTrue(compare_contexts(*sites[1:]).compatible)
        self.assertFalse(compare_contexts(sites[0], sites[2]).compatible)
        groups = group_contexts(sites)
        self.assertEqual(sorted(map(len, groups)), [1, 2])
        self.assertTrue(all(compare_contexts(a, b).compatible for group in groups
                            for a, b in itertools.combinations(group, 2)))
        self.assertEqual(len(group_contexts(sites, input_threshold=0, sensitivity_threshold=0)), 3)

    def test_shared_region_gate_and_encoder_contract(self) -> None:
        hist = Histogram([0, 1], [1])
        a = PrimitiveInstance("A", "Exp", hist, {0: 1, 1: 1})
        b = PrimitiveInstance("B", "Exp", hist, {1: 1, 2: 1})
        self.assertFalse(compare_contexts(a, b).compatible)
        profiles = [EncoderContext(name, "input", module, "signed", hist)
                    for name, module in (("A", "softmax"), ("B", "softmax"), ("C", "norm"))]
        self.assertEqual([[p.name for p in group] for group in group_encoder_contexts(profiles)],
                         [["A", "B"], ["C"]])


class SpikeTests(unittest.TestCase):
    def test_catn_uses_strict_threshold_and_right_boundary(self) -> None:
        encoder = CATN([0.0, 1.0, 2.0], steps=2)
        inputs = torch.tensor([0, 0.5, 1, -1, 1.875])
        offset, events = encoder.encode(inputs)
        torch.testing.assert_close(encoder(inputs), torch.tensor([0, 0.25, 1, -1, 1.75]))
        torch.testing.assert_close(encoder(inputs), offset + events.sum(dim=-1))
        self.assertEqual(float(CATN([0.1, 1.0], signed=False)(torch.tensor(0.0))), 0.0)

    def test_catn_dp_minimizes_candidate_reconstruction_error(self) -> None:
        population = Histogram([0, 0.1, 0.4, 0.9, 1], [3, 2, 7, 5])
        edges = population.edges
        center = (edges[:-1] + edges[1:]) / 2

        def sse(partition: torch.Tensor) -> float:
            pred = CATN(partition, steps=3, signed=False)(center)
            return float((pred - center).square() @ population.counts)

        partition = fit_catn_boundaries(population, branches=2, steps=3)
        brute = min(sse(edges[[0, i, -1]]) for i in range(1, edges.numel() - 1))
        self.assertAlmostEqual(sse(partition), brute)

    def test_bitweave_code_and_constant_feature(self) -> None:
        model = BitWeave([0.0, 1.0], steps=2, order=2)
        spikes = model.spikes(torch.tensor([0.75, 1.0]))
        torch.testing.assert_close(spikes, torch.tensor([[1., 0.], [1., 1.]]))
        torch.testing.assert_close(temporal_features(spikes, 2),
                                   torch.tensor([[1., 1., 0., 0.], [1., 1., 1., 1.]]))

    def test_cagn_overlap_projection_and_hard_routing(self) -> None:
        hist = Histogram([0, 1, 2], [1, 1])
        allocation = allocate_intervals(
            hist, lambda x: x * 2 + 1, [0, 0.5, 1.5, 2], [2, 4, 6],
            branches=2, weights=(1, 0, 0),
        )
        torch.testing.assert_close(allocation.edges, hist.edges)
        torch.testing.assert_close(allocation.complexity, torch.zeros_like(hist.counts))
        torch.testing.assert_close(allocation.sensitivity, hist.edges.new_tensor([3, 5]))
        population = CAGN(hist.edges)
        with torch.no_grad():
            population.bitweave.coefficients[:, 0] = hist.edges.new_tensor([1, 2])
        torch.testing.assert_close(population(hist.edges.new_tensor([-1, 0.9, 1, 2, 3])),
                                   hist.edges.new_tensor([1, 1, 2, 2, 2]))

    def test_independent_fit_preserves_branch_conditional_gradients(self) -> None:
        edges = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
        left = edges.new_tensor([0.18, 0.47, 0.82])
        right = edges.new_tensor([1.13, 1.42, 1.75, 1.86]).repeat(8)
        combined = CAGN(edges, steps=3, order=2)
        fit_independent(combined, torch.square, torch.cat((left, right)),
                        updates=3, learning_rate=0.05, grid_size=65)
        for branch, samples in enumerate((left, right)):
            single = CAGN(edges[branch:branch + 2], steps=3, order=2)
            fit_independent(single, torch.square, samples, updates=3,
                            learning_rate=0.05, grid_size=65)
            for name in ("thresholds", "resets", "coefficients"):
                actual = getattr(combined.bitweave, name)[branch]
                expected = getattr(single.bitweave, name)[0]
                torch.testing.assert_close(actual, expected)

    def test_sensitivity_pool_ignores_unmeasured_mass(self) -> None:
        slopes = torch.tensor([[1.0, float("nan")], [3.0, 6.0]])
        counts = torch.tensor([[3.0, 10.0], [1.0, 2.0]])
        result = pool_sensitivity(slopes, counts)
        torch.testing.assert_close(result, torch.tensor([1.5, 6.0], dtype=torch.float64))


class CalibrationTests(unittest.TestCase):
    def test_matched_sse_replays_antithetic_support(self) -> None:
        source = torch.linspace(0, 1, 8, dtype=torch.float64)
        seen = []

        def logits(value: torch.Tensor) -> torch.Tensor:
            seen.append(value.clone())
            return torch.stack((value, -value), dim=-1)

        result = matched_sse(source, logits, [0, 3, 5, 7], [1e-4, 2e-4])
        for positive, negative in zip(seen[1::2], seen[2::2]):
            torch.testing.assert_close(positive + negative, 2 * source)
            self.assertEqual((positive != source).nonzero().flatten().tolist(), [0, 3, 5, 7])
        torch.testing.assert_close(result.realized_sse, source.new_tensor([1e-4, 2e-4]))
        self.assertGreater(result.slope, 0.0)

    def test_proxy_gradients_preserve_forward_value(self) -> None:
        x = torch.tensor(2.0, requires_grad=True)
        weight = torch.tensor(2.0, requires_grad=True)
        value = forward_preserving_proxy(lambda a: weight * a.square(), lambda a: 3 * a, x)
        self.assertEqual(float(value.detach()), 8.0)
        value.backward()
        self.assertEqual(float(x.grad), 3.0)
        self.assertEqual(float(weight.grad), 4.0)

    def test_joint_refinement_leaves_frozen_running_statistics_unchanged(self) -> None:
        module = nn.Sequential(nn.BatchNorm1d(1, affine=False), nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            module[1].weight.fill_(0.5)
        train = torch.tensor([[1.0], [2.0], [3.0]])
        held_out = torch.tensor([[1.5], [2.5], [3.5]])
        before = {name: value.clone() for name, value in module[0].state_dict().items()}
        fit_modes = []

        def forward(inputs: torch.Tensor) -> torch.Tensor:
            fit_modes.append(module[0].training)
            return module(inputs)

        result = joint_refine(module, forward, [(train, 2 * train)],
                              [(held_out, 2 * held_out)], updates=2, learning_rate=0.2)
        self.assertEqual(fit_modes, [False, False])
        self.assertTrue(result.accepted)
        self.assertTrue(module.training)
        for name, value in module[0].state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_joint_refinement_rejects_worse_checkpoint(self) -> None:
        linear = nn.Linear(1, 1, bias=False).eval()
        with torch.no_grad():
            linear.weight.fill_(1)
        linear.weight.grad = torch.full_like(linear.weight, 7)
        x = torch.ones(2, 1)
        result = joint_refine(linear, linear, [(x, torch.zeros_like(x))],
                              [(x, torch.ones_like(x))], updates=2, learning_rate=0.01)
        self.assertFalse(result.accepted)
        self.assertEqual(result.validation_nmse, 0.0)
        self.assertEqual(float(linear.weight.detach()), 1.0)
        self.assertEqual(float(linear.weight.grad), 7.0)
        self.assertFalse(linear.training)


if __name__ == "__main__":
    unittest.main()

"""Context-Shaped Neuronal Differentiation reference implementation."""

from .bitweave import BitWeave, few_spike_code, temporal_features
from .cagn import Allocation, CAGN, allocate_intervals, fit_independent, pool_sensitivity
from .catn import CATN, EncoderContext, fit_catn_boundaries, group_encoder_contexts
from .conversion import ConvertedSoftmax
from .grouping import Compatibility, Histogram, PrimitiveInstance, compare_contexts, group_contexts, symmetric_kl
from .refinement import RefinementResult, context_balanced_nmse, forward_preserving_proxy, joint_refine
from .sensitivity import SensitivityProbe, matched_sse

__all__ = [
    "Allocation", "BitWeave", "CAGN", "CATN", "Compatibility", "ConvertedSoftmax", "EncoderContext",
    "Histogram", "PrimitiveInstance", "RefinementResult", "SensitivityProbe",
    "allocate_intervals", "compare_contexts", "context_balanced_nmse", "few_spike_code",
    "fit_catn_boundaries", "fit_independent", "forward_preserving_proxy", "group_contexts",
    "group_encoder_contexts", "joint_refine", "matched_sse", "pool_sensitivity",
    "symmetric_kl", "temporal_features",
]

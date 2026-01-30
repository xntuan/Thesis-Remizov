"""
Diffusion Language Model Module

This module provides:
- Samplers for masked diffusion LMs (samplers.py)
- Evaluation metrics (evaluation.py)
"""

from .samplers import (
    BaseSampler,
    StandardMaskedSampler,
    NaiveAcceleratedSampler,
    ResolventCorrectedSampler,
    create_sampler,
    SamplingResult,
)

from .evaluation import (
    EvaluationResult,
    evaluate_samples,
    benchmark_sampler,
    compare_samplers,
    print_comparison_table,
)

__all__ = [
    'BaseSampler',
    'StandardMaskedSampler',
    'NaiveAcceleratedSampler',
    'ResolventCorrectedSampler',
    'create_sampler',
    'SamplingResult',
    'EvaluationResult',
    'evaluate_samples',
    'benchmark_sampler',
    'compare_samplers',
    'print_comparison_table',
]

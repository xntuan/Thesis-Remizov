"""
Evaluation Metrics for Diffusion Language Model Sampling

Metrics:
1. Sampling efficiency (steps, time, model calls)
2. Text quality (perplexity proxy, diversity)
3. Stability (degeneracy rate, collapse rate)
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from collections import Counter
import time


@dataclass
class EvaluationResult:
    """Container for evaluation metrics."""
    # Efficiency metrics
    n_steps: int
    n_model_calls: int
    wall_time_seconds: float
    samples_per_second: float

    # Quality metrics
    distinct_1: float  # Fraction of unique unigrams
    distinct_2: float  # Fraction of unique bigrams
    repetition_rate: float  # Fraction of repeated n-grams
    mean_token_entropy: float

    # Stability metrics
    empty_rate: float  # Fraction of samples that are mostly empty/mask
    repetition_collapse_rate: float  # Fraction with severe repetition
    valid_rate: float  # Fraction of "valid" samples

    # Optional
    perplexity: Optional[float] = None  # If reference model available
    bleu_self: Optional[float] = None  # Self-BLEU for diversity


def compute_distinct_n(tokens: List[List[int]], n: int) -> float:
    """
    Compute distinct-n metric.

    distinct-n = number of unique n-grams / total n-grams

    Higher is better (more diverse).
    """
    all_ngrams = []
    for seq in tokens:
        for i in range(len(seq) - n + 1):
            ngram = tuple(seq[i:i+n])
            all_ngrams.append(ngram)

    if len(all_ngrams) == 0:
        return 0.0

    unique = len(set(all_ngrams))
    return unique / len(all_ngrams)


def compute_repetition_rate(tokens: List[List[int]], n: int = 3) -> float:
    """
    Compute repetition rate: fraction of n-grams that appear more than once
    within each sequence.

    Lower is better (less repetitive).
    """
    total_ngrams = 0
    repeated_ngrams = 0

    for seq in tokens:
        ngram_counts = Counter()
        for i in range(len(seq) - n + 1):
            ngram = tuple(seq[i:i+n])
            ngram_counts[ngram] += 1

        total_ngrams += sum(ngram_counts.values())
        repeated_ngrams += sum(c - 1 for c in ngram_counts.values() if c > 1)

    if total_ngrams == 0:
        return 0.0

    return repeated_ngrams / total_ngrams


def compute_token_entropy(tokens: List[List[int]], vocab_size: int) -> float:
    """
    Compute average token-level entropy.

    Higher entropy = more diverse token usage.
    """
    all_tokens = [t for seq in tokens for t in seq]
    if len(all_tokens) == 0:
        return 0.0

    counts = Counter(all_tokens)
    probs = np.array([counts[i] / len(all_tokens) for i in range(vocab_size)])
    probs = probs[probs > 0]

    entropy = -np.sum(probs * np.log(probs))
    return entropy


def detect_repetition_collapse(tokens: List[int], threshold: float = 0.5) -> bool:
    """
    Detect if a sequence has collapsed into severe repetition.

    Returns True if more than threshold fraction of the sequence
    consists of repeated patterns.
    """
    if len(tokens) < 4:
        return False

    # Check for 2-gram repetition
    bigrams = [tuple(tokens[i:i+2]) for i in range(len(tokens)-1)]
    if len(bigrams) == 0:
        return False

    most_common_count = Counter(bigrams).most_common(1)[0][1]
    repetition_fraction = most_common_count / len(bigrams)

    return repetition_fraction > threshold


def evaluate_samples(tokens: torch.Tensor,
                     mask_token_id: int,
                     vocab_size: int,
                     n_steps: int,
                     n_model_calls: int,
                     wall_time: float,
                     reference_lm=None) -> EvaluationResult:
    """
    Comprehensive evaluation of generated samples.

    Args:
        tokens: Generated token IDs (batch, seq_len)
        mask_token_id: ID of mask token
        vocab_size: Vocabulary size
        n_steps: Number of sampling steps
        n_model_calls: Number of model forward passes
        wall_time: Total sampling time in seconds
        reference_lm: Optional language model for perplexity
    """
    batch_size = tokens.shape[0]
    tokens_list = tokens.tolist()

    # Filter out mask tokens for quality metrics
    tokens_no_mask = [[t for t in seq if t != mask_token_id] for seq in tokens_list]

    # === Efficiency metrics ===
    samples_per_second = batch_size / wall_time if wall_time > 0 else 0

    # === Quality metrics ===
    distinct_1 = compute_distinct_n(tokens_no_mask, 1)
    distinct_2 = compute_distinct_n(tokens_no_mask, 2)
    repetition_rate = compute_repetition_rate(tokens_no_mask, 3)
    mean_entropy = compute_token_entropy(tokens_no_mask, vocab_size)

    # === Stability metrics ===
    # Empty rate: sequences that are mostly masks
    empty_threshold = 0.5
    empty_count = sum(
        1 for seq in tokens_list
        if sum(1 for t in seq if t == mask_token_id) / len(seq) > empty_threshold
    )
    empty_rate = empty_count / batch_size

    # Repetition collapse rate
    collapse_count = sum(
        1 for seq in tokens_no_mask
        if detect_repetition_collapse(seq)
    )
    collapse_rate = collapse_count / batch_size

    # Valid rate: neither empty nor collapsed
    valid_count = batch_size - empty_count - (collapse_count - min(empty_count, collapse_count))
    valid_rate = max(0, valid_count) / batch_size

    # === Optional: Perplexity ===
    perplexity = None
    if reference_lm is not None:
        try:
            perplexity = compute_perplexity(tokens, reference_lm)
        except Exception:
            pass

    return EvaluationResult(
        n_steps=n_steps,
        n_model_calls=n_model_calls,
        wall_time_seconds=wall_time,
        samples_per_second=samples_per_second,
        distinct_1=distinct_1,
        distinct_2=distinct_2,
        repetition_rate=repetition_rate,
        mean_token_entropy=mean_entropy,
        empty_rate=empty_rate,
        repetition_collapse_rate=collapse_rate,
        valid_rate=valid_rate,
        perplexity=perplexity
    )


def compute_perplexity(tokens: torch.Tensor, lm_model) -> float:
    """
    Compute perplexity using a reference language model.

    Lower perplexity = more fluent text.
    """
    with torch.no_grad():
        outputs = lm_model(tokens, labels=tokens)
        loss = outputs.loss
        perplexity = torch.exp(loss).item()

    return perplexity


# =============================================================================
# BENCHMARK RUNNER
# =============================================================================

def benchmark_sampler(sampler, seq_len: int, batch_size: int,
                      n_runs: int = 5, **sample_kwargs) -> Dict:
    """
    Run multiple sampling runs and aggregate statistics.

    Returns:
        Dictionary with mean and std for each metric
    """
    results = []

    for _ in range(n_runs):
        start = time.time()
        sample_result = sampler.sample(seq_len, batch_size, **sample_kwargs)
        wall_time = time.time() - start

        eval_result = evaluate_samples(
            sample_result.tokens,
            mask_token_id=sampler.mask_token_id,
            vocab_size=1000,  # Adjust based on actual model
            n_steps=sample_result.n_steps,
            n_model_calls=sample_result.n_model_calls,
            wall_time=wall_time
        )
        results.append(eval_result)

    # Aggregate
    metrics = {}
    for field in ['n_model_calls', 'wall_time_seconds', 'samples_per_second',
                  'distinct_1', 'distinct_2', 'repetition_rate',
                  'mean_token_entropy', 'valid_rate']:
        values = [getattr(r, field) for r in results]
        metrics[f'{field}_mean'] = np.mean(values)
        metrics[f'{field}_std'] = np.std(values)

    return metrics


def compare_samplers(samplers: Dict, seq_len: int, batch_size: int,
                     sampler_configs: Dict[str, Dict],
                     n_runs: int = 3) -> Dict[str, Dict]:
    """
    Compare multiple samplers on the same task.

    Args:
        samplers: Dictionary of sampler name -> sampler instance
        sampler_configs: Sampling kwargs for each sampler
        n_runs: Number of runs per sampler

    Returns:
        Dictionary of sampler name -> benchmark results
    """
    all_results = {}

    for name, sampler in samplers.items():
        print(f"Benchmarking {name}...")
        config = sampler_configs.get(name, {})
        results = benchmark_sampler(sampler, seq_len, batch_size,
                                   n_runs=n_runs, **config)
        all_results[name] = results
        print(f"  Model calls: {results['n_model_calls_mean']:.1f}")
        print(f"  Valid rate: {results['valid_rate_mean']:.2%}")
        print(f"  Distinct-2: {results['distinct_2_mean']:.3f}")

    return all_results


def print_comparison_table(results: Dict[str, Dict]):
    """Print formatted comparison table."""
    print("\n" + "=" * 80)
    print("SAMPLER COMPARISON")
    print("=" * 80)

    headers = ['Sampler', 'Model Calls', 'Time (s)', 'Valid %', 'Distinct-2', 'Rep. Rate']
    row_format = "{:<20} {:>12} {:>10} {:>10} {:>12} {:>10}"

    print(row_format.format(*headers))
    print("-" * 80)

    for name, metrics in results.items():
        row = [
            name,
            f"{metrics['n_model_calls_mean']:.0f}",
            f"{metrics['wall_time_seconds_mean']:.2f}",
            f"{metrics['valid_rate_mean']:.1%}",
            f"{metrics['distinct_2_mean']:.3f}",
            f"{metrics['repetition_rate_mean']:.3f}"
        ]
        print(row_format.format(*row))


if __name__ == "__main__":
    from samplers import MockDiffusionModel, create_sampler

    print("Testing Evaluation Metrics")
    print("=" * 50)

    # Create mock samples
    vocab_size = 1000
    mask_id = 0
    model = MockDiffusionModel(vocab_size)

    # Test evaluation
    seq_len = 32
    batch_size = 10

    sampler = create_sampler('standard', model, None, mask_id)
    result = sampler.sample(seq_len, batch_size, n_steps=50)

    eval_result = evaluate_samples(
        result.tokens, mask_id, vocab_size,
        result.n_steps, result.n_model_calls, 1.0
    )

    print("\nEvaluation Results:")
    for field, value in eval_result.__dict__.items():
        if value is not None:
            print(f"  {field}: {value:.4f}" if isinstance(value, float) else f"  {field}: {value}")

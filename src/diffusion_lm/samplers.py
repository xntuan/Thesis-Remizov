"""
Diffusion Language Model Samplers

This module implements:
1. Standard masked diffusion sampling (baseline)
2. Naive accelerated sampling (skip steps)
3. PROPOSED: Resolvent-corrected block-step sampling

Designed to work with MDLM-style masked diffusion models.
"""

import torch
import torch.nn.functional as F
from typing import Optional, List, Dict, Tuple, Callable
from dataclasses import dataclass
from abc import ABC, abstractmethod
import numpy as np


@dataclass
class SamplingResult:
    """Container for sampling output."""
    tokens: torch.Tensor          # Generated token IDs (batch, seq_len)
    n_steps: int                  # Number of sampling steps taken
    n_model_calls: int            # Number of model forward passes
    intermediate_states: Optional[List] = None  # For debugging/visualization
    metadata: Optional[Dict] = None


class BaseSampler(ABC):
    """Abstract base class for diffusion LM samplers."""

    def __init__(self, model, tokenizer, mask_token_id: int,
                 device: str = 'cpu'):
        """
        Args:
            model: The diffusion LM (e.g., MDLM)
            tokenizer: Tokenizer for the model
            mask_token_id: Token ID for [MASK]
            device: 'cpu', 'cuda', or 'mps'
        """
        self.model = model
        self.tokenizer = tokenizer
        self.mask_token_id = mask_token_id
        self.device = device

    @abstractmethod
    def sample(self, seq_len: int, batch_size: int = 1,
               **kwargs) -> SamplingResult:
        """Generate samples."""
        pass

    def _get_mask_positions(self, x: torch.Tensor) -> torch.Tensor:
        """Return boolean mask indicating which positions are [MASK]."""
        return x == self.mask_token_id

    def _model_forward(self, x: torch.Tensor, t: int) -> torch.Tensor:
        """
        Get model predictions.

        Args:
            x: Token IDs (batch, seq_len)
            t: Current timestep

        Returns:
            logits: (batch, seq_len, vocab_size)
        """
        with torch.no_grad():
            # Model interface may vary - adjust as needed
            outputs = self.model(x, timestep=t)
            if hasattr(outputs, 'logits'):
                return outputs.logits
            return outputs


# =============================================================================
# BASELINE: Standard Masked Diffusion Sampling
# =============================================================================

class StandardMaskedSampler(BaseSampler):
    """
    Standard masked diffusion sampling.

    At each step:
    1. Get model predictions for all positions
    2. Sample tokens for a fraction of masked positions
    3. Unmask those positions
    4. Repeat until fully unmasked
    """

    def sample(self, seq_len: int, batch_size: int = 1,
               n_steps: int = 100,
               temperature: float = 1.0,
               schedule: str = 'linear') -> SamplingResult:
        """
        Generate samples using standard masked diffusion.

        Args:
            seq_len: Length of sequence to generate
            batch_size: Number of sequences to generate
            n_steps: Number of sampling steps
            temperature: Sampling temperature
            schedule: 'linear' or 'cosine' for unmask schedule
        """
        # Initialize fully masked
        x = torch.full((batch_size, seq_len), self.mask_token_id,
                      device=self.device)

        intermediates = []
        n_model_calls = 0

        # Compute unmask schedule
        unmask_schedule = self._get_unmask_schedule(n_steps, schedule)

        for step in range(n_steps):
            t = n_steps - step  # Timestep (decreasing)

            # Get model predictions
            logits = self._model_forward(x, t)
            n_model_calls += 1

            # Apply temperature
            logits = logits / temperature

            # Get probabilities
            probs = F.softmax(logits, dim=-1)

            # Determine how many tokens to unmask this step
            current_mask = self._get_mask_positions(x)
            n_masked = current_mask.sum(dim=1)

            # Fraction to unmask
            frac = unmask_schedule[step]
            n_to_unmask = (n_masked * frac).long().clamp(min=1)

            # Unmask tokens
            x = self._unmask_step(x, probs, current_mask, n_to_unmask)

            if step % 10 == 0:
                intermediates.append(x.clone())

        return SamplingResult(
            tokens=x,
            n_steps=n_steps,
            n_model_calls=n_model_calls,
            intermediate_states=intermediates
        )

    def _get_unmask_schedule(self, n_steps: int, schedule: str) -> List[float]:
        """Compute fraction of remaining masks to unmask at each step."""
        if schedule == 'linear':
            # Unmask equal fraction at each step
            return [1.0 / (n_steps - i) for i in range(n_steps)]
        elif schedule == 'cosine':
            # Cosine schedule (slower at start and end)
            t = np.linspace(0, 1, n_steps + 1)
            alphas = np.cos(t * np.pi / 2) ** 2
            fracs = 1 - alphas[1:] / alphas[:-1]
            return fracs.tolist()
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

    def _unmask_step(self, x: torch.Tensor, probs: torch.Tensor,
                     mask: torch.Tensor, n_to_unmask: torch.Tensor) -> torch.Tensor:
        """
        Unmask a subset of positions based on confidence.

        Strategy: unmask positions where model is most confident.
        """
        batch_size, seq_len = x.shape

        # Get confidence for each position (max probability)
        confidence, _ = probs.max(dim=-1)  # (batch, seq_len)

        # Zero out confidence for non-masked positions
        confidence = confidence * mask.float()

        for b in range(batch_size):
            n_unmask = n_to_unmask[b].item()
            if n_unmask == 0:
                continue

            # Get top-k confident positions
            _, top_indices = confidence[b].topk(min(n_unmask, mask[b].sum().item()))

            # Sample tokens for these positions
            for idx in top_indices:
                sampled = torch.multinomial(probs[b, idx], 1).item()
                x[b, idx] = sampled

        return x


# =============================================================================
# NAIVE ACCELERATED: Skip Steps
# =============================================================================

class NaiveAcceleratedSampler(BaseSampler):
    """
    Naive acceleration: skip steps without correction.

    Simply use fewer steps than standard sampling.
    This is fast but may degrade quality.
    """

    def sample(self, seq_len: int, batch_size: int = 1,
               n_steps: int = 20,
               temperature: float = 1.0) -> SamplingResult:
        """
        Fast sampling with fewer steps (no correction).
        """
        # This is essentially StandardMaskedSampler with fewer steps
        x = torch.full((batch_size, seq_len), self.mask_token_id,
                      device=self.device)

        n_model_calls = 0

        # Aggressive unmask schedule
        tokens_per_step = max(1, seq_len // n_steps)

        for step in range(n_steps):
            t = n_steps - step

            logits = self._model_forward(x, t)
            n_model_calls += 1

            probs = F.softmax(logits / temperature, dim=-1)

            # Unmask multiple tokens at once
            mask = self._get_mask_positions(x)
            confidence, _ = probs.max(dim=-1)
            confidence = confidence * mask.float()

            for b in range(batch_size):
                n_masked = mask[b].sum().item()
                n_unmask = min(tokens_per_step, n_masked)

                if n_unmask > 0:
                    _, top_indices = confidence[b].topk(n_unmask)
                    for idx in top_indices:
                        x[b, idx] = torch.multinomial(probs[b, idx], 1).item()

        return SamplingResult(
            tokens=x,
            n_steps=n_steps,
            n_model_calls=n_model_calls
        )


# =============================================================================
# PROPOSED: Resolvent-Corrected Block-Step Sampler
# =============================================================================

class ResolventCorrectedSampler(BaseSampler):
    """
    PROPOSED METHOD: Resolvent-corrected block-step sampling.

    Key ideas:
    1. Take aggressive block-steps (multiple micro-steps bundled)
    2. Apply correction based on model confidence/entropy
    3. Re-mask low-confidence predictions (the "resolvent correction")

    This mimics the ODE resolvent correction in discrete space:
    - Low confidence ≈ near stability boundary
    - Re-masking ≈ pulling back toward stable state
    """

    def __init__(self, model, tokenizer, mask_token_id: int,
                 device: str = 'cpu',
                 correction_mode: str = 'entropy'):
        """
        Args:
            correction_mode: 'entropy', 'confidence', or 'both'
        """
        super().__init__(model, tokenizer, mask_token_id, device)
        self.correction_mode = correction_mode

    def sample(self, seq_len: int, batch_size: int = 1,
               n_blocks: int = 10,
               micro_steps: int = 4,
               temperature: float = 1.0,
               correction_strength: float = 0.5,
               confidence_threshold: float = 0.5,
               entropy_threshold: float = 1.0) -> SamplingResult:
        """
        Generate samples using resolvent-corrected block-step method.

        Args:
            seq_len: Sequence length to generate
            batch_size: Number of sequences
            n_blocks: Number of large steps (blocks)
            micro_steps: Number of micro-steps per block
            temperature: Sampling temperature
            correction_strength: How strongly to apply correction (0-1)
            confidence_threshold: Remask if confidence below this
            entropy_threshold: Remask if entropy above this
        """
        # Initialize fully masked
        x = torch.full((batch_size, seq_len), self.mask_token_id,
                      device=self.device)

        total_steps = n_blocks * micro_steps
        intermediates = []
        n_model_calls = 0

        for block in range(n_blocks):
            # Record state before block
            x_before_block = x.clone()

            # === Step A: Execute micro-steps (naive block) ===
            for micro in range(micro_steps):
                step = block * micro_steps + micro
                t = total_steps - step

                logits = self._model_forward(x, t)
                n_model_calls += 1

                probs = F.softmax(logits / temperature, dim=-1)

                # Unmask some tokens
                mask = self._get_mask_positions(x)
                tokens_to_unmask = max(1, seq_len // total_steps)
                x = self._greedy_unmask(x, probs, mask, tokens_to_unmask)

            # === Step B: Compute correction signal ===
            # Get fresh predictions after block
            logits_after = self._model_forward(x, t)
            n_model_calls += 1

            probs_after = F.softmax(logits_after / temperature, dim=-1)

            # Compute confidence and entropy
            confidence = probs_after.max(dim=-1).values  # (batch, seq_len)
            entropy = self._compute_entropy(probs_after)  # (batch, seq_len)

            # === Step C: Apply resolvent correction ===
            # Re-mask positions that were unmasked but have low confidence
            x = self._apply_correction(
                x, x_before_block, confidence, entropy,
                correction_strength, confidence_threshold, entropy_threshold
            )

            intermediates.append(x.clone())

        # Final pass to fill any remaining masks
        x = self._final_unmask(x, temperature)

        return SamplingResult(
            tokens=x,
            n_steps=n_blocks,
            n_model_calls=n_model_calls,
            intermediate_states=intermediates,
            metadata={
                'micro_steps': micro_steps,
                'correction_strength': correction_strength,
                'correction_mode': self.correction_mode
            }
        )

    def _greedy_unmask(self, x: torch.Tensor, probs: torch.Tensor,
                       mask: torch.Tensor, n_unmask: int) -> torch.Tensor:
        """Unmask top-confidence positions."""
        batch_size = x.shape[0]
        confidence, _ = probs.max(dim=-1)
        confidence = confidence * mask.float()

        for b in range(batch_size):
            n_masked = mask[b].sum().item()
            k = min(n_unmask, n_masked)
            if k > 0:
                _, indices = confidence[b].topk(k)
                for idx in indices:
                    x[b, idx] = torch.multinomial(probs[b, idx], 1).item()

        return x

    def _compute_entropy(self, probs: torch.Tensor) -> torch.Tensor:
        """Compute entropy of probability distributions."""
        # Avoid log(0)
        log_probs = torch.log(probs + 1e-10)
        entropy = -(probs * log_probs).sum(dim=-1)
        return entropy

    def _apply_correction(self, x: torch.Tensor, x_before: torch.Tensor,
                          confidence: torch.Tensor, entropy: torch.Tensor,
                          strength: float, conf_thresh: float,
                          ent_thresh: float) -> torch.Tensor:
        """
        Apply resolvent-like correction.

        Re-mask positions that:
        - Were unmasked during the block
        - Have low confidence OR high entropy

        This is the discrete analog of the resolvent correction:
        positions with "unstable" predictions are pulled back.
        """
        batch_size, seq_len = x.shape

        # Which positions were newly unmasked?
        was_masked = x_before == self.mask_token_id
        now_unmasked = x != self.mask_token_id
        newly_unmasked = was_masked & now_unmasked

        # Which of those are "unstable" (low confidence or high entropy)?
        if self.correction_mode == 'confidence':
            unstable = confidence < conf_thresh
        elif self.correction_mode == 'entropy':
            unstable = entropy > ent_thresh
        else:  # 'both'
            unstable = (confidence < conf_thresh) | (entropy > ent_thresh)

        # Apply correction with probability = strength
        should_remask = newly_unmasked & unstable

        if strength < 1.0:
            # Probabilistic correction
            remask_probs = torch.rand_like(should_remask.float()) < strength
            should_remask = should_remask & remask_probs

        # Re-mask unstable positions
        x = x.clone()
        x[should_remask] = self.mask_token_id

        return x

    def _final_unmask(self, x: torch.Tensor, temperature: float) -> torch.Tensor:
        """Ensure all positions are unmasked at the end."""
        mask = self._get_mask_positions(x)
        if mask.any():
            logits = self._model_forward(x, t=1)
            probs = F.softmax(logits / temperature, dim=-1)

            for b in range(x.shape[0]):
                for idx in mask[b].nonzero(as_tuple=True)[0]:
                    x[b, idx] = torch.multinomial(probs[b, idx], 1).item()

        return x


# =============================================================================
# SAMPLER FACTORY
# =============================================================================

def create_sampler(name: str, model, tokenizer, mask_token_id: int,
                   device: str = 'cpu', **kwargs) -> BaseSampler:
    """
    Factory function to create samplers.

    Args:
        name: 'standard', 'naive', or 'resolvent'
    """
    samplers = {
        'standard': StandardMaskedSampler,
        'naive': NaiveAcceleratedSampler,
        'resolvent': ResolventCorrectedSampler,
    }

    if name not in samplers:
        raise ValueError(f"Unknown sampler: {name}. Choose from {list(samplers.keys())}")

    return samplers[name](model, tokenizer, mask_token_id, device, **kwargs)


# =============================================================================
# TESTING / MOCK
# =============================================================================

class MockDiffusionModel:
    """Mock model for testing samplers without a real model."""

    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size

    def __call__(self, x, timestep):
        batch_size, seq_len = x.shape
        # Return random logits
        return torch.randn(batch_size, seq_len, self.vocab_size)


if __name__ == "__main__":
    print("Testing Diffusion LM Samplers")
    print("=" * 50)

    # Create mock model
    vocab_size = 1000
    mask_id = 0
    model = MockDiffusionModel(vocab_size)

    # Test each sampler
    seq_len = 32
    batch_size = 2

    for name in ['standard', 'naive', 'resolvent']:
        print(f"\nTesting {name} sampler...")

        if name == 'resolvent':
            sampler = create_sampler(name, model, None, mask_id,
                                    correction_mode='entropy')
            result = sampler.sample(seq_len, batch_size,
                                   n_blocks=5, micro_steps=4)
        elif name == 'naive':
            sampler = create_sampler(name, model, None, mask_id)
            result = sampler.sample(seq_len, batch_size, n_steps=20)
        else:
            sampler = create_sampler(name, model, None, mask_id)
            result = sampler.sample(seq_len, batch_size, n_steps=50)

        print(f"  Generated shape: {result.tokens.shape}")
        print(f"  Steps: {result.n_steps}")
        print(f"  Model calls: {result.n_model_calls}")
        print(f"  Masks remaining: {(result.tokens == mask_id).sum().item()}")

# Resolvent-Corrected Block-Step Sampling for Masked Diffusion Language Models

**A Proof-to-Practice Study Inspired by Remizov's Chernoff–Laplace Framework**

## Overview

This thesis explores a novel approach to accelerate diffusion language model sampling using operator-theoretic insights from Remizov's work on Chernoff approximations and resolvents.

### Core Idea

Standard diffusion sampling: step down **one stair at a time** (slow but stable)
Fast sampling: jump **several stairs at once** (fast but may destabilize)
**Our approach**: Multi-stair jumps with a **resolvent-like correction** as a "handrail" for stability

## Project Structure

```
Thesis-Remizov/
├── docs/                           # Documentation & literature review
│   ├── literature_review.md        # Comprehensive lit review
│   ├── method_pseudocode.md        # Algorithm descriptions
│   └── experiment_log.md           # Experimental notes
├── src/
│   ├── toy_ode/                    # Part C: Toy ODE experiments
│   │   ├── solvers.py              # Baseline & proposed solvers
│   │   ├── systems.py              # Test ODE systems
│   │   └── analysis.py             # Convergence analysis
│   ├── diffusion_lm/               # Part B: Diffusion LM sampling
│   │   ├── samplers.py             # Baseline & proposed samplers
│   │   ├── models.py               # Model wrappers
│   │   └── evaluation.py           # Metrics & evaluation
│   └── utils/                      # Shared utilities
├── experiments/                    # Experiment results
│   ├── toy_ode_results/
│   └── diffusion_lm_results/
├── notebooks/                      # Jupyter notebooks for exploration
├── references/                     # Downloaded papers & notes
└── requirements.txt
```

## Research Questions

**RQ1 (Toy):** Does a resolvent-corrected block-step update remain stable when standard large-step updates become unstable?

**RQ2 (Text):** Can a resolvent-corrected block-step sampler reduce diffusion sampling iterations while maintaining text quality?

**RQ3 (Comparison):** How does the proposed sampler compare against existing acceleration baselines?

## Key References

### Mathematical Foundation
- Remizov (2023): [Chernoff approximations, resolvents, Laplace transform](https://arxiv.org/abs/2301.06765)

### Diffusion Language Models
- MDLM (NeurIPS 2024): [Simple and Effective Masked Diffusion LMs](https://arxiv.org/abs/2406.07524)
- SEDD (ICML 2024 Best Paper): [Score Entropy Discrete Diffusion](https://arxiv.org/abs/2310.16834)

### Fast Sampling Methods
- DPM-Solver (NeurIPS 2022): [Fast ODE Solver](https://arxiv.org/abs/2206.00927)
- DPM-Solver++: [Guided Sampling](https://arxiv.org/abs/2211.01095)

## Timeline

- **Weeks 1-2:** Literature review + toy ODE setup
- **Weeks 3-5:** Baseline samplers + toy ODE convergence experiments
- **Weeks 6-8:** Block-step sampler + correction for diffusion LM
- **Weeks 9-10:** Benchmarking + ablations
- **Weeks 11-12:** Write-up + figures
- **Weeks 13-14:** Final revisions

## Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -r requirements.txt
```

## Author

Toni Remizov - Master's Thesis 2025

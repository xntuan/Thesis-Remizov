# Experiment Log

Track all experiments, results, and observations.

---

## Week 1-2: Setup & Literature Review

### Date: [Start Date]

**Tasks completed:**
- [ ] Set up project structure
- [ ] Install dependencies
- [ ] Read Remizov (2023) paper
- [ ] Read MDLM paper
- [ ] Read DPM-Solver paper

**Notes:**


---

## Week 3-5: Toy ODE Experiments

### Experiment 1: Baseline Comparison

**Date:**

**Objective:** Verify that naive large-step Euler is unstable on stiff systems

**Setup:**
- System: Stiff ODE with ε = 0.01
- Step sizes: H = 0.2, 0.1, 0.05
- Reference: RK4 with h = 1e-5

**Results:**

| H | Baseline Euler | Naive Block | Resolvent (α=0.5) | Resolvent (α=1.0) |
|---|----------------|-------------|-------------------|-------------------|
| 0.2 | | | | |
| 0.1 | | | | |
| 0.05 | | | | |

**Observations:**


---

### Experiment 2: Stability Boundary

**Date:**

**Objective:** Find critical step size for each method

**Setup:**
- Systems: stiff_mild, stiff_moderate, stiff_severe
- Binary search for H_crit

**Results:**


**Observations:**


---

### Experiment 3: Convergence Rate

**Date:**

**Objective:** Verify convergence order is preserved

**Setup:**
- System: harmonic oscillator
- H values: 0.2, 0.1, 0.05, 0.025, 0.0125

**Results:**


**Observations:**


---

### Experiment 4: Ablation - Correction Strength

**Date:**

**Objective:** Find optimal α range

**Setup:**
- α ∈ {0, 0.25, 0.5, 0.75, 1.0}
- Fixed H, k

**Results:**


**Observations:**


---

## Week 6-8: Diffusion LM Experiments

### Experiment 5: Baseline Sampling Quality

**Date:**

**Objective:** Establish baseline quality metrics

**Setup:**
- Model: MDLM-small (if available) or mock model
- Dataset: AG News subset
- Steps: 50, 100, 200

**Metrics:**
- Distinct-1, Distinct-2
- Repetition rate
- Valid sample rate

**Results:**


---

### Experiment 6: Accelerated Sampling

**Date:**

**Objective:** Compare acceleration methods

**Setup:**
- Methods: standard, naive (skip steps), resolvent-corrected
- Target: 20 steps equivalent

**Results:**


---

### Experiment 7: Block Size Ablation

**Date:**

**Objective:** Find optimal micro-steps k for text

**Setup:**
- k ∈ {2, 4, 8, 16}
- Fixed total budget

**Results:**


---

### Experiment 8: Correction Mode Comparison

**Date:**

**Objective:** Compare entropy vs confidence correction

**Setup:**
- Modes: 'entropy', 'confidence', 'both'
- Same block/step budget

**Results:**


---

## Week 9-10: Benchmarking & Ablations

### Final Benchmark

**Date:**

**Objective:** Comprehensive comparison table

**Setup:**
- All methods
- Multiple datasets
- Multiple step budgets

**Results:**


---

## Observations & Ideas

### Things that worked:


### Things that didn't work:


### Ideas for future:


---

## Final Results Summary

[To be filled after experiments complete]

---

*Last updated: [Date]*

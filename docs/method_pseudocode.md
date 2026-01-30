# Method Pseudocode

## Plain-English Algorithm Descriptions

This document describes the algorithms in simple terms, suitable for readers without deep math background.

---

## 1. The Core Intuition

### The Staircase Analogy

Imagine walking down a staircase:

| Method | Description | Pros | Cons |
|--------|-------------|------|------|
| **Standard** | Step down one stair at a time | Stable, predictable | Slow |
| **Naive Block** | Jump several stairs at once | Fast | May stumble/fall |
| **Our Method** | Jump with a handrail | Fast + Stable | Slightly more computation |

The "handrail" in our method is the **resolvent correction** - it pulls us back toward the stable path when we jump too aggressively.

---

## 2. Part C: Toy ODE Algorithms

### 2.1 Baseline: Forward Euler

**What it does:** Take one small step in the direction the system is moving.

```
Input: current state x, current time t, step size h
Output: new state x_new

1. Compute the "slope" = A(t) * x + b(t)
2. Move in that direction: x_new = x + h * slope
3. Return x_new
```

**In plain English:**
- Look at which way things are changing
- Take a small step in that direction
- Repeat many times

### 2.2 Naive Block-Step

**What it does:** Do k small Euler steps, but only record the final result.

```
Input: current state x, current time t, total step H, number of micro-steps k
Output: new state x_new

1. Set micro_step = H / k
2. x_temp = x
3. For i = 1 to k:
      x_temp = euler_step(x_temp, t + (i-1)*micro_step, micro_step)
4. Return x_temp
```

**In plain English:**
- Instead of recording every step, bundle k steps together
- This saves memory/bookkeeping
- BUT: if each step is large enough, the errors compound

### 2.3 PROPOSED: Resolvent-Corrected Block-Step

**What it does:** Take a block-step, then apply a correction that prevents instability.

```
Input: current state x, current time t, total step H, micro-steps k,
       correction strength α, resolvent parameter λ
Output: new state x_corrected

1. Compute naive block-step result:
      x_naive = naive_block_step(x, t, H, k)

2. Compute the system matrix at midpoint:
      A_mid = A(t + H/2)

3. Choose resolvent parameter adaptively:
      λ = max(2 * largest_eigenvalue(A_mid), 1.0)

4. Compute resolvent (the "stability filter"):
      R = inverse(λ * I - A_mid)

5. Compute correction:
      error = x - x_naive         # how far we jumped
      correction = α * R * error  # filtered pull-back

6. Apply correction:
      x_corrected = x_naive + correction

7. Return x_corrected
```

**In plain English:**
- First, take the aggressive jump (naive block-step)
- Then, compute a "stability filter" (the resolvent)
- The filter tells us which directions are dangerous
- We pull back slightly in those dangerous directions
- Result: we keep most of the speed but stay stable

### 2.4 Why This Works (Intuition)

The resolvent R(λ,A) = (λI - A)^{-1} has a special property:
- Directions with large negative eigenvalues (fast-decaying) → R damps them less
- Directions with eigenvalues near λ → R amplifies them more

By choosing λ carefully, we make R act like a "selective brake":
- It barely touches the stable directions
- It strongly corrects the unstable directions

This is why the method stays stable even with large steps.

---

## 3. Part B: Diffusion LM Algorithms

### 3.1 Background: What is Masked Diffusion?

**Forward process** (training):
- Start with real text: "The cat sat on the mat"
- Gradually mask tokens: "The [M] sat on the [M]" → "[M] [M] [M] [M] [M] [M]"
- Train model to predict masked tokens given partial sequence

**Reverse process** (generation):
- Start fully masked: "[M] [M] [M] [M] [M] [M]"
- Model predicts what tokens should be
- Gradually unmask: "[M] cat [M] on [M] mat" → "The cat sat on the mat"

### 3.2 Baseline: Standard Masked Diffusion Sampling

```
Input: number of steps T, sequence length L, model
Output: generated text

1. Initialize: x = [MASK, MASK, ..., MASK]  (L masks)

2. For t = T, T-1, ..., 1:
      a. Get model predictions: logits = model(x, t)
      b. Compute probabilities: probs = softmax(logits)
      c. Decide which tokens to unmask based on schedule(t)
      d. For each position to unmask:
            sample token from probs
            replace MASK with sampled token
      e. x = updated sequence

3. Return x
```

**Key limitation:** Needs many steps (T = 100-1000) for good quality.

### 3.3 PROPOSED: Resolvent-Corrected Block-Step Sampler

**Key Idea:** Instead of T small steps, take T/k larger steps with correction.

```
Input: number of blocks N, micro-steps k, sequence length L, model,
       correction strength α
Output: generated text

1. Initialize: x = [MASK, MASK, ..., MASK]

2. For block b = N, N-1, ..., 1:

      # Step A: Compute naive block update
      x_naive = x
      For micro-step m = 1 to k:
            t = b*k - m + 1  # current timestep
            logits = model(x_naive, t)
            x_naive = partial_unmask(x_naive, logits, t)

      # Step B: Compute "prediction confidence" (proxy for resolvent)
      confidence = model_confidence(x_naive)  # how sure is the model?

      # Step C: Apply correction
      # If model is unsure about some positions, be conservative
      For each position i:
            If confidence[i] < threshold:
                  # Don't unmask yet - stay masked (stable)
                  x_corrected[i] = x[i]
            Else:
                  # Confident - keep the unmasking
                  x_corrected[i] = x_naive[i]

      # Alternative correction (entropy-based):
      # entropy = -sum(probs * log(probs))
      # high_entropy_positions = where entropy > threshold
      # keep those positions masked (stable)

      x = x_corrected

3. Return x
```

**In plain English:**
1. Take an aggressive unmasking step (multiple micro-steps)
2. Check: is the model confident about what it predicted?
3. If yes → keep the unmasking
4. If no → stay masked (be conservative)

This mimics the resolvent correction: we "pull back" on uncertain/unstable decisions.

### 3.4 The Discrete-to-Continuous Connection

| Continuous (ODE) | Discrete (Text) |
|-----------------|-----------------|
| State x(t) | Sequence of tokens x |
| System matrix A(t) | Model's transition matrix |
| Eigenvalues | Prediction confidence |
| Resolvent (λI-A)^{-1} | Confidence-based filter |
| Correction | Selective re-masking |

The key insight:
- In ODEs, unstable directions have eigenvalues near the stability boundary
- In text, "unstable" predictions are low-confidence tokens
- The resolvent filters unstable directions
- Our correction filters low-confidence predictions

---

## 4. Algorithm Comparison Summary

### Part C: Toy ODE

| Method | Steps | Stability | Error |
|--------|-------|-----------|-------|
| Baseline Euler | Many small | Good | Low |
| Naive Block | Few large | Poor | High/Diverges |
| **Ours** | Few large + correction | Good | Low |

### Part B: Diffusion LM

| Method | NFE | Quality | Speed |
|--------|-----|---------|-------|
| Standard | 100-1000 | High | Slow |
| Aggressive | 10-50 | Poor | Fast |
| **Ours** | 10-50 + correction | Medium-High | Fast |

NFE = Number of Function Evaluations (model forward passes)

---

## 5. Hyperparameters

### Part C
- **k**: number of micro-steps per block (try: 2, 5, 10)
- **α**: correction strength 0-1 (try: 0.5, 0.75, 1.0)
- **λ_factor**: resolvent parameter multiplier (try: 1.5, 2.0, 3.0)

### Part B
- **k**: micro-steps per block (try: 2, 4, 8)
- **confidence_threshold**: when to apply correction (try: 0.3, 0.5, 0.7)
- **correction_mode**: 'entropy' or 'confidence' or 'both'

---

## 6. Implementation Notes

### For MacBook Development
- Part C: Pure NumPy, runs instantly
- Part B: Use smaller models (MDLM-small), subset datasets

### Code Organization
```
src/
├── toy_ode/          # Part C implementation
│   ├── systems.py    # Test ODE systems
│   ├── solvers.py    # All solvers including proposed
│   └── analysis.py   # Experiments & plots
│
└── diffusion_lm/     # Part B implementation
    ├── samplers.py   # All samplers including proposed
    ├── models.py     # Model wrappers
    └── evaluation.py # Metrics
```

---

*This document is designed to be readable without heavy math background. For formal derivations, see the thesis main text.*

# Literature Review

## 1. Mathematical Foundation: Remizov's Chernoff-Laplace Framework

### 1.1 Core Paper

**Title:** "Chernoff approximations as a method for finding the resolvent of a linear operator and solving a linear ODE with variable coefficients"

**Author:** Ivan D. Remizov (HSE University)

**arXiv:** [2301.06765](https://arxiv.org/abs/2301.06765)

**Key Theorem:** Laplace transforms of Chernoff approximations of a C₀-semigroup converge to the resolvent of the generator of that semigroup.

### 1.2 Key Concepts (Plain English)

#### Chernoff Approximations
- Method to approximate exp(tL) where L is a linear differential operator
- Think of it as: "how to approximate the solution of a differential equation using simple building blocks"

#### Resolvent
- The resolvent R(λ,A) = (λI - A)⁻¹ of an operator A
- Encodes spectral information about the operator
- "Stability handle" - tells us about long-term behavior

#### Key Insight for Our Work
The connection between Chernoff approximations and resolvents via Laplace transforms suggests:
- We can use resolvent-like corrections to stabilize multi-step updates
- The resolvent acts as a "regularizer" that prevents overshooting

### 1.3 Mathematical Details

For a C₀-semigroup {T(t)}_{t≥0} with generator A:

**Chernoff's Theorem:** If F: [0,∞) → B(X) satisfies certain conditions, then:
```
T(t)x = lim_{n→∞} [F(t/n)]^n x
```

**Remizov's Result:** The Laplace transform of Chernoff approximations converges to the resolvent:
```
∫₀^∞ e^{-λt} [F(t/n)]^n dt → R(λ,A) as n → ∞
```

**Our Application:** Use this relationship to construct stable block-step updates:
- Block-step = [F(t/n)]^k for k > 1 (jumping multiple steps)
- Correction = resolvent-inspired term that stabilizes the jump

---

## 2. Diffusion Language Models

### 2.1 MDLM: Simple and Effective Masked Diffusion Language Models

**Authors:** Sahoo et al. (NeurIPS 2024)

**arXiv:** [2406.07524](https://arxiv.org/abs/2406.07524)

**GitHub:** https://github.com/kuleshov-group/mdlm

**Key Contributions:**
1. Simplified objective = weighted mixture of MLM losses
2. Encoder-only architecture with efficient samplers
3. 17% perplexity improvement over SEDD on LM1B

**Forward Process:**
- Gradually mask tokens: x₀ → x₁ → ... → x_T (fully masked)
- At time t, each token is independently masked with probability β(t)

**Reverse Process:**
- Start from fully masked sequence
- Iteratively unmask tokens based on model predictions
- p(x_{t-1}|x_t) learned by neural network

**Sampling Loop:**
```python
x = [MASK] * seq_len  # fully masked
for t in range(T, 0, -1):
    logits = model(x, t)
    probs = softmax(logits)
    # Unmask some tokens based on schedule
    x = unmask(x, probs, t)
return x
```

### 2.2 SEDD: Score Entropy Discrete Diffusion

**Authors:** Lou, Meng, Ermon (ICML 2024 Best Paper)

**arXiv:** [2310.16834](https://arxiv.org/abs/2310.16834)

**GitHub:** https://github.com/louaaron/Score-Entropy-Discrete-Diffusion

**Key Contributions:**
1. Score entropy loss extends score matching to discrete spaces
2. 25-75% perplexity reduction vs previous discrete diffusion
3. Comparable quality with 32x fewer network evaluations

**Key Insight:** Instead of learning the denoising score directly, learn the ratio:
```
s(x,t) = p(x₀|x_t) / p(x_t)
```

This allows for more stable training and better sample quality.

### 2.3 Comparison: MDLM vs SEDD

| Aspect | MDLM | SEDD |
|--------|------|------|
| Loss | Masked LM mixture | Score entropy |
| Architecture | Encoder-only | Flexible |
| Sampling | Mask-based | Ratio-based |
| Perplexity | Better | Good |
| Speed | Fast | Faster (fewer steps) |

---

## 3. Fast Sampling Methods for Diffusion Models

### 3.1 DPM-Solver (Continuous Diffusion)

**Authors:** Lu et al. (NeurIPS 2022 Oral)

**arXiv:** [2206.00927](https://arxiv.org/abs/2206.00927)

**Key Insight:** The diffusion ODE has a semi-linear structure:
```
dx/dt = f(x,t) + g(t)·ε_θ(x,t)
```

The linear part can be computed analytically, leaving only the nonlinear integral.

**Method:**
1. Change of variable to simplify ODE
2. Analytically solve linear part
3. Approximate nonlinear integral with Taylor expansion
4. Higher-order methods (DPM-Solver-2, DPM-Solver-3)

**Results:** 10-20 steps achieve quality comparable to 1000+ steps

### 3.2 DPM-Solver++ (Guided Sampling)

**arXiv:** [2211.01095](https://arxiv.org/abs/2211.01095)

Extension for classifier-free guidance scenarios. Uses data prediction with thresholding.

### 3.3 PFDiff (Training-Free Acceleration)

**arXiv:** [2408.08822](https://arxiv.org/abs/2408.08822)

**Method:**
1. **Springboard Prediction:** Use scores from earlier timesteps
2. **Foresight Updates:** Nesterov momentum-inspired advancement

**Results:** 16.46 FID at 4 NFE on ImageNet 64x64

### 3.4 Relevance to Discrete Diffusion

Most fast sampling methods are designed for continuous diffusion (images).
**Gap:** Need adaptation for discrete diffusion (text).

Our contribution addresses this gap by:
1. Focusing specifically on masked/discrete diffusion
2. Using operator-theoretic insights for stability
3. Designing block-step updates that work in discrete space

---

## 4. Gap Analysis & Our Contribution

### Current Landscape

| Approach | Pros | Cons |
|----------|------|------|
| Standard sampling | Stable, reliable | Slow (many steps) |
| Heuristic acceleration | Fast | May degrade quality |
| Training-based (distillation) | Fast, high quality | Requires retraining |
| Solver-based (DPM-Solver) | Fast, principled | Designed for continuous |

### Our Contribution

**Novel:** Resolvent-corrected block-step sampler for discrete/masked diffusion

**Principled:** Based on operator theory (not just heuristics)

**Training-free:** No need for distillation or retraining

**Validated:** Proof-to-practice approach (toy ODE → real text)

---

## 5. Reading List (Priority Order)

### Must Read
1. [ ] Remizov (2023) - Core mathematical foundation
2. [ ] MDLM paper - Main diffusion LM architecture
3. [ ] DPM-Solver - Fast sampling principles

### Should Read
4. [ ] SEDD paper - Alternative discrete diffusion approach
5. [ ] DPM-Solver++ - Guided sampling extension

### Nice to Have
6. [ ] PFDiff - Recent training-free method
7. [ ] Chernoff's original theorem (historical context)

---

## 6. Open Questions

1. How to translate resolvent correction from continuous to discrete space?
2. What is the right "block size" k for text generation?
3. How does correction strength affect quality vs speed tradeoff?
4. Can we prove convergence guarantees for the discrete case?

---

*Last updated: January 2025*

"""
ODE Solvers: Baseline and Resolvent-Corrected Block-Step Methods

This module implements:
1. Baseline solvers (Euler, RK4)
2. Naive block-step solver (unstable for large steps)
3. PROPOSED: Resolvent-corrected block-step solver

The key innovation is the resolvent correction that stabilizes multi-step jumps.
"""

import numpy as np
from typing import Callable, Tuple, Optional, List
from dataclasses import dataclass
from .systems import ODESystem


@dataclass
class SolverResult:
    """Container for solver output."""
    t: np.ndarray          # Time points
    x: np.ndarray          # Solution trajectory (n_steps x dim)
    n_steps: int           # Number of steps taken
    n_function_evals: int  # Number of A(t) evaluations
    stable: bool           # Did the solution remain bounded?

    @property
    def final_state(self):
        return self.x[-1]


# =============================================================================
# BASELINE SOLVERS
# =============================================================================

def euler_step(x: np.ndarray, t: float, h: float,
               A: Callable, b: Callable) -> np.ndarray:
    """Single forward Euler step: x_{n+1} = x_n + h*(A(t)*x_n + b(t))"""
    return x + h * (A(t) @ x + b(t))


def rk4_step(x: np.ndarray, t: float, h: float,
             A: Callable, b: Callable) -> np.ndarray:
    """Single RK4 step for linear system."""
    def f(x, t):
        return A(t) @ x + b(t)

    k1 = f(x, t)
    k2 = f(x + 0.5*h*k1, t + 0.5*h)
    k3 = f(x + 0.5*h*k2, t + 0.5*h)
    k4 = f(x + h*k3, t + h)

    return x + (h/6) * (k1 + 2*k2 + 2*k3 + k4)


def solve_baseline(system: ODESystem, t_end: float, h: float,
                   method: str = 'euler') -> SolverResult:
    """
    Solve ODE using baseline method (Euler or RK4).

    Args:
        system: ODE system to solve
        t_end: Final time
        h: Step size
        method: 'euler' or 'rk4'
    """
    n_steps = int(np.ceil(t_end / h))
    t = np.zeros(n_steps + 1)
    x = np.zeros((n_steps + 1, system.dim))

    x[0] = system.x0
    t[0] = 0

    step_fn = euler_step if method == 'euler' else rk4_step
    n_evals = 0

    for i in range(n_steps):
        x[i+1] = step_fn(x[i], t[i], h, system.A, system.b)
        t[i+1] = t[i] + h
        n_evals += 1 if method == 'euler' else 4

    # Check stability
    stable = np.all(np.isfinite(x)) and np.max(np.abs(x)) < 1e10

    return SolverResult(
        t=t, x=x, n_steps=n_steps,
        n_function_evals=n_evals, stable=stable
    )


# =============================================================================
# NAIVE BLOCK-STEP SOLVER (FOR COMPARISON)
# =============================================================================

def naive_block_step(x: np.ndarray, t: float, H: float, k: int,
                     A: Callable, b: Callable) -> np.ndarray:
    """
    Naive block-step: Apply k small Euler steps of size H/k.

    This is equivalent to a single large step but computed iteratively.
    For comparison purposes - shows what happens without correction.

    Args:
        x: Current state
        t: Current time
        H: Total step size (large)
        k: Number of micro-steps
        A, b: System functions
    """
    h = H / k  # micro-step size
    x_current = x.copy()
    t_current = t

    for _ in range(k):
        x_current = euler_step(x_current, t_current, h, A, b)
        t_current += h

    return x_current


def solve_naive_block(system: ODESystem, t_end: float, H: float, k: int) -> SolverResult:
    """
    Solve using naive block-step method.

    Args:
        system: ODE system
        t_end: Final time
        H: Large step size (block size)
        k: Number of micro-steps per block
    """
    n_blocks = int(np.ceil(t_end / H))
    t = np.zeros(n_blocks + 1)
    x = np.zeros((n_blocks + 1, system.dim))

    x[0] = system.x0
    t[0] = 0

    for i in range(n_blocks):
        x[i+1] = naive_block_step(x[i], t[i], H, k, system.A, system.b)
        t[i+1] = t[i] + H

    stable = np.all(np.isfinite(x)) and np.max(np.abs(x)) < 1e10

    return SolverResult(
        t=t, x=x, n_steps=n_blocks,
        n_function_evals=n_blocks * k, stable=stable
    )


# =============================================================================
# PROPOSED: RESOLVENT-CORRECTED BLOCK-STEP SOLVER
# =============================================================================

def compute_resolvent_approximation(A: np.ndarray, lam: float) -> np.ndarray:
    """
    Compute resolvent approximation R(λ,A) ≈ (λI - A)^{-1}

    The resolvent encodes stability information and acts as a regularizer.
    For matrices, this is exact. The approximation aspect comes from
    choosing λ adaptively.

    Args:
        A: System matrix at current time
        lam: Resolvent parameter (should be > max real eigenvalue)
    """
    n = A.shape[0]
    I = np.eye(n)
    try:
        R = np.linalg.inv(lam * I - A)
    except np.linalg.LinAlgError:
        # Singular matrix - use regularized pseudo-inverse
        R = np.linalg.pinv(lam * I - A)
    return R


def resolvent_corrected_block_step(x: np.ndarray, t: float, H: float, k: int,
                                    A: Callable, b: Callable,
                                    correction_strength: float = 1.0,
                                    lam_factor: float = 2.0) -> np.ndarray:
    """
    PROPOSED METHOD: Resolvent-corrected block-step update.

    Key Idea (from Remizov's framework):
    - Chernoff approximation: [F(H/k)]^k approximates exp(H*A)
    - Resolvent R(λ,A) = (λI - A)^{-1} provides stability information
    - Laplace transform connects them: we use resolvent as a "correction"

    The update formula:
        x_{n+1} = naive_block_step(x_n) + α * R(λ,A) * (x_n - naive_block_step(x_n))

    where:
        - naive_block_step is the uncorrected k micro-steps
        - R(λ,A) is the resolvent at an appropriate λ
        - α is the correction strength (0 = no correction, 1 = full correction)

    Intuition:
        - The correction "pulls back" the update toward the stable manifold
        - The resolvent acts like a filter that damps unstable modes
        - Larger α = more conservative (more stable, possibly slower)

    Args:
        x: Current state
        t: Current time
        H: Total step size (large)
        k: Number of micro-steps
        A, b: System functions
        correction_strength: α in [0, 1], how much correction to apply
        lam_factor: multiplier for λ choice (larger = more damping)
    """
    # Step 1: Compute naive block-step result
    x_naive = naive_block_step(x, t, H, k, A, b)

    # Step 2: Compute resolvent at midpoint time
    t_mid = t + H/2
    A_mid = A(t_mid)

    # Step 3: Choose λ adaptively based on eigenvalues
    eigenvalues = np.linalg.eigvals(A_mid)
    max_real = np.max(np.real(eigenvalues))

    # λ should be larger than max real eigenvalue for stability
    # We use a factor > 1 for safety margin
    lam = max(abs(max_real) * lam_factor, 1.0)

    # Step 4: Compute resolvent
    R = compute_resolvent_approximation(A_mid, lam)

    # Step 5: Apply correction
    # The correction is: α * R * (error direction)
    # Error direction = x - x_naive (how far we jumped)
    error = x - x_naive
    correction = correction_strength * (R @ error)

    # Step 6: Corrected update
    x_corrected = x_naive + correction

    return x_corrected


def solve_resolvent_corrected(system: ODESystem, t_end: float, H: float, k: int,
                               correction_strength: float = 1.0,
                               lam_factor: float = 2.0) -> SolverResult:
    """
    Solve using resolvent-corrected block-step method.

    This is the MAIN PROPOSED METHOD of the thesis.

    Args:
        system: ODE system
        t_end: Final time
        H: Large step size (block size)
        k: Number of micro-steps per block
        correction_strength: α ∈ [0, 1]
        lam_factor: λ multiplier for resolvent
    """
    n_blocks = int(np.ceil(t_end / H))
    t = np.zeros(n_blocks + 1)
    x = np.zeros((n_blocks + 1, system.dim))

    x[0] = system.x0
    t[0] = 0

    for i in range(n_blocks):
        x[i+1] = resolvent_corrected_block_step(
            x[i], t[i], H, k, system.A, system.b,
            correction_strength=correction_strength,
            lam_factor=lam_factor
        )
        t[i+1] = t[i] + H

    stable = np.all(np.isfinite(x)) and np.max(np.abs(x)) < 1e10

    # Function evaluations: k for naive + 1 for resolvent computation
    n_evals = n_blocks * (k + 1)

    return SolverResult(
        t=t, x=x, n_steps=n_blocks,
        n_function_evals=n_evals, stable=stable
    )


# =============================================================================
# REFERENCE SOLVER (HIGH-PRECISION)
# =============================================================================

def solve_reference(system: ODESystem, t_end: float,
                    h: float = 1e-5) -> SolverResult:
    """
    High-precision reference solution using RK4 with tiny steps.
    Used as ground truth when exact solution is not available.
    """
    if system.exact_solution is not None:
        # Use exact solution if available
        n_points = int(t_end / h) + 1
        t = np.linspace(0, t_end, n_points)
        x = np.array([system.exact_solution(ti) for ti in t])
        return SolverResult(t=t, x=x, n_steps=n_points-1,
                          n_function_evals=0, stable=True)
    else:
        # Use very fine RK4
        return solve_baseline(system, t_end, h, method='rk4')


# =============================================================================
# ERROR METRICS
# =============================================================================

def compute_error(result: SolverResult, reference: SolverResult) -> dict:
    """
    Compute various error metrics between result and reference solution.
    """
    # Interpolate reference to result time points
    from scipy.interpolate import interp1d

    errors = {}

    for dim in range(result.x.shape[1]):
        ref_interp = interp1d(reference.t, reference.x[:, dim],
                              kind='cubic', fill_value='extrapolate')
        ref_at_t = ref_interp(result.t)
        err = np.abs(result.x[:, dim] - ref_at_t)
        errors[f'max_error_dim{dim}'] = np.max(err)
        errors[f'mean_error_dim{dim}'] = np.mean(err)

    # Overall errors
    errors['max_error'] = max(errors[k] for k in errors if 'max' in k)
    errors['mean_error'] = np.mean([errors[k] for k in errors if 'mean' in k])
    errors['final_error'] = np.linalg.norm(
        result.final_state - reference.x[-1]
    )

    return errors


# =============================================================================
# CONVENIENCE FUNCTION FOR EXPERIMENTS
# =============================================================================

def compare_methods(system: ODESystem, t_end: float, H: float, k: int,
                    correction_strengths: List[float] = [0.0, 0.5, 1.0]) -> dict:
    """
    Compare baseline vs resolvent-corrected methods on a system.

    Returns dictionary with results for each method.
    """
    results = {}

    # Reference solution
    ref = solve_reference(system, t_end)
    results['reference'] = ref

    # Baseline small-step
    h_small = H / k
    results['baseline_euler'] = solve_baseline(system, t_end, h_small, 'euler')

    # Naive block-step
    results['naive_block'] = solve_naive_block(system, t_end, H, k)

    # Resolvent-corrected with different strengths
    for alpha in correction_strengths:
        key = f'resolvent_alpha{alpha}'
        results[key] = solve_resolvent_corrected(
            system, t_end, H, k, correction_strength=alpha
        )

    # Compute errors
    for key, result in results.items():
        if key != 'reference':
            result.errors = compute_error(result, ref)

    return results


if __name__ == "__main__":
    from systems import create_stiff_system, create_harmonic_oscillator

    print("Testing Resolvent-Corrected Block-Step Solver")
    print("=" * 60)

    # Test on stiff system
    system = create_stiff_system(epsilon=0.01)
    print(f"\nSystem: {system.name}")

    t_end = 1.0
    H = 0.1  # Large step (would be unstable for naive Euler)
    k = 5    # Micro-steps per block

    results = compare_methods(system, t_end, H, k)

    print("\nResults:")
    for name, result in results.items():
        if name != 'reference':
            status = "STABLE" if result.stable else "UNSTABLE"
            print(f"  {name}: {status}")
            if hasattr(result, 'errors') and result.stable:
                print(f"    Max error: {result.errors['max_error']:.2e}")
                print(f"    Final error: {result.errors['final_error']:.2e}")

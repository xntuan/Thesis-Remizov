"""
Toy ODE Test Systems for Resolvent-Corrected Block-Step Experiments

This module defines simple ODE systems where we can:
1. Compute exact solutions (ground truth)
2. Compare numerical methods precisely
3. Measure stability regions
"""

import numpy as np
from typing import Callable, Tuple, Optional
from dataclasses import dataclass


@dataclass
class ODESystem:
    """Base class for ODE systems dx/dt = A(t)x + b(t)"""
    name: str
    dim: int
    A: Callable[[float], np.ndarray]  # Time-varying matrix A(t)
    b: Callable[[float], np.ndarray]  # Forcing term b(t)
    x0: np.ndarray  # Initial condition
    exact_solution: Optional[Callable[[float], np.ndarray]] = None

    def __post_init__(self):
        self.x0 = np.array(self.x0, dtype=float)


def create_harmonic_oscillator(omega: float = 1.0, damping: float = 0.0) -> ODESystem:
    """
    Damped harmonic oscillator: x'' + 2*damping*x' + omega^2*x = 0

    Converted to first-order system:
    [x']   [0,      1    ] [x]
    [v'] = [-omega^2, -2d ] [v]

    This is a classic test case for numerical stability.
    - undamped (damping=0): oscillates forever
    - underdamped (0 < damping < omega): decaying oscillations
    - critically damped (damping = omega): fastest decay
    - overdamped (damping > omega): slow exponential decay

    Args:
        omega: Natural frequency
        damping: Damping ratio (zeta)
    """
    def A(t):
        return np.array([
            [0, 1],
            [-omega**2, -2*damping]
        ])

    def b(t):
        return np.zeros(2)

    # Exact solution for undamped case with x(0)=1, v(0)=0
    if damping == 0:
        def exact(t):
            return np.array([np.cos(omega * t), -omega * np.sin(omega * t)])
    elif damping < omega:  # Underdamped
        omega_d = np.sqrt(omega**2 - damping**2)
        def exact(t):
            exp_term = np.exp(-damping * t)
            x = exp_term * (np.cos(omega_d * t) + (damping/omega_d) * np.sin(omega_d * t))
            v = -exp_term * (omega**2/omega_d) * np.sin(omega_d * t)
            return np.array([x, v])
    else:  # Overdamped or critically damped
        exact = None  # More complex, compute numerically if needed

    return ODESystem(
        name=f"harmonic_oscillator_omega{omega}_d{damping}",
        dim=2,
        A=A,
        b=b,
        x0=np.array([1.0, 0.0]),
        exact_solution=exact
    )


def create_stiff_system(epsilon: float = 0.01) -> ODESystem:
    """
    Stiff linear system - classic test for stability:

    [x']   [-1,      0     ] [x]
    [y'] = [0,   -1/epsilon ] [y]

    The second component decays much faster (1/epsilon times).
    Explicit methods become unstable unless step size < 2*epsilon.

    This is ideal for testing our resolvent correction because:
    - Standard large steps → unstable
    - With resolvent correction → should remain stable

    Args:
        epsilon: Stiffness ratio (smaller = stiffer)
    """
    def A(t):
        return np.array([
            [-1, 0],
            [0, -1/epsilon]
        ])

    def b(t):
        return np.zeros(2)

    def exact(t):
        return np.array([np.exp(-t), np.exp(-t/epsilon)])

    return ODESystem(
        name=f"stiff_system_eps{epsilon}",
        dim=2,
        A=A,
        b=b,
        x0=np.array([1.0, 1.0]),
        exact_solution=exact
    )


def create_variable_coefficient_system() -> ODESystem:
    """
    Linear system with time-varying coefficients:

    x'' + (1 + sin(t))x = 0

    This tests the method on non-constant operators, which is
    where Remizov's framework becomes particularly relevant.

    Converted to first-order:
    [x']   [0,           1] [x]
    [v'] = [-(1+sin(t)), 0] [v]
    """
    def A(t):
        return np.array([
            [0, 1],
            [-(1 + np.sin(t)), 0]
        ])

    def b(t):
        return np.zeros(2)

    # No simple closed-form solution
    return ODESystem(
        name="variable_coefficient",
        dim=2,
        A=A,
        b=b,
        x0=np.array([1.0, 0.0]),
        exact_solution=None  # Will use high-precision numerical solution
    )


def create_decay_chain(n: int = 3, rates: Optional[list] = None) -> ODESystem:
    """
    Radioactive decay chain: A → B → C → ...

    dx_i/dt = -lambda_i * x_i + lambda_{i-1} * x_{i-1}

    This models sequential processes and is useful for testing
    how block-step methods handle cascading dynamics.

    Args:
        n: Number of species in the chain
        rates: Decay rates (default: [1, 2, 3, ...])
    """
    if rates is None:
        rates = list(range(1, n + 1))
    rates = np.array(rates, dtype=float)

    def A(t):
        mat = np.zeros((n, n))
        for i in range(n):
            mat[i, i] = -rates[i]
            if i > 0:
                mat[i, i-1] = rates[i-1]
        return mat

    def b(t):
        return np.zeros(n)

    # Initial condition: all in first species
    x0 = np.zeros(n)
    x0[0] = 1.0

    return ODESystem(
        name=f"decay_chain_n{n}",
        dim=n,
        A=A,
        b=b,
        x0=x0,
        exact_solution=None  # Analytic but complex, use numerical reference
    )


def compute_stability_eigenvalues(system: ODESystem, t: float = 0) -> np.ndarray:
    """Compute eigenvalues of A(t) for stability analysis."""
    A = system.A(t)
    eigenvalues = np.linalg.eigvals(A)
    return eigenvalues


def check_stiffness(system: ODESystem, t: float = 0) -> float:
    """
    Compute stiffness ratio: |max eigenvalue| / |min eigenvalue|

    A large ratio indicates a stiff system.
    """
    eigenvalues = compute_stability_eigenvalues(system, t)
    real_parts = np.real(eigenvalues)
    nonzero = real_parts[np.abs(real_parts) > 1e-10]
    if len(nonzero) == 0:
        return 1.0
    return np.max(np.abs(nonzero)) / np.min(np.abs(nonzero))


# =============================================================================
# Test Systems Collection
# =============================================================================

def get_all_test_systems() -> dict:
    """Return a dictionary of all test systems for experiments."""
    return {
        'harmonic_undamped': create_harmonic_oscillator(omega=1.0, damping=0.0),
        'harmonic_underdamped': create_harmonic_oscillator(omega=1.0, damping=0.3),
        'stiff_mild': create_stiff_system(epsilon=0.1),
        'stiff_moderate': create_stiff_system(epsilon=0.01),
        'stiff_severe': create_stiff_system(epsilon=0.001),
        'variable_coeff': create_variable_coefficient_system(),
        'decay_chain_3': create_decay_chain(n=3),
        'decay_chain_5': create_decay_chain(n=5),
    }


if __name__ == "__main__":
    # Quick test
    print("Test Systems for Resolvent-Corrected Block-Step Experiments")
    print("=" * 60)

    systems = get_all_test_systems()
    for name, system in systems.items():
        eigenvalues = compute_stability_eigenvalues(system)
        stiffness = check_stiffness(system)
        print(f"\n{name}:")
        print(f"  Dimension: {system.dim}")
        print(f"  Eigenvalues: {eigenvalues}")
        print(f"  Stiffness ratio: {stiffness:.2f}")
        if system.exact_solution is not None:
            print(f"  Has exact solution: Yes")

"""
Toy ODE Module for Resolvent-Corrected Block-Step Experiments

This module provides:
- Test ODE systems (systems.py)
- Solvers including the proposed method (solvers.py)
- Analysis and visualization tools (analysis.py)
"""

from .systems import (
    ODESystem,
    create_harmonic_oscillator,
    create_stiff_system,
    create_variable_coefficient_system,
    create_decay_chain,
    get_all_test_systems,
    check_stiffness,
)

from .solvers import (
    SolverResult,
    solve_baseline,
    solve_naive_block,
    solve_resolvent_corrected,
    solve_reference,
    compute_error,
    compare_methods,
)

__all__ = [
    'ODESystem',
    'create_harmonic_oscillator',
    'create_stiff_system',
    'create_variable_coefficient_system',
    'create_decay_chain',
    'get_all_test_systems',
    'check_stiffness',
    'SolverResult',
    'solve_baseline',
    'solve_naive_block',
    'solve_resolvent_corrected',
    'solve_reference',
    'compute_error',
    'compare_methods',
]

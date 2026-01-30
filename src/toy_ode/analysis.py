"""
Analysis and Visualization for Toy ODE Experiments

This module provides:
1. Stability region analysis
2. Convergence rate experiments
3. Visualization functions
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

from .systems import ODESystem, get_all_test_systems, check_stiffness
from .solvers import (
    solve_baseline, solve_naive_block, solve_resolvent_corrected,
    solve_reference, compute_error, SolverResult
)


# =============================================================================
# STABILITY ANALYSIS
# =============================================================================

def find_stability_boundary(system: ODESystem, t_end: float, k: int,
                            method: str, H_range: Tuple[float, float] = (0.001, 1.0),
                            n_points: int = 50,
                            **kwargs) -> float:
    """
    Find the largest step size H where the method remains stable.

    Args:
        system: ODE system to test
        t_end: Integration time
        k: Micro-steps for block methods
        method: 'baseline', 'naive_block', or 'resolvent'
        H_range: (min, max) step sizes to test
        n_points: Number of test points

    Returns:
        Critical step size (largest stable H)
    """
    H_values = np.logspace(np.log10(H_range[0]), np.log10(H_range[1]), n_points)

    critical_H = H_range[0]

    for H in H_values:
        try:
            if method == 'baseline':
                result = solve_baseline(system, t_end, H, 'euler')
            elif method == 'naive_block':
                result = solve_naive_block(system, t_end, H, k)
            elif method == 'resolvent':
                result = solve_resolvent_corrected(system, t_end, H, k, **kwargs)
            else:
                raise ValueError(f"Unknown method: {method}")

            if result.stable:
                critical_H = H
            else:
                break
        except Exception:
            break

    return critical_H


def stability_region_comparison(system: ODESystem, t_end: float = 1.0,
                                 k: int = 5) -> Dict[str, float]:
    """
    Compare stability regions of all methods on a system.

    Returns:
        Dictionary mapping method name to critical step size
    """
    results = {}

    # Baseline Euler
    results['baseline_euler'] = find_stability_boundary(
        system, t_end, k, 'baseline'
    )

    # Naive block-step
    results['naive_block'] = find_stability_boundary(
        system, t_end, k, 'naive_block'
    )

    # Resolvent-corrected with different strengths
    for alpha in [0.25, 0.5, 0.75, 1.0]:
        key = f'resolvent_alpha{alpha}'
        results[key] = find_stability_boundary(
            system, t_end, k, 'resolvent',
            correction_strength=alpha
        )

    return results


# =============================================================================
# CONVERGENCE ANALYSIS
# =============================================================================

def convergence_study(system: ODESystem, t_end: float = 1.0,
                       H_values: Optional[List[float]] = None,
                       k: int = 5) -> Dict[str, Dict[str, List]]:
    """
    Study convergence rate as step size decreases.

    Returns:
        Dictionary with 'H' (step sizes) and error for each method
    """
    if H_values is None:
        H_values = [0.2, 0.1, 0.05, 0.025, 0.0125]

    results = {'H': H_values}

    # Reference solution
    ref = solve_reference(system, t_end)

    for method_name in ['baseline_euler', 'naive_block', 'resolvent_0.5', 'resolvent_1.0']:
        errors = []

        for H in H_values:
            try:
                if method_name == 'baseline_euler':
                    result = solve_baseline(system, t_end, H/k, 'euler')
                elif method_name == 'naive_block':
                    result = solve_naive_block(system, t_end, H, k)
                elif method_name.startswith('resolvent'):
                    alpha = float(method_name.split('_')[1])
                    result = solve_resolvent_corrected(
                        system, t_end, H, k, correction_strength=alpha
                    )

                if result.stable:
                    err = compute_error(result, ref)
                    errors.append(err['max_error'])
                else:
                    errors.append(np.nan)
            except Exception:
                errors.append(np.nan)

        results[method_name] = errors

    return results


def estimate_convergence_order(H_values: List[float],
                               errors: List[float]) -> float:
    """
    Estimate convergence order from (H, error) data.

    Assumes error ∝ H^p, estimates p using least squares.
    """
    # Filter out NaN and zero values
    valid = [(H, e) for H, e in zip(H_values, errors)
             if np.isfinite(e) and e > 0]

    if len(valid) < 2:
        return np.nan

    H_valid = np.array([x[0] for x in valid])
    e_valid = np.array([x[1] for x in valid])

    # log(e) = p * log(H) + C
    log_H = np.log(H_valid)
    log_e = np.log(e_valid)

    # Least squares fit
    p = np.polyfit(log_H, log_e, 1)[0]

    return p


# =============================================================================
# VISUALIZATION
# =============================================================================

def plot_solution_comparison(system: ODESystem, results: Dict[str, SolverResult],
                              dim: int = 0, save_path: Optional[str] = None):
    """
    Plot solutions from different methods on the same axes.

    Args:
        system: ODE system
        results: Dictionary of solver results
        dim: Which dimension to plot
        save_path: If provided, save figure to this path
    """
    plt.figure(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))

    for (name, result), color in zip(results.items(), colors):
        if result.stable:
            style = '-' if 'reference' in name or 'baseline' in name else '--'
            alpha = 1.0 if 'reference' in name else 0.8
            plt.plot(result.t, result.x[:, dim], style,
                    label=name, color=color, alpha=alpha)
        else:
            plt.scatter([result.t[-1]], [0], marker='x', s=100,
                       color=color, label=f'{name} (UNSTABLE)')

    plt.xlabel('Time t')
    plt.ylabel(f'x[{dim}]')
    plt.title(f'Solution Comparison: {system.name}')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_error_evolution(system: ODESystem, results: Dict[str, SolverResult],
                         reference: SolverResult, save_path: Optional[str] = None):
    """Plot error over time for each method."""
    from scipy.interpolate import interp1d

    plt.figure(figsize=(10, 6))

    for name, result in results.items():
        if name == 'reference' or not result.stable:
            continue

        # Compute error at each time point
        errors = []
        for dim in range(result.x.shape[1]):
            ref_interp = interp1d(reference.t, reference.x[:, dim],
                                  kind='cubic', fill_value='extrapolate')
            ref_at_t = ref_interp(result.t)
            errors.append(np.abs(result.x[:, dim] - ref_at_t))

        total_error = np.sqrt(sum(e**2 for e in errors))
        plt.semilogy(result.t, total_error, label=name)

    plt.xlabel('Time t')
    plt.ylabel('Error (log scale)')
    plt.title(f'Error Evolution: {system.name}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_convergence(convergence_results: Dict, save_path: Optional[str] = None):
    """Plot convergence study results (error vs step size)."""
    plt.figure(figsize=(10, 6))

    H = convergence_results['H']

    for method, errors in convergence_results.items():
        if method == 'H':
            continue

        valid = [(h, e) for h, e in zip(H, errors) if np.isfinite(e)]
        if valid:
            H_valid, e_valid = zip(*valid)
            order = estimate_convergence_order(H, errors)
            label = f'{method} (order≈{order:.1f})'
            plt.loglog(H_valid, e_valid, 'o-', label=label)

    # Reference lines for different orders
    H_ref = np.array([min(H), max(H)])
    for p, ls in [(1, ':'), (2, '--')]:
        e_ref = (H_ref / H_ref[0])**p * 0.1
        plt.loglog(H_ref, e_ref, ls, color='gray', alpha=0.5,
                  label=f'O(h^{p})')

    plt.xlabel('Step size H')
    plt.ylabel('Max error')
    plt.title('Convergence Study')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_stability_comparison(stability_results: Dict[str, Dict[str, float]],
                               save_path: Optional[str] = None):
    """
    Bar chart comparing stability regions across systems and methods.

    Args:
        stability_results: {system_name: {method_name: critical_H}}
    """
    systems = list(stability_results.keys())
    methods = list(stability_results[systems[0]].keys())

    x = np.arange(len(systems))
    width = 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, method in enumerate(methods):
        values = [stability_results[s][method] for s in systems]
        offset = (i - len(methods)/2 + 0.5) * width
        ax.bar(x + offset, values, width, label=method)

    ax.set_xlabel('ODE System')
    ax.set_ylabel('Critical Step Size H')
    ax.set_title('Stability Region Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(systems, rotation=45, ha='right')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.set_yscale('log')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


# =============================================================================
# FULL EXPERIMENT RUNNER
# =============================================================================

def run_full_analysis(output_dir: str = 'experiments/toy_ode_results'):
    """
    Run complete analysis on all test systems.

    Generates:
    1. Stability comparison across systems
    2. Convergence studies
    3. Solution plots
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    systems = get_all_test_systems()

    print("=" * 60)
    print("FULL ANALYSIS: Toy ODE Experiments")
    print("=" * 60)

    # 1. Stability Analysis
    print("\n1. STABILITY ANALYSIS")
    print("-" * 40)

    stability_results = {}
    for name, system in systems.items():
        print(f"\nTesting {name}...")
        stiffness = check_stiffness(system)
        print(f"  Stiffness ratio: {stiffness:.1f}")

        stability_results[name] = stability_region_comparison(system)
        for method, H_crit in stability_results[name].items():
            print(f"  {method}: H_crit = {H_crit:.4f}")

    plot_stability_comparison(
        stability_results,
        save_path=f'{output_dir}/stability_comparison.png'
    )

    # 2. Convergence Study on select systems
    print("\n2. CONVERGENCE STUDY")
    print("-" * 40)

    for sys_name in ['harmonic_undamped', 'stiff_moderate']:
        system = systems[sys_name]
        print(f"\nConvergence study: {sys_name}")

        conv_results = convergence_study(system)
        plot_convergence(
            conv_results,
            save_path=f'{output_dir}/convergence_{sys_name}.png'
        )

        for method, errors in conv_results.items():
            if method != 'H':
                order = estimate_convergence_order(conv_results['H'], errors)
                print(f"  {method}: order ≈ {order:.2f}")

    # 3. Solution Plots for representative cases
    print("\n3. SOLUTION COMPARISONS")
    print("-" * 40)

    from solvers import compare_methods

    for sys_name in ['harmonic_undamped', 'stiff_mild', 'stiff_severe']:
        system = systems[sys_name]
        print(f"\nPlotting {sys_name}...")

        results = compare_methods(system, t_end=2.0, H=0.1, k=5)
        plot_solution_comparison(
            system, results,
            save_path=f'{output_dir}/solutions_{sys_name}.png'
        )

    print("\n" + "=" * 60)
    print("Analysis complete! Results saved to:", output_dir)


if __name__ == "__main__":
    run_full_analysis()

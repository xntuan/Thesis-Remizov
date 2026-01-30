#!/usr/bin/env python3
"""
Quick Demo: Resolvent-Corrected Block-Step Solver

Run this script to see the key demonstration of the thesis:
The resolvent correction enables stable large-step integration
where naive methods fail.

Usage:
    python run_toy_ode_demo.py
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
import matplotlib.pyplot as plt

from toy_ode.systems import create_stiff_system, check_stiffness
from toy_ode.solvers import (
    solve_baseline,
    solve_naive_block,
    solve_resolvent_corrected,
    solve_reference,
    compute_error
)


def main():
    print("=" * 60)
    print("RESOLVENT-CORRECTED BLOCK-STEP SOLVER: DEMO")
    print("=" * 60)

    # Create a stiff system
    epsilon = 0.01  # Stiffness ratio = 100
    system = create_stiff_system(epsilon=epsilon)

    print(f"\n1. SYSTEM: {system.name}")
    print(f"   Stiffness ratio: {check_stiffness(system):.0f}")
    print(f"   (This means one component decays 100x faster)")

    # Parameters
    t_end = 1.0
    H = 0.1  # Large step size - unstable for naive Euler
    k = 5    # Micro-steps per block

    print(f"\n2. PARAMETERS:")
    print(f"   Total time: {t_end}")
    print(f"   Block step H: {H}")
    print(f"   Micro-steps k: {k}")
    print(f"   Effective micro-step: {H/k}")

    # Get reference solution
    ref = solve_reference(system, t_end)

    print("\n3. RUNNING SOLVERS...")

    # Baseline Euler with small steps
    baseline = solve_baseline(system, t_end, H/k, 'euler')
    print(f"   Baseline Euler: {'STABLE' if baseline.stable else 'UNSTABLE'}")

    # Naive block-step
    naive = solve_naive_block(system, t_end, H, k)
    print(f"   Naive Block:    {'STABLE' if naive.stable else 'UNSTABLE'}")

    # Resolvent-corrected
    resolvent = solve_resolvent_corrected(system, t_end, H, k,
                                          correction_strength=0.7)
    print(f"   Resolvent (α=0.7): {'STABLE' if resolvent.stable else 'UNSTABLE'}")

    # Compute errors
    print("\n4. ERRORS (vs exact solution):")

    if baseline.stable:
        err_base = compute_error(baseline, ref)
        print(f"   Baseline: {err_base['max_error']:.2e}")
    else:
        print(f"   Baseline: DIVERGED")

    if naive.stable:
        err_naive = compute_error(naive, ref)
        print(f"   Naive Block: {err_naive['max_error']:.2e}")
    else:
        print(f"   Naive Block: DIVERGED")

    if resolvent.stable:
        err_res = compute_error(resolvent, ref)
        print(f"   Resolvent: {err_res['max_error']:.2e}")
    else:
        print(f"   Resolvent: DIVERGED")

    # Plot
    print("\n5. PLOTTING...")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for dim, ax in enumerate(axes):
        # Reference
        ax.plot(ref.t, ref.x[:, dim], 'k-', lw=2, label='Exact', alpha=0.8)

        # Baseline
        if baseline.stable:
            ax.plot(baseline.t, baseline.x[:, dim], 'b--',
                   label='Baseline Euler', alpha=0.7)

        # Naive block
        if naive.stable:
            ax.plot(naive.t, naive.x[:, dim], 'r:',
                   label='Naive Block', alpha=0.7, lw=2)
        else:
            ax.axhline(y=0, color='r', linestyle=':', alpha=0.3)
            ax.text(0.5, 0.5, 'UNSTABLE', transform=ax.transAxes,
                   color='red', ha='center', fontsize=12)

        # Resolvent
        if resolvent.stable:
            ax.plot(resolvent.t, resolvent.x[:, dim], 'g-.',
                   label='Resolvent Corrected', alpha=0.8, lw=2)

        ax.set_xlabel('Time t')
        ax.set_ylabel(f'x[{dim}]')
        title = f'Component {dim}: {"Slow" if dim==0 else "Fast"} decay'
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle(f'Stiff System (ε={epsilon}): Resolvent Correction Demo',
                fontsize=14)
    plt.tight_layout()

    output_path = 'experiments/toy_ode_results/demo_output.png'
    import os
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=150)
    print(f"   Saved to: {output_path}")

    plt.show()

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("""
The resolvent-corrected method maintains stability with large steps
where naive methods fail. This demonstrates the core thesis idea:

    Block-step + Resolvent Correction = Speed + Stability

Next steps:
1. Run the full experiment notebook: notebooks/01_toy_ode_experiments.ipynb
2. Explore different systems and parameters
3. Apply the same principle to diffusion LM sampling
""")


if __name__ == "__main__":
    main()

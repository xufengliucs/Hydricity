#!/usr/bin/env python3
"""Compare QM9 experiment results with SchNet benchmark values."""

import numpy as np
import pandas as pd
import re
from pathlib import Path

SCHNET_BENCHMARK_RESULTS = {
    'mu': 0.030,      # Dipole moment (meV·Å)
    'alpha': 0.235,   # Isotropic polarizability (meV·Å³)
    'homo': 0.042,    # HOMO energy (meV)
    'lumo': 0.063,    # LUMO energy (meV)
    'gap': 0.075,     # Gap energy (meV)
    'r2': 0.142,      # Electronic spatial extent (meV·Å²)
    'zpve': 0.002,    # Zero point vibrational energy (meV)
    'u0': 0.014,      # Internal energy at 0K (meV)
    'u298': 0.043,    # Internal energy at 298K (meV)
    'h298': 0.048,    # Enthalpy at 298K (meV)
    'g298': 0.031,    # Free energy at 298K (meV)
    'cv': 0.033       # Heat capacity at 298K (meV)
}

UNIT_CONVERSIONS = {
    'mu': 1.0,        # Already in meV·Å
    'alpha': 1.0,     # Already in meV·Å³
    'homo': 1000.0,   # eV to meV
    'lumo': 1000.0,   # eV to meV
    'gap': 1000.0,    # eV to meV
    'r2': 1.0,        # Already in meV·Å²
    'zpve': 1000.0,   # eV to meV
    'u0': 1000.0,     # eV to meV
    'u298': 1000.0,   # eV to meV
    'h298': 1000.0,   # eV to meV
    'g298': 1000.0,   # eV to meV
    'cv': 1000.0      # eV to meV
}

TARGETS = ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "u0", "u298", "h298", "g298", "cv"]

TARGET_NAMES = {
    "mu": "Dipole Moment",
    "alpha": "Polarizability",
    "homo": "HOMO Energy",
    "lumo": "LUMO Energy",
    "gap": "Gap Energy",
    "r2": "Spatial Extent",
    "zpve": "ZPVE",
    "u0": "U0",
    "u298": "U298",
    "h298": "H298",
    "g298": "G298",
    "cv": "CV",
}


def parse_test_results(log_file):
    """Parse test results from training log file."""
    mae_pattern = r"test_mae:\s*([0-9.]+)"
    rmse_pattern = r"test_rmse:\s*([0-9.]+)"

    mae = None
    rmse = None

    try:
        with open(log_file, 'r') as f:
            content = f.read()

            mae_match = re.search(mae_pattern, content)
            rmse_match = re.search(rmse_pattern, content)

            if mae_match:
                mae = float(mae_match.group(1))
            if rmse_match:
                rmse = float(rmse_match.group(1))

    except FileNotFoundError:
        return None, None

    return mae, rmse


def collect_qm9_results(results_dir="./results"):
    """Collect QM9 test results from all experiments."""
    results_dir = Path(results_dir)
    qm9_results = {}

    for target in TARGETS:
        exp_pattern = f"qm9_{target}"
        exp_dirs = list(results_dir.glob(f"*{exp_pattern}*"))

        if exp_dirs:
            exp_dir = sorted(exp_dirs, key=lambda x: x.stat().st_mtime, reverse=True)[0]
            log_file = exp_dir / "train.log"
            mae, rmse = parse_test_results(log_file)

            if mae is not None:
                mae_converted = mae * UNIT_CONVERSIONS[target]
                rmse_converted = rmse * UNIT_CONVERSIONS[target] if rmse else None

                qm9_results[target] = {
                    'mae': mae_converted,
                    'rmse': rmse_converted,
                    'benchmark': SCHNET_BENCHMARK_RESULTS[target],
                    'ratio': mae_converted / SCHNET_BENCHMARK_RESULTS[target] if SCHNET_BENCHMARK_RESULTS[target] > 0 else None
                }
    return qm9_results


def print_comparison_table(results):
    """Print a comparison table of results vs benchmarks."""
    print("\n" + "=" * 88)
    print("QM9 BENCHMARK COMPARISON")
    print("=" * 88)
    print(f"{'Target':<8} {'Property':<20} {'MAE':>12} {'Benchmark':>12} {'Ratio':>10}")
    print("-" * 88)

    for target in TARGETS:
        if target in results:
            data = results[target]
            print(
                f"{target:<8} {TARGET_NAMES[target]:<20} "
                f"{data['mae']:>12.4f} {data['benchmark']:>12.4f} {data['ratio']:>10.2f}"
            )
        else:
            print(f"{target:<8} {TARGET_NAMES[target]:<20} {'missing':>12}")

    print("-" * 88)

    if results:
        ratios = [r['ratio'] for r in results.values() if r['ratio'] is not None]
        if ratios:
            print(f"Average ratio: {np.mean(ratios):.2f}")
            print(f"Median ratio:  {np.median(ratios):.2f}")


def save_results_to_csv(results, output_file="qm9_comparison.csv"):
    """Save results to CSV file."""
    rows = []
    for target, data in results.items():
        row = {
            'target': target,
            'our_mae': data['mae'],
            'benchmark_mae': data['benchmark'],
            'ratio': data['ratio']
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_file, index=False)
    print(f"\nResults saved to {output_file}")


def main():
    """Main function."""
    print("Collecting QM9 test results...")

    results = collect_qm9_results()

    if not results:
        print("No QM9 results found. Please run QM9 experiments first.")
        return

    print_comparison_table(results)
    save_results_to_csv(results)

    print("\nBenchmark reference: SchNet paper (Nature Communications, 2018)")
    print("Lower MAE values indicate better performance.")

if __name__ == "__main__":
    main()

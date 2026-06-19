#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCRIPT = PROJECT_ROOT / "run_qm9_test.slurm"


def parse_args():
    parser = argparse.ArgumentParser(description="Submit the QM9 Slurm array job")
    parser.add_argument("--script", default=str(DEFAULT_SCRIPT))
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    script = Path(args.script)
    if not script.exists():
        raise FileNotFoundError(f"Slurm script not found: {script}")

    command = ["sbatch", str(script)]
    if args.dry_run:
        print(" ".join(command))
        return

    result = subprocess.run(command, check=True, capture_output=True, text=True)
    print(result.stdout.strip())


if __name__ == "__main__":
    main()

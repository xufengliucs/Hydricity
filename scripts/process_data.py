#!/usr/bin/env python3
import argparse

from hydricity.data.config import DataProcessingConfig
from hydricity.data.processors import DataProcessor


def parse_args():
    parser = argparse.ArgumentParser(description="Process hydricity raw ORCA outputs")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--output", default="processed_data.pkl.gz")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--gpu-load-target", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    config = DataProcessingConfig.create_auto_discover(args.data_root)
    config.output_path = args.output
    config.gpu_load_target = args.gpu_load_target
    if args.workers is not None:
        config.cpu_workers = args.workers

    processor = DataProcessor(config)
    results = processor.process_all_datasets(datasets=args.datasets)
    print(f"Processed datasets: {list(results.keys())}")
    print(f"Saved output: {config.output_path}")


if __name__ == "__main__":
    main()

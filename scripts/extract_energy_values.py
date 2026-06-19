#!/usr/bin/env python3

import argparse

from hydricity.data import build_energy_table, filter_by_atom_types, load_all_dicts, summarize_energy_table


def parse_args():
    parser = argparse.ArgumentParser(description="Export hydricity energies as a wide table")
    parser.add_argument("data_paths", nargs="+", help="Processed .pkl.gz files")
    parser.add_argument("--output-csv", default="energy_values.csv")
    parser.add_argument("--output-pkl", default=None)
    parser.add_argument("--exclude-atoms", nargs="*", default=["Br", "I"])
    parser.add_argument("--keep-geometry", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    combined = {}
    for path in args.data_paths:
        combined.update(load_all_dicts(path))

    df = build_energy_table(combined)
    if args.exclude_atoms:
        df = filter_by_atom_types(df, args.exclude_atoms)

    csv_df = df if args.keep_geometry else df.drop(columns=["atoms_h", "coords_h", "atoms_c", "coords_c"])
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    csv_df.to_csv(args.output_csv, index=False)

    if args.output_pkl:
        Path(args.output_pkl).parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(args.output_pkl, compression="gzip")

    stats = summarize_energy_table(df)
    print(f"Rows: {stats['total_molecules']}")
    print(f"Complete rows: {stats['complete_molecules']} ({stats['completion_rate']:.1%})")
    for method in ("freq", "cpcmx", "wb97mv"):
        print(
            f"{method}: energy={stats[f'{method}_energy_count']}, "
            f"gibbs={stats[f'{method}_gibbs_count']}, "
            f"hydricity={stats[f'{method}_hydricity_count']}"
        )
    print(f"Saved CSV: {args.output_csv}")
    if args.output_pkl:
        print(f"Saved pickle: {args.output_pkl}")


if __name__ == "__main__":
    main()

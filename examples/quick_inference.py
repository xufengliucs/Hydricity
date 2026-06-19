from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

from hydricity.data import build_pair_df, load_all_dicts


def main():
    data_path = PROJECT_ROOT / "tests" / "fixtures" / "processed_data.pkl.gz"
    data = load_all_dicts(data_path)
    first_dataset = next(iter(data.values()))
    df = build_pair_df(first_dataset)
    print(df.head())


if __name__ == "__main__":
    main()

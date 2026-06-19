#!/usr/bin/env python3

from pathlib import Path

import hydra
from omegaconf import DictConfig
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from hydricity.data import build_delta_df, build_method_df, build_pair_df, clean_hydricity, load_all_dicts
from hydricity.utils.visualization import analyze_data_distribution


@hydra.main(config_path="../configs", config_name="analysis", version_base=None)
def analyze(cfg: DictConfig) -> None:
    """Data analysis and visualization."""

    print("Starting data analysis...")

    loaded = {}
    for path in cfg.data_paths:
        print(f"Loading {path}")
        loaded[_dataset_name(path)] = load_all_dicts(path)

    combined_dicts = {}
    for data in loaded.values():
        combined_dicts.update(data)

    df = build_pair_df(combined_dicts, target_method=cfg.target_method)

    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    df_clean = clean_hydricity(df)

    print(f"After cleaning: {df_clean.shape}")

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(exist_ok=True)

    analyze_data_distribution(df_clean, save_path=output_dir)

    print("\nStatistical Summary:")
    print(df_clean[['hydricity', 'delta_e', 'delta_g', 'delta_dipole']].describe())

    numeric_cols = df_clean.select_dtypes(include=[float, int]).columns
    corr_matrix = df_clean[numeric_cols].corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Matrix')
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()

    df_clean.to_csv(output_dir / "cleaned_data.csv", index=False)
    run_method_analysis(combined_dicts, cfg, output_dir)
    run_delta_and_size_analysis(loaded, cfg, output_dir)

    print(f"Analysis completed. Results saved to {output_dir}")


def run_method_analysis(combined_dicts, cfg: DictConfig, output_dir: Path) -> None:
    method_df = build_method_df(combined_dicts, methods=list(cfg.methods))
    method_df = clean_hydricity(method_df)
    if method_df.empty:
        return
    method_df.to_csv(output_dir / "method_hydricity.csv", index=False)

    plot_hydricity_grid(method_df, list(cfg.methods), output_dir / "hydricity_grid_distribution.png")

    consistency = method_consistency(method_df, methods=[cfg.base_method, cfg.target_method])
    if consistency.empty:
        return
    consistency.to_csv(output_dir / "method_consistency.csv", index=False)
    print("\nMethod Consistency:")
    print(consistency[["Mean", "StdDev", "Range", "Delta"]].describe())
    plot_method_consistency(consistency, output_dir)


def run_delta_and_size_analysis(loaded, cfg: DictConfig, output_dir: Path) -> None:
    frames = [
        build_delta_df(data, name, target_method=cfg.target_method, base_method=cfg.base_method)
        for name, data in loaded.items()
    ]
    delta_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if delta_df.empty:
        return
    delta_df = clean_hydricity(delta_df)
    delta_df.to_csv(output_dir / "delta_hydricity.csv", index=False)
    delta_df.to_csv(output_dir / "metadata_size_analysis.csv", index=False)

    print("\nDelta Hydricity Summary:")
    print(delta_df.groupby("dataset")["delta_hydricity"].describe())

    size_bins = [0, 15, 20, 25, 30, 40, 50, 60, 100]
    size_labels = ["<15", "15-20", "20-25", "25-30", "30-40", "40-50", "50-60", ">60"]
    delta_df["size_range"] = pd.cut(delta_df["num_atoms_h"], bins=size_bins, labels=size_labels)
    pd.crosstab(delta_df["dataset"], delta_df["size_range"]).to_csv(output_dir / "size_range_counts.csv")
    pd.pivot_table(
        delta_df,
        values="delta_hydricity",
        index="dataset",
        columns="size_range",
        aggfunc="mean",
        observed=False,
    ).to_csv(output_dir / "size_range_delta_mean.csv")

    baseline = cross_dataset_mean_baseline(delta_df)
    baseline.to_csv(output_dir / "cross_dataset_mae_baseline.csv", index=False)
    plot_delta_distribution(delta_df, output_dir / "delta_hydricity_distribution.png")
    plot_size_distribution(delta_df, output_dir / "size_distribution.png")
    plot_baseline_mae(baseline, output_dir / "cross_dataset_mae_baseline.png")


def method_consistency(method_df: pd.DataFrame, methods) -> pd.DataFrame:
    available = [method for method in methods if method in set(method_df["method"])]
    if len(available) < 2:
        return pd.DataFrame()
    wide = (
        method_df[method_df["method"].isin(available)]
        .pivot_table(index=["folder", "molecule"], columns="method", values="hydricity", aggfunc="first")
        .reset_index()
        .dropna(subset=available)
    )
    wide["Mean"] = wide[available].mean(axis=1)
    wide["StdDev"] = wide[available].std(axis=1, ddof=0)
    wide["Range"] = wide[available].max(axis=1) - wide[available].min(axis=1)
    wide["Delta"] = wide[available[-1]] - wide[available[0]]
    return wide


def cross_dataset_mean_baseline(delta_df: pd.DataFrame) -> pd.DataFrame:
    reference = delta_df.groupby("dataset")["delta_hydricity"].mean().iloc[0]
    rows = []
    for name, group in delta_df.groupby("dataset"):
        rows.append(
            {
                "dataset": name,
                "mae_vs_reference_mean": (group["delta_hydricity"] - reference).abs().mean(),
                "internal_std": group["delta_hydricity"].std(),
                "count": len(group),
            }
        )
    return pd.DataFrame(rows)


def plot_hydricity_grid(method_df: pd.DataFrame, methods, output_path: Path) -> None:
    methods = [method for method in methods if method in set(method_df["method"])]
    folders = sorted(method_df["folder"].unique())
    if not methods or not folders:
        return
    fig, axes = plt.subplots(
        1 + len(folders),
        len(methods),
        figsize=(4.8 * len(methods), 2.6 * (1 + len(folders))),
        squeeze=False,
    )
    bins = list(range(0, 205, 5))
    for col, method in enumerate(methods):
        _plot_hist(axes[0, col], method_df, method, "All", bins)
    for row, folder in enumerate(folders, start=1):
        subset = method_df[method_df["folder"] == folder]
        for col, method in enumerate(methods):
            _plot_hist(axes[row, col], subset, method, folder, bins)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_delta_distribution(delta_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    sns.kdeplot(data=delta_df, x="delta_hydricity", hue="dataset", common_norm=False, fill=True, alpha=0.3, ax=axes[0])
    sns.boxplot(data=delta_df, x="dataset", y="delta_hydricity", ax=axes[1])
    axes[0].set_title("Delta Hydricity Density")
    axes[1].set_title("Delta Hydricity by Dataset")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_size_distribution(delta_df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=delta_df, x="num_atoms_h", hue="dataset", element="step", fill=False)
    plt.title("Hydride Atom Count Distribution")
    plt.xlabel("Number of atoms in hydride")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_method_consistency(consistency: pd.DataFrame, output_dir: Path) -> None:
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=consistency, x="Mean", y="StdDev", hue="folder", s=35, alpha=0.8)
    plt.axhline(consistency["StdDev"].mean(), linestyle="--", label="Average StdDev")
    plt.title("Method Uncertainty vs Mean Hydricity")
    plt.tight_layout()
    plt.savefig(output_dir / "method_consistency_scatter.png", dpi=300, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.histplot(consistency["Delta"], bins=40, kde=True)
    plt.title("Target Minus Base Hydricity")
    plt.xlabel("Delta hydricity (kcal/mol)")
    plt.tight_layout()
    plt.savefig(output_dir / "method_delta_histogram.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_baseline_mae(baseline: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(8, 5))
    sns.barplot(data=baseline, x="dataset", y="mae_vs_reference_mean")
    plt.title("Mean Delta Baseline MAE")
    plt.ylabel("MAE (kcal/mol)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def _plot_hist(ax, df: pd.DataFrame, method: str, label: str, bins) -> None:
    values = df.loc[df["method"] == method, "hydricity"].dropna()
    if values.empty:
        ax.set_axis_off()
        return
    ax.hist(values, bins=bins, density=True)
    ax.set_title(f"{label} | {method}", fontsize=10)
    ax.set_xlim(0, 200)


def _dataset_name(path: str) -> str:
    name = Path(path).stem.replace(".pkl", "")
    for prefix in ("all_dicts_",):
        if name.startswith(prefix):
            name = name[len(prefix):]
    for suffix in ("_with_geometry", "_processed"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name


if __name__ == "__main__":
    analyze()

import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from omegaconf import DictConfig, OmegaConf


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration."""
    level = getattr(logging, log_level.upper())

    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_file) if log_file else logging.NullHandler()
        ]
    )


def create_experiment_dir(base_dir: str = "experiments", experiment_name: str = "default") -> Path:
    """Create experiment directory."""
    exp_dir = Path(base_dir) / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def save_config(config: DictConfig, path: Path):
    """Save configuration to file."""
    with open(path / "config.yaml", "w") as f:
        OmegaConf.save(config, f)


def plot_training_history(logs: Dict[str, List[float]], save_path: Optional[Path] = None):
    """Plot training and validation loss."""
    plt.figure(figsize=(10, 6))
    plt.plot(logs.get('train_loss', []), label='Train Loss')
    plt.plot(logs.get('val_loss', []), label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training History')

    if save_path:
        plt.savefig(save_path / "training_history.png", dpi=300, bbox_inches='tight')
    plt.show()


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, save_path: Optional[Path] = None):
    """Plot predicted vs true values."""
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
    plt.xlabel('True Values')
    plt.ylabel('Predictions')
    plt.title('Predicted vs True Hydricity')

    if save_path:
        plt.savefig(save_path / "predictions.png", dpi=300, bbox_inches='tight')
    plt.show()


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }


def analyze_data_distribution(df: pd.DataFrame, save_path: Optional[Path] = None):
    """Analyze and plot data distribution."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Hydricity distribution
    sns.histplot(df['hydricity'], bins=50, ax=axes[0, 0])
    axes[0, 0].set_title('Hydricity Distribution')

    # Energy difference
    sns.histplot(df['delta_e'], bins=50, ax=axes[0, 1])
    axes[0, 1].set_title('Energy Difference Distribution')

    # Dipole moment difference
    sns.histplot(df['delta_dipole'], bins=50, ax=axes[1, 0])
    axes[1, 0].set_title('Dipole Difference Distribution')

    # HOMO-LUMO gap
    sns.histplot(df['gap_h'], bins=50, ax=axes[1, 1])
    axes[1, 1].set_title('HOMO-LUMO Gap Distribution')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path / "data_analysis.png", dpi=300, bbox_inches='tight')
    plt.show()